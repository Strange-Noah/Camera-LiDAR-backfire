"""Re-score the frozen checkpoints, without optimization, on all admitted tracks."""
from pathlib import Path
from time import perf_counter,time
import json,sys,os
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from phase_ii.archive import Archive,prepare_frame
from phase_ii.common import Job,PROTOCOL,WorkLimitExceeded,atomic_json,file_digest,population
from phase_ii.line_a.bank import bank_metrics
from phase_ii.line_a.cloud import frozen_module,load_track,read_protocol
from phase_ii.line_a.evaluation import evaluate
from phase_ii.line_a.training import features
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.search import LIMIT,paper_tracker
from ocamo.full_method.core import project
from ocamo.full_method import core

root=Path(sys.argv[1]); deadline=int(sys.argv[2]); partition=sys.argv[3]; shard=int(sys.argv[4])
torch.set_num_threads(1)
base=Path('/tmp/ocamo-phase-ii-rc1/base')
manifest=json.loads((root/'A_MODEL_INVENTORY.json').read_bytes())
models={}
for label,record in manifest['checkpoints'].items():
    p=Path(record['artifact'])
    if file_digest(p)!=record['sha256']:
        raise ValueError('checkpoint checksum mismatch: '+label)
    state=torch.load(p,map_location='cpu',weights_only=True)
    models[label]=(state['best_state'],state['descriptor'],state['input_scales'],state['signed_tolerance'])
data=frozen_module(base,'data')
model_source=frozen_module(base,'model')
archive=Archive()
tracks=population(partition)
if partition=='test':
    freeze=json.loads((root/'A_PRETEST_FREEZE.json').read_bytes())
    if freeze['access_policy']!='A_TEST_SEALED_INDEPENDENTLY' or freeze['test_tracks']!=len(tracks) or freeze['inventory_sha256']!=file_digest(root/'A_MODEL_INVENTORY.json') or freeze['population_sha256']!=file_digest(PROTOCOL/'population.json'):
        raise ValueError('A Test freeze failed')
metadata=archive.camera_metadata(tracks[shard::int(os.environ.get("OCAMO_A_WORKERS","2"))])
tolerance=read_protocol('oracle_design.json')['probe_loss_tie']
def admit():
    return time()+90<deadline and not (root/'BUDGET_STOP').exists()
def guard():
    if not admit():raise WorkLimitExceeded('stop pending during evaluation')
def compact(metrics):
    return {k:({n:v for n,v in values.items() if n!='windows'} if isinstance(values,dict) else values) for k,values in metrics.items()}
def online(prepared,truth,weight,counts):
    tracker=paper_tracker(np.zeros(3))
    offsets=np.r_[0,np.cumsum(counts)]
    truth_rot=Rotation.from_rotvec(truth)
    trace=[]
    for i,frame in enumerate(prepared):
        w=weight[offsets[i]:offsets[i+1]]
        if np.any(np.abs(tracker.theta)+.001>LIMIT):
            status='invalid domain'
        else:
            def loss(theta):
                uv,valid=project(Rotation.from_rotvec(theta).inv().apply(frame.points),frame.intrinsic,*frame.image_size)
                distances=frame.tree.query(uv[valid],k=10)[0]
                return -float(w[valid]@np.exp(-distances**2/162).sum(axis=1))
            status=tracker.update(loss)['status']
        angle=float(np.rad2deg((truth_rot.inv()*Rotation.from_rotvec(tracker.theta)).magnitude()))
        trace.append(dict(observation=i+1,theta=tracker.theta.tolist(),so3_deg=angle,status=status))
    return dict(final_so3_deg=trace[-1]['so3_deg'],trace=trace,updates=tracker.updates)
summary={}
for index in range(shard,len(tracks),int(os.environ.get("OCAMO_A_WORKERS","2"))):
    if not admit():break
    spec=tracks[index]
    id=dict(scene=spec.scene,camera=spec.camera,condition=spec.condition,tokens=spec.tokens)
    job=Job(root/'a-evaluation'/partition/f'{index:03}',id,dict(inventory=file_digest(root/'A_MODEL_INVENTORY.json'),
          population=file_digest(PROTOCOL/'population.json'),partition=partition,source=file_digest(Path(__file__))))
    def evaluate_track(_):
        guard()
        t=load_track(archive,spec,metadata,data,'Xnew',held_out=True)
        geometry,truth=archive.geometry(spec,metadata)
        raee=RAEE(); prepared=[]
        for i,g in enumerate(geometry):
            pack=archive.packet(spec,i,keys=('xyz','image_edge_xy','feature_id','weights'))
            np.testing.assert_array_equal(pack['feature_id'],t.feature_ids[i])
            prepared.append(prepare_frame(raee,pack,g))
        all_weights={'Uniform':np.ones_like(t.teacher),'NumericalOracle':t.teacher}
        measure={}
        with torch.no_grad():
            for label,(state,descriptor,scales,signed) in models.items():
                start=perf_counter()
                device_data=features(t,descriptor,scales)
                m=model_source.Predictor('M2',device_data.shape[1])
                m.load_state_dict(state)
                w=m(device_data,torch.as_tensor(t.response.counts)).numpy()
                if not np.isfinite(w).all():raise ValueError('nonfinite weights '+label)
                measure[label]=dict(prediction_seconds=perf_counter()-start)
                all_weights[label]=w
        # Score the same archived finite candidate bank for every model.
        bank=bank_metrics(archive,spec,metadata,core,t.response.counts,all_weights)
        for label,w in all_weights.items():
            guard()
            margin=models[label][3] if label in models else tolerance
            entry=measure.setdefault(label,{})
            entry['construction']=compact(evaluate(t.response,t.teacher,w,margin))
            entry['held_out']=compact(evaluate(t.held_out,t.teacher,w,margin))
            entry['bank']=bank[label]
            entry['online']=online(prepared,truth,w,t.response.counts)
        return dict(identity=id,results=measure)
    state=job.execute(evaluate_track)
    summary[str(index)]={k:state.get(k) for k in ('status','wall_seconds','cpu_seconds','error')}
    atomic_json(root/f'A_EVAL_{partition}_{shard}.json',summary)
