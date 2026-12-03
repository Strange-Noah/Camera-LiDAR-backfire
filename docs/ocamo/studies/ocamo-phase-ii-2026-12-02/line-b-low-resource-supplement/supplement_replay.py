"""Causal real-time supplement. Optimization steps come from the frozen B2 arm."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic,process_time,time
import json,os,sys
import numpy as np
from scipy.spatial.transform import Rotation
from ocamo.full_method.core import project
from phase_ii.archive import Archive,prepare_frame
from phase_ii.common import PROTOCOL,WorkLimitExceeded,atomic_json,file_digest,population
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.experiments import so3_error_degrees
from phase_ii.line_b.realtime import DeadlineReached
from supplement_clock import causal_replay
from instrumented_arm import Arm

root,old=map(Path,sys.argv[1:3])
deadline=int(sys.argv[3]);shard=int(sys.argv[4]);stage=sys.argv[5]
cfg=Path(__file__).with_name('supplement.json')
config=json.loads(cfg.read_bytes())
timing_path=old.parent/'OBSERVATION_TIMESTAMPS.json'
timing={(r['scene'],r['camera']):r['intervals_seconds'] for r in json.loads(timing_path.read_bytes())['by_track']}
benchmark=stage=='benchmark'; pilot=stage=='pilot'; feu=stage=='feu'
if benchmark:
    tracks=population('train')+population('validation')
    matrix=[('benchmark',None,config['arms'][:1])]
else:
    tracks=population('validation' if pilot or feu else stage)
    raw=(root/'FREEZE.json').read_bytes()
    freeze=json.loads(raw)
    assert freeze['population_sha256']==file_digest(PROTOCOL/'population.json')
    assert freeze['config_sha256']==file_digest(cfg)
    assert stage!='test' or (root/'PILOT_ADMISSION.json').is_file() and json.loads((root/'PILOT_ADMISSION.json').read_bytes())['admitted']
    fixed=freeze['fixed_wall_s']
    matrix=[(f'alpha-{alpha:g}',alpha,config['arms']) for alpha in config['low_shares']]
    matrix += [('original-matched',None,config['arms'])]
    matrix += [(f'alpha-{alpha:g}',alpha,config['arms'][-1:]) for alpha in config['trust_shares']]
    if pilot:
        tracks=tracks[:2]
    if feu:
        tracks=tracks[:2]
        matrix=[('7-loss-feu',None,config['arms'])]
archive=Archive()
meta=archive.camera_metadata(tracks[shard::2])
def stop():
    return time()+50>=deadline or (root/'BUDGET_STOP').is_file()
def score(frame,theta):
    uv,visible=project(Rotation.from_rotvec(theta).inv().apply(frame.points),frame.intrinsic,*frame.image_size)
    d=frame.tree.query(uv[visible],k=10)[0]
    return -float(frame.weights[visible]@np.exp(-d*d/162).sum(axis=1))
def replay(arm,frames,arrivals,alpha,reference):
    frame_count=0
    def step(prefix,meter,publish):
        nonlocal frame_count
        frame_count=0
        began_wall,began_cpu=monotonic(),process_time()
        initial=(arm.tracker.tracker.theta if arm.tracker else arm.theta).copy()
        def loss(frame,theta):
            nonlocal frame_count
            if feu and frame_count>=config['feu']['loss_call_cap']:
                raise DeadlineReached('loss-only FEU limit')
            frame_count+=1
            return score(frame,theta)
        try:
            if stop():raise WorkLimitExceeded('provider deadline')
            arm.step(prefix,meter,publish,loss)
        finally:
            row=arm.trace.setdefault(len(prefix),{})
            row.update(total_optimizer_wall_s=monotonic()-began_wall,total_optimizer_cpu_s=process_time()-began_cpu,
                       attempted_loss_calls=frame_count,initial_rotation=initial.tolist())
    options={'reference_seconds':reference} if alpha is None else {'alpha':alpha,'initial_period':config['first_period_seconds']}
    return causal_replay(arrivals,lambda i:frames[i],step,strict=True,**options)
def run():
    for idx in range(shard,len(tracks),2):
        if stop():break
        track=tracks[idx]
        pending=[(slot,alpha,arm) for slot,alpha,arms in matrix for arm in arms
          if not (root/stage/f'{idx:03}'/slot/f'{arm}.json').exists()
          and not (stage=='validation' and (root/'pilot'/f'{idx:03}'/slot/f'{arm}.json').exists())
          and not (stage=='validation' and slot=='alpha-0.5' and (root/'REUSE_VALIDATION_50.json').exists())]
        if not pending:continue
        start=monotonic();geo,truth=archive.geometry(track,meta); evaluator=RAEE()
        frames=tuple(prepare_frame(evaluator,archive.packet(track,i,keys=('xyz','image_edge_xy','feature_id','weights')),g)
                     for i,g in enumerate(geo))
        prep=monotonic()-start
        arrivals=np.r_[0.,np.cumsum(timing[(track.scene,track.camera)])]
        assert len(arrivals)==40
        for slot,alpha,name in pending:
            if stop():break
            clock=monotonic()
            arm=Arm(name)
            trace=replay(arm,frames,arrivals,alpha,.25 if benchmark or feu else fixed)
            if stop():break
            actual_wall=monotonic()-clock
            errors=[]
            for i,(r,fr) in enumerate(zip(trace,frames,strict=True)):
                r.update(arm.trace.get(i+1,{}))
                r['slot_overrun']=r['finish_time']>r['available_time']+r['slot_allowance']
                r['physical_period_s']=float(.5 if i==0 else arrivals[i]-arrivals[i-1])
                value=r['candidate'];error=so3_error_degrees(value,truth) if value is not None else None
                errors.append(error)
                if r.get('fresh_output') and 'initial_rotation' in r:
                    incumbent=r['initial_rotation']
                    r['geometric_improvement_deg']=so3_error_degrees(incumbent,truth)-error
                    r['candidate_changed']=not np.array_equal(incumbent,value)
                    r['objective_improvement']=score(fr,incumbent)-score(fr,value)
            events={}
            for threshold in (.5,1.,2.):
                count=0; events[str(threshold)]=None
                for row,error in zip(trace,errors,strict=True):
                    count=count+1 if row['fresh_output'] and error is not None and error<=threshold else 0
                    if count==5:
                        events[str(threshold)]=row['output_time'];break
            receipt=dict(ordinal=idx,partition=track.partition,scene=sha256(track.scene.encode()).hexdigest()[:16],
                   arm=name,slot=slot,trace=trace,stable=events,so3_error=errors,final_so3_deg=errors[-1],
                   prep_seconds=prep,replay_seconds=actual_wall,worker=shard,end_to_end_prepared_replay_s=prep+actual_wall)
            atomic_json(root/stage/f'{idx:03}'/slot/f'{name}.json',receipt)
            atomic_json(root/f'LIVE-{stage}-{shard}.json',dict(last=[idx,slot,name],at=time(),replay_seconds=actual_wall))

try:
    run()
except WorkLimitExceeded:
    raise SystemExit(75) from None
