"""E3-T privileged replay using the frozen optical loss and real camera arrivals."""
from dataclasses import replace
import gzip
import hashlib
import json
from math import ceil
import os
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation

from online_ablation import offline_geometry
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.search import paper_tracker
from replay import bounded_replay, original_replay, subset_frame
from truncation import ranked_conditions

TIMING=('optimizer_only','kernel_ready_end_to_end','archive_to_output_end_to_end')


def execute(track,inputs,restore,check,scales,prior,camera):
    affinity=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{affinity[0]})
    cpu=next(line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
             if line.startswith('model name'))
    camera={x['token']:x for x in camera}
    geometry=[x['states'][track['camera']] for x in prior['geometry']['records'][:40]]
    origin=camera[inputs[0]['token']]['timestamp']
    timing=tuple((camera[f['token']]['timestamp']-origin)*1e-6 for f in inputs)
    radius=np.repeat(np.deg2rad([.01,.1,.5]),13)
    sizes={}
    def loader(i):
        check()
        before=monotonic()
        unit=inputs[i]
        meta,path=restore(unit['meta'],unit['npz'])
        with gzip.open(meta,'rt') as stream:
            identity=json.load(stream)
        assert (identity['scene'],identity['camera'],identity['token'])==(track['scene'],track['camera'],unit['token'])
        with np.load(path,allow_pickle=False) as z:
            ids=z['feature_id']; oracle=z['weights'][6].astype(float)
            assert z['conditions'].tolist()==[track['condition']] and len(ids)==identity['features']
            gt_loss=z['gt_loss'].reshape(-1).astype(float)
            con=z['delta'][[1,3,5],:26].reshape(39,2,len(ids)).transpose(2,0,1).astype(float)
            points=z['xyz']; edges=z['image_edge_xy']
        odd=(con[:,:,0]-con[:,:,1])/(2*radius)
        even=con.sum(axis=2)/radius**2
        q=np.column_stack((odd/np.repeat(scales['s_a'],13),even/np.repeat(scales['s_c'],13)))
        saved=prior['truncated']['frames'][i]
        assert saved['frame']==i and saved['features']==len(ids)
        hashes={(x['selector'],x['retention']):x['subset_sha256'] for x in saved['conditions']}
        ranks=ranked_conditions(ids,q,oracle,gt_loss)
        # Only frozen privileged identities and weights enter the optimizer. GT pose is unseen.
        cam=camera[unit['token']]
        geo=geometry[i]
        assert prior['geometry']['records'][i]['sample_token']==unit['token']
        assert cam['camera']==track['camera'] and cam['timestamp']==int(geo['camera_timestamp'])
        pose=np.asarray(geo['perturbed_camera2lidar'])
        evaluator=RAEE()
        frame=evaluator.prepare_frame((points-pose[:3,3])@pose[:3,:3],cam['intrinsics'],edges,cam['size'],np.ones(len(ids)),ids)
        sizes[i]=monotonic()-before
        return frame,oracle,ranks,hashes

    def policy(label,rho,mode):
        def use(item,pose,i):
            frame,w,rank,hashes=item
            if label=='full':
                return replace(frame,weights=w),{'features':len(w),'weight_mass':float(w.sum())}
            ids=np.sort(rank[label][:ceil(len(w)*rho)])
            sha=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
            assert sha==hashes[label,rho]
            sub=subset_frame(frame,ids,w,mode)
            return sub,{'features':len(ids),'subset_sha256':sha,
                        'weight_mass':None if sub is None else float(sub.weights.sum())}
        return use

    cache=tuple(loader(i) for i in range(40))
    built_input_seconds=dict(sizes)
    rows=[]
    truth=Rotation.from_matrix(geometry[0]['injected_Q']).inv().as_rotvec()
    def append(trace,**identity):
        assert [x['observation'] for x in trace]==list(range(1,41))
        rows.append({**identity,'trace':offline_geometry(trace,truth)})
    for label,rho in (('full',1.),*((x,r) for x in ('T1','T2') for r in (.01,.05,.1,.2,.5))):
        check()
        result=original_replay(timing,cache.__getitem__,policy(label,rho,'raw'),
                               lambda:paper_tracker(np.zeros(3)),check)
        append(result,selector=label,retention=rho,optimizer='SGDSchaul',resource='original',timing='native_replay')

    # Qualify each strict budget and clock on the same T2 raw 5% population.
    # Archive-to-output reads the current data over its authorized R2 path during the slot.
    for arm in ('Q','T'):
        for resource in (None,.02,.05):
            for clock in TIMING:
                check()
                load=loader if clock=='archive_to_output_end_to_end' else cache.__getitem__
                trace=bounded_replay(timing,load,policy('T2',.05,'raw'),
                                     optimizer=arm,resource=resource,timing=clock,check=check)
                append(trace,selector='T2',retention=.05,optimizer=arm,resource=resource,timing=clock)
    return {'scope':'real track qualification of raw original controls and one privileged strict budget condition',
            'cpu_model':cpu,'pinned_core':affinity[0],'input_preparation_seconds':built_input_seconds,
            'cases':rows}
