"""Matched isolated online qualification of the three SGR learned-data paths."""
from dataclasses import replace
from math import ceil
from time import monotonic, process_time, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from instrumented_arm import Arm
from observation_source import exact_original_loss
from online_ablation import ARMS, INITIAL_PERIOD, REFERENCE_SECONDS, ReplayClock, offline_geometry
from phase_ii.line_b.exact import SIGMA
from phase_ii.line_b.realtime import DeadlineReached
from sgr_pilot import order
from supplement_clock import causal_replay


def nearest_score(frame, pose):
    points=Rotation.from_rotvec(pose).inv().apply(frame.points)
    projected=points@frame.intrinsic.T
    with np.errstate(divide='ignore',invalid='ignore'):
        uv=projected[:,:2]/projected[:,2:3]
    width,height=frame.image_size
    visible=(points[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    score=np.zeros(len(points))
    if visible.any():
        d,_=frame.tree.query(uv[visible],k=1,workers=1)
        score[visible]=np.exp(-d**2/(2*SIGMA**2))
    return score


def pose_policy(path, observation, frame, theta, i, full_predict):
    t=monotonic()
    if path=='full':
        w,details=full_predict(observation,theta,i,'N2')
        return replace(frame,weights=w),{**details,'retained':len(w),'loss_features':len(w),'selector_s':0.}
    n=len(frame.points)
    idx=order(frame.feature_ids,nearest_score(frame,theta))[:ceil(.1*n)]
    select_s=monotonic()-t
    reduced=replace(observation,static_x0={name:(value[:,idx] if name.startswith("pre_") else value[idx])
                                          for name,value in observation.static_x0.items()},
                    point_xyz=observation.point_xyz[idx])
    if hasattr(observation,'reference_x0'):
        reduced.reference_x0=observation.reference_x0[idx]
    w,details=full_predict(reduced,theta,i,'N2')
    if path=='predictor_only':
        full=np.ones(n); full[idx]=w
        return replace(frame,weights=full),{**details,'retained':len(w),'loss_features':n,'selector_s':select_s}
    sub=replace(frame,points=frame.points[idx],norms=frame.norms[idx],feature_ids=frame.feature_ids[idx],weights=w)
    return sub,{**details,'retained':len(w),'loss_features':len(w),'selector_s':select_s}


def replay(timestamps, load_current, predict, check, path, timing,resource,optimizer):
    clock=ReplayClock('optimizer_only' if timing=='optimizer_only' else 'end_to_end')
    if optimizer not in ('S','Q','T'):
        raise ValueError('Optimizer is outside the frozen local set')
    arm=Arm(ARMS[optimizer])
    active=np.zeros(3)
    metrics={}
    def load(i):
        check()
        return clock.prepare(load_current,i)
    def step(prefix,meter,publish):
        nonlocal active
        check()
        i=len(prefix)-1
        start,cpu=monotonic(),process_time()
        before=active.copy()
        metrics[i]={'theta_before':before.tolist(),'completed_optimization':False}
        try:
            observation,frame=prefix[-1]
            prepared,details=meter.operation(clock.prepare,pose_policy,path,observation,frame,before,i,predict)
            metrics[i].update(details)
            meter.guard()
            def valid(candidate):
                nonlocal active
                if publish(candidate):
                    active=np.asarray(candidate,dtype=float).copy()
                    return True
                return False
            arm.step((prepared,)*(i+1),meter,valid,exact_original_loss)
            metrics[i]['completed_optimization']=True
        except DeadlineReached:
            metrics[i]['policy_or_optimizer_timeout']=True
            raise
        finally:
            metrics[i].update(wall_s=monotonic()-start,cpu_s=process_time()-cpu,
                              excluded_preparation_wall_s=clock.excluded_seconds)
    budget={'reference_seconds':REFERENCE_SECONDS} if resource is None else {
        'alpha':resource,'initial_period':INITIAL_PERIOD}
    trace=causal_replay(timestamps,load,step,strict=True,clock=clock,wait=sleep,**budget)
    for row in trace:
        i=row['observation']-1
        row.update(metrics.get(i,{}))
        row.update(arm.trace.get(i+1,{}))
    return trace


def pilot(track,check,commit,timestamps,load,predict,config):
    import os
    from pathlib import Path
    from resource import getrusage, RUSAGE_SELF
    affinity=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{affinity[0]})
    model=next((line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
               if line.startswith('model name')),'unknown')
    ready=tuple(load(i) for i in range(40))
    resource=config['resource']
    optimizer=config['optimizer']
    assert resource in (None,.02,.05)

    for path in ('full','predictor_only','full_subset'):
        for timing in ('optimizer_only','kernel_ready_end_to_end','archive_to_output_end_to_end'):
            check()
            trace=replay(timestamps,ready.__getitem__ if timing=='kernel_ready_end_to_end' else load,
                         predict,check,path,timing,resource,optimizer)
            assert [x['observation'] for x in trace]==list(range(1,41))
            commit(f'e4-{path}-{timing}',{'partition':'validation','track':0,
                   'pipeline':path,'timing':timing,'arm':optimizer,'share':resource,
                   'cpu_model':model,'pinned_core':affinity[0],'peak_rss_kib':getrusage(RUSAGE_SELF).ru_maxrss,
                   'trace':offline_geometry(trace,track.gt),
                   'scope':'One complete Validation trajectory, frozen N2, isolated thread; no deployment claim.'})
