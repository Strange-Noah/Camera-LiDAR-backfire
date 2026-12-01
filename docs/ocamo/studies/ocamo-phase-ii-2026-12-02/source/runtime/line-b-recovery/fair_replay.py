"""Freeze the physical-time development comparison for the first accepted solver pair."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter,time
import json,sys,os
from fair_arm import Arm
import numpy as np
from scipy.spatial.transform import Rotation
from ocamo.full_method.core import project
from phase_ii.archive import Archive,prepare_frame
from phase_ii.common import Job,PROTOCOL,WorkLimitExceeded,atomic_json,file_digest,population
from phase_ii.line_b.experiments import so3_error_degrees
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.realtime import causal_replay,DeadlineReached
from phase_ii.line_b.search import LIMIT,paper_tracker

root=Path(sys.argv[1]); deadline=int(sys.argv[2]); shard=int(sys.argv[3])
accepted=root.parent/'ocamo-efficiency-acceptance-1796058026'
timing=json.loads((root.parent/'OBSERVATION_TIMESTAMPS.json').read_bytes())
timing_rows={(r['scene'],r['camera']):r for r in timing['by_track']}
budget=json.loads((accepted/'B_BUDGET_FREEZE.json').read_bytes())
plan=json.loads(Path(sys.argv[4]).read_bytes())
phase=plan['phase']
matrix=plan['matrix']
tracks=population(plan['partition']) if 'partition' in plan else population('train')+population('validation')
if phase=='b12':
    tracks=tracks+population('test')
    assert len(tracks)==216
    if file_digest(Path(sys.argv[4]))!=json.loads((root/'B12_SCOPE_FREEZE.json').read_bytes())['plan_sha256']:
        raise ValueError('B12 plan changed after freeze')
archive=Archive()
allowed=set(plan.get('cases',[]))
worklist=[i for i in range(shard,len(tracks),2) if any(
    not allowed or f'{tracks[i].partition}/{i}/{arm}/alpha-{row["alpha"]:g}' in allowed
    for row in matrix for arm in row['arms'])]
if phase=='test':
    freeze=json.loads((root/'B2_PRETEST_FREEZE.json').read_bytes())
    assert freeze['test_tracks']==len(tracks)==108 and freeze['population_sha256']==file_digest(PROTOCOL/'population.json')
    assert freeze['test_plan_sha256']==file_digest(Path(sys.argv[4]))
if not worklist:
    raise SystemExit(0)
metadata=archive.camera_metadata([tracks[i] for i in worklist])
policy=dict(experiment='b2-fair-observation-clock-v1', phase=phase,
            device=os.environ['OCAMO_B_HARDWARE'],threads_per_worker=1,workers=2,
            slots='starts at sensor availability; previous measured interval, zero carryover',
            population=file_digest(PROTOCOL/'population.json'),
            basis=file_digest(accepted/'B_BUDGET_FREEZE.json'),
            source=file_digest(Path(__file__)),policy_source=file_digest(Path(__file__).with_name('fair_arm.py')),
            schaul_source=file_digest(Path(__file__).with_name('observation_sgd.py')),latest_valid_output=True)
atomic_json(root/f'B_FAIR_{phase}_MANIFEST_{shard}.json',policy)
previous=root.parent/'ocamo-formal-b-1796069780'
old_comparison=json.loads((previous/'B_PHYSICAL_COMPARISON.json').read_bytes())
assert sum(x['tracks'] for x in old_comparison['groups']) == 1080
summaries={}
def stopped():
    return (root/'BUDGET_STOP').exists() or time()+40>=deadline
def score(frame,theta):
    uv,visible=project(Rotation.from_rotvec(theta).inv().apply(frame.points),frame.intrinsic,*frame.image_size)
    d=frame.tree.query(uv[visible],k=10)[0]
    return -float(frame.weights[visible]@np.exp(-d*d/162).sum(axis=1))
for idx in worklist:
    if stopped():break
    track=tracks[idx]
    identity=dict(track=track.tokens,scene=track.scene,camera=track.camera,condition=track.condition)
    prepared=None
    geometry=None
    preparation=None
    arrival=np.r_[0.,np.cumsum(timing_rows[track.scene,track.camera]['intervals_seconds'])]
    for entry in matrix:
        alpha=entry['alpha']
        for method in entry['arms']:
            if stopped():break
            allowance='original-matched' if alpha is None else f'alpha-{alpha:g}'
            if allowed and f'{track.partition}/{idx}/{method}/{allowance}' not in allowed:continue
            spec=dict({k:v for k,v in policy.items() if k!='phase'},alpha=alpha,method=method)
            support=method.split('--')[0]
            assert support in ('current','prefix')
            namespace='line-b-b12' if phase=='b12' else 'line-b-fair'
            job=Job(root/namespace/track.partition/f'{idx:03}'/f'{method}-{allowance}',identity,spec)
            def run(_):
                global prepared,geometry,preparation
                if prepared is None:
                    start=perf_counter()
                    # Only the replay environment owns these data. The policy receives arrived frames.
                    geometry,offline_truth=archive.geometry(track,metadata)
                    evaluator=RAEE()
                    prepared=tuple(prepare_frame(evaluator,archive.packet(track,i,keys=('xyz','image_edge_xy','feature_id','weights')),g)
                                   for i,g in enumerate(geometry))
                    preparation=dict(seconds=perf_counter()-start,offline_truth=offline_truth)
                arm=Arm(method)
                def step(prefix,meter,publish):
                    if stopped():
                        raise DeadlineReached('provider stop pending')
                    arm.step(prefix,meter,publish,score)
                slots={'reference_seconds':budget['kernel_ready_p95_seconds']} if alpha is None else {'alpha':alpha,'initial_period':.5}
                trace=causal_replay(arrival,lambda i:prepared[i],step,strict=True,**slots)
                if stopped(): raise WorkLimitExceeded('provider stop pending; replay this case on recovery')
                errors=[]
                for row in trace:
                    candidate=row['candidate']
                    errors.append(so3_error_degrees(candidate,preparation['offline_truth']) if candidate is not None else None)
                    work=arm.trace.get(row['observation'],{})
                    row.update(work)
                    row['logical_FEU']=work.get('frame_evaluations',0)
                    row['physical_FEU']=row['logical_FEU']+work.get('derivative_frames',0)
                    row['quota_boundary']=work.get('quota_boundary',False)
                    row['support_observations']=list(range(1,row['observation']+1)) if support=='prefix' else [row['observation']]
                    row['slot_overrun']=row['finish_time']>row['available_time']+row['slot_allowance']
                calibration={}
                for threshold in (.5,1.,2.):
                    count=0; hits=None
                    for row,error in zip(trace,errors):
                        count=count+1 if row['fresh_output'] and error is not None and error<=threshold else 0
                        if count==5:
                            hits=dict(output_time=row['output_time'],observation=row['observation'],
                                      compute_seconds=sum(x['finish_time']-x['start_time'] for x in trace[:row['observation']]))
                            break
                    calibration[str(threshold)]=hits
                return dict(trace=trace,so3_error=errors,stable_calibration=calibration, kernel_ready=True,
                    hardware=os.environ['OCAMO_B_HARDWARE'],
                    scene=track.scene,camera=track.camera,condition=track.condition,
                    prep_seconds_outside_kernel=preparation['seconds'],
                    right_censored={k:v is None for k,v in calibration.items()},final_so3_error=errors[-1],
                    next_arrival_misses=sum(r['deadline_miss'] for r in trace),
                    slot_overruns=sum(r['slot_overrun'] for r in trace),
                    quota_boundaries=sum(r['quota_boundary'] for r in trace))
            result=job.execute(run)
            key=f'{track.partition}/{idx}/{method}/{allowance}'
            summaries[key]=dict(status=result['status'],wall_seconds=result['wall_seconds'],
                      next_arrival_misses=result.get('output',{}).get('next_arrival_misses'),
                      error=result.get('error'))
            atomic_json(root/f'B_FAIR_{phase}_PROGRESS_{shard}.json',summaries)
