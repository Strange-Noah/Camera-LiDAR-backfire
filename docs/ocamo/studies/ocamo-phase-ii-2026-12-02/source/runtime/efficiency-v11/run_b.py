"""Audit paired timestamp metadata and exercise Original on a causal real track."""
from copy import deepcopy
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter,process_time
import resource,sys

import numpy as np
from phase_ii.archive import Archive, prepare_frame
from phase_ii.common import atomic_json,population
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.search import paper_tracker,theta3
from realtime import DeadlineReached, causal_replay

root=Path(sys.argv[1])
archive=Archive()
rows=population()
by_sample={}
for track in rows:
    by_sample.setdefault(track.tokens,replace(track,camera="LIDAR_TOP"))
metadata=archive.camera_metadata((*rows,*by_sample.values()))
def stats(x):
    return dict(count=len(x),p50=float(np.percentile(x,50)),p95=float(np.percentile(x,95)),
                p99=float(np.percentile(x,99)),minimum=float(min(x)),maximum=float(max(x)))
pairs=[]
for row in rows:
    camera=[metadata[t,row.camera][2] for t in row.tokens]
    lidar=[metadata[t,"LIDAR_TOP"][2] for t in row.tokens]
    delta=np.diff(np.maximum(camera,lidar))*1e-6
    if min(delta)<=0:
        raise ValueError(f"nonmonotonic paired arrivals for {row.scene}/{row.camera}")
    pairs.append(dict(scene=row.scene,camera=row.camera,partition=row.partition,
        intervals_seconds=delta.tolist(),camera_minus_lidar_seconds=((np.asarray(camera)-lidar)*1e-6).tolist()))
intervals=np.array([x for row in pairs for x in row["intervals_seconds"]])
offsets=np.array([x for row in pairs for x in row["camera_minus_lidar_seconds"]])
atomic_json(root/"OBSERVATION_TIMESTAMPS.json",dict(tracks=216,observations=len(offsets),
    spacing=stats(intervals),effective_hz_by_interval=stats(1/intervals),camera_minus_lidar=stats(offsets),
    paired_metadata_missing=0,gaps_above_one_second=int(sum(intervals>1)),
    source="Matched sample_token and keyframe camera/LIDAR_TOP metadata; availability=max(sensor timestamps)",
    limitations="Hardware transport latency and raw sensor extraction are outside this archive audit.",by_track=pairs))
track=population("train",pilot=True)[0]
geometry,truth=archive.geometry(track,metadata)
arrival=[max(metadata[t,track.camera][2],metadata[t,"LIDAR_TOP"][2])/1e6 for t in track.tokens]
del truth
evaluator=RAEE()
preparation=[]
def load(i):
    begin=perf_counter()
    packet=archive.packet(track,i,keys=("xyz","image_edge_xy","feature_id","weights"))
    loaded=perf_counter()
    frame=prepare_frame(evaluator,packet,geometry[i])
    preparation.append(dict(archive_seconds=loaded-begin,index_and_coordinates_seconds=perf_counter()-loaded))
    return frame

def original_loss(frame,theta):
    from ocamo.full_method.core import project
    from scipy.spatial.transform import Rotation
    theta=theta3(theta)
    points=Rotation.from_rotvec(theta).inv().apply(frame.points)
    uv,visible=project(points,frame.intrinsic,*frame.image_size)
    distances,_=frame.tree.query(uv[visible],k=10)
    return -float(frame.weights[visible]@np.exp(-distances**2/162).sum(axis=1))
perfect=paper_tracker(np.zeros(3))
baseline=[]
for i in range(40):
    frame=load(i)
    samples=[]
    def measured(theta):
        begin=perf_counter()
        result=original_loss(frame,theta)
        samples.append(perf_counter()-begin)
        return result
    start,cpu=perf_counter(),process_time()
    perfect.update(measured)
    elapsed=perf_counter()-start
    assert len(samples)==7
    baseline.append(dict(kernel_ready_wall_seconds=elapsed,cpu_seconds=process_time()-cpu,
        loss_eval_seconds=sum(samples),tracker_and_statistics_seconds=max(0.,elapsed-sum(samples)),**preparation[-1]))
reference=stats([r["kernel_ready_wall_seconds"] for r in baseline])
adaptive=paper_tracker(np.zeros(3))
def step(prefix,meter,publish):
    global adaptive
    trial=deepcopy(adaptive)
    frame=prefix[-1]
    trial.update(lambda x:meter.operation(original_loss,frame,x))
    if publish(theta3(trial.theta)):
        adaptive=trial
prepared_live=[]
trace=causal_replay(arrival,load,step,alpha=.5,initial_period=.5)
assert len(trace)==40
atomic_json(root/"ORIGINAL_REALTIME_SMOKE.json",dict(
    test="one frozen Train track, CPU one numerical thread on shared Pod", status="REAL_SMOKE",
    benchmark=baseline,kernel_ready_p95_seconds=reference["p95"],
    kernel_ready_wall_summary=reference,original_logical_FEU=280,policy="causal anytime alpha=0.5; initial period declared 0.5s",
    trace=trace,output_latency_seconds=stats([x["output_latency"] for x in trace if x["output_latency"] is not None]),
    deadline_misses=sum(x["deadline_miss"] for x in trace),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    scope="archived extracted inputs and frozen Oracle weights; no raw feature extraction or fleet deployment claim"))
