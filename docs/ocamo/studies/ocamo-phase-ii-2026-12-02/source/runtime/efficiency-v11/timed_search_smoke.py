from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from ocamo.full_method.core import project
from phase_ii.archive import Archive,prepare_frame
from phase_ii.common import atomic_json,population
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.search import LIMIT
from realtime import causal_replay,timed_minimize

root=Path(sys.argv[1])
arc=Archive()
track=population('train',pilot=True)[0]
timestamps=json.loads((root/'OBSERVATION_TIMESTAMPS.json').read_bytes())
row=next(r for r in timestamps['by_track'] if r['scene']==track.scene and r['camera']==track.camera)
arrival=np.r_[0.,np.cumsum(row['intervals_seconds'])]
meta=arc.camera_metadata((track,))
geom,_=arc.geometry(track,meta)
base=json.loads((root/'ORIGINAL_REALTIME_SMOKE.json').read_bytes())
budget=float(np.percentile([x['archive_seconds']+x['index_and_coordinates_seconds']+x['kernel_ready_wall_seconds'] for x in base['benchmark']],95))
def loss(frame,theta):
    uv,vis=project(Rotation.from_rotvec(theta).inv().apply(frame.points),frame.intrinsic,*frame.image_size)
    distances=frame.tree.query(uv[vis],k=10)[0]
    return -float(frame.weights[vis]@np.exp(-distances**2/162).sum(axis=1))
output={}
for method in ('Powell','DIRECT','BOBYQA'):
    evaluator=RAEE()
    def load(i):
        packet=arc.packet(track,i,keys=('xyz','image_edge_xy','feature_id','weights'))
        return prepare_frame(evaluator,packet,geom[i])
    records=[]
    theta=np.zeros(3)
    def step(prefix,meter,publish):
        global theta
        result=timed_minimize(method,lambda q:loss(prefix[-1],q),theta,[(-LIMIT,LIMIT)]*3,
                              meter,publish,evaluation_estimate=base['kernel_ready_p95_seconds']/7)
        records.append(result)
        if result['incumbent']:
            theta=np.asarray(result['incumbent'][1])
    trace=causal_replay(arrival,load,step,reference_seconds=budget,strict=True)
    output[method]=dict(trace=trace,cases=records,frames=len(trace),
        published=sum(r['fresh_output'] for r in trace),misses=sum(r['deadline_miss'] for r in trace),
        budget_expirations=sum(r['budget_expired'] for r in trace),calls=sum(r['calls'] for r in records))
    atomic_json(root/'TIMED_LIBRARY_SMOKE.json',dict(budget_seconds=budget,methods=output,
       status='REAL_SHARED_CPU_SCREEN',scope='strict, current-frame exact Oracle objective; one Train track; reference budget is provisional'))
print({k:{j:v[j] for j in ('frames','published','misses','budget_expirations','calls')} for k,v in output.items()})
