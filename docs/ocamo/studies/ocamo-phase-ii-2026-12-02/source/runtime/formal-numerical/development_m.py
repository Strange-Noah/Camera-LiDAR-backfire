"""Advance certified M and Oracle C0 on all frozen numerical development tracks."""

from dataclasses import asdict
from pathlib import Path
from time import time
import json,sys
import numpy as np

from low_rank import max_margin
from phase_ii.archive import Archive
from phase_ii.common import Job, atomic_json, population
from phase_ii.line_a.cloud import frozen_module, load_track
from phase_ii.line_a.runner import _weights_at_window
from phase_ii.line_a.weight_space import frame_sums

root=Path(sys.argv[1])
deadline=int(sys.argv[2])
archive=Archive(sys.argv[3])
data=frozen_module(Path('/tmp/ocamo-phase-ii-rc1/base'),'data')
initial=json.loads((root/'a-numerical'/'summary.json').read_bytes())
summary={}
for i,track in enumerate(population('train',pilot=True)):
    if time()+120>=deadline:
        break
    t=load_track(archive,track,None,data,'X0')
    result=dict(windows=0,m_certified=0,c0_certified=0,failures=[])
    for begin,end in [(j,j+1) for j in range(40)]+[(0,j) for j in (5,10,20,40)]:
        if time()+50>=deadline:
            break
        if i==0 and begin==0 and f'T{end}' in initial:
            state=initial[f'T{end}']
        else:
            job=Job(root/'a-numerical'/'development'/str(i)/f'{begin}-{end}',asdict(track),
                    dict(method='response-space-v1',begin=begin,end=end))
            def operation(_):
                counts,p,z,teacher=_weights_at_window(t,begin,end)
                mass=float(max(abs(frame_sums(counts)@teacher-counts),default=0))
                box=float(max(0.,-teacher.min(),teacher.max()-4))
                gamma=float(min(z@teacher))
                _,m=max_margin(z,counts,iterations=110)
                return dict(M=m,alpha0=dict(gamma=gamma,objective=0.,max_frame_sum_error=mass,max_box_error=box,
                  status='CERTIFIED_WITHIN_FROZEN_TOLERANCE' if max(mass,box)<=1e-7 else 'ARCHIVED_TEACHER_VIOLATION'))
            state=job.execute(operation)
        if state['status']=='accepted':
            result['windows']+=1
            result['m_certified']+=state['output']['M']['status']=='ACCEPTED'
            result['c0_certified']+=state['output']['alpha0']['status']=='CERTIFIED_WITHIN_FROZEN_TOLERANCE'
        else:
            result['failures'].append(dict(window=[begin,end],error=state.get('error')))
    summary[str(i)]=result
    atomic_json(root/'a-numerical'/'development-summary.json',summary)
