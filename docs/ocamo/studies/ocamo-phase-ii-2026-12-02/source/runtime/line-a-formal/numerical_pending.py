"""Resume unresolved response-space certificates on the frozen A0 development cohort."""
from pathlib import Path
from time import time,perf_counter
import json,sys
import numpy as np
from phase_ii.archive import Archive
from phase_ii.common import Job,atomic_json,population
from phase_ii.line_a.cloud import frozen_module,load_track
from phase_ii.line_a.runner import _weights_at_window
from low_rank import max_margin,constrained_response

root=Path(sys.argv[1]);deadline=int(sys.argv[2])
old=root.parent.parent/'a-numerical'
track_set=population('train',pilot=True)
base=Path('/tmp/ocamo-phase-ii-rc1/base')
archive=Archive()
data=frozen_module(base,'data')
reports={}
need=[]
for artifact in sorted((old/'development').glob('*/*/checkpoint.json')):
    state=json.loads(artifact.read_bytes())['state']
    previous=state.get('output',{}).get('M')
    if not previous or previous.get('status')!='ACCEPTED':
        i=int(artifact.parent.parent.name)
        begin,end=map(int,artifact.parent.name.split('-'))
        need.append((i,begin,end,previous))
for i,begin,end,previous in need:
    if time()+60>=deadline or (root/'BUDGET_STOP').exists():break
    spec=track_set[i]
    raw=load_track(archive,spec,None,data,'X0')
    def solve(_):
        ns,p,z,y=_weights_at_window(raw,begin,end)
        start=perf_counter();w,receipt=max_margin(z,ns,iterations=300)
        return dict(window=(begin,end),previous=previous,elapsed=perf_counter()-start,result=receipt,
                    achieved=float(min(z@w)),variables=len(y),constraint_rows=len(z))
    ident=f'{i}-{begin}-{end}'
    j=Job(root/'a-numerical'/ident,dict(scene=spec.scene,camera=spec.camera,condition=spec.condition),
           dict(window=(begin,end),iterations=300,loss='M'))
    reports[ident]=j.execute(solve)
    atomic_json(root/'A_NUMERICAL_PROGRESS.json',dict(total=len(need),M=reports,phase='unresolved M'))
# A0 C+ is independent of training and retains the certified incumbent bound.
spec=track_set[0]
raw=load_track(archive,spec,None,data,'X0')
reference=json.loads((old/'summary.json').read_text())
front={}
for length in (1,5,10,20,40):
    if time()+60>=deadline or (root/'BUDGET_STOP').exists():break
    def solve(_):
        ns,p,z,y=_weights_at_window(raw,0,length)
        original_margin=float(min(z@y))
        w,m=max_margin(z,ns,iterations=300)
        feasible=float(min(z@w));rows={}
        masses=np.add.reduceat(y,np.r_[0,np.cumsum(ns)[:-1]])
        if max(np.max(abs(masses-ns)),max(0.,-min(y),max(y)-4.))<=1e-7:
            for a in (.5,1.):
                mix=(1-a)*y+a*w
                floor=(1-a)*original_margin+a*feasible
                start=perf_counter()
                rec=constrained_response(p,z,ns,y,mix,floor,iterations=100)[1]
                rows[str(a)]=dict(rec,seconds=perf_counter()-start,feasible_floor=floor)
        return dict(M=m,C=rows,previous=reference[f'T{length}']['output']['C'])
    label=f'C-T{length}'
    job=Job(root/'a-numerical'/label,dict(scene=spec.scene,camera=spec.camera,condition=spec.condition),
            dict(window=(0,length),iterations=100,loss='C+'))
    front[label]=job.execute(solve)
    atomic_json(root/'A_NUMERICAL_PROGRESS.json',dict(total=len(need),M=reports,C=front,
      open_gates=['full C+ population','frozen v1 M2-G checkpoint for G0 audit']))
