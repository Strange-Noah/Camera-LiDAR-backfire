"""Freeze accepted M evidence and measure certified-vs-Oracle margin differences."""
from collections import Counter
from pathlib import Path
from time import perf_counter, time
import json
import signal
import sys

import numpy as np
from phase_ii.archive import Archive
from phase_ii.common import Job, WorkLimitExceeded, atomic_json, file_digest, identity, population
from phase_ii.line_a.cloud import frozen_module, load_track
from phase_ii.line_a.runner import _weights_at_window
from low_rank import max_margin, constrained_response

root=Path(sys.argv[1])
deadline=int(sys.argv[2])
frozen=root.parent.parent/'a-numerical'/'development'
def read(path):
    data=json.loads(path.read_bytes())
    if identity(data['state'])!=data['sha256']:
        raise ValueError(f'checkpoint integrity failure: {path}')
    return data['state']

rows={}
def add(key,path,certificate,oracle):
    if key in rows or certificate['status']!='ACCEPTED':
        raise ValueError(f'margin certificate mismatch: {key}')
    rows[key]=dict(path=str(path),sha256=file_digest(path),certificate=certificate,oracle_margin=oracle)
historical_oracle={}
for path in sorted(frozen.glob('*/*/checkpoint.json')):
    out=read(path)['output']
    key='-'.join((path.parent.parent.name,path.parent.name))
    historical_oracle[key]=out.get('alpha0',{}).get('gamma')
    if out['M']['status']=='ACCEPTED':
        add(key,path,out['M'],historical_oracle[key])
recovered=('9-15-16','9-26-27','9-3-4','9-36-37','9-37-38')
for key in recovered:
    path=root/'a-numerical'/key/'checkpoint.json'
    out=read(path)['output']
    if key not in rows:
        add(key,path,out['result'],historical_oracle.get(key))
for end in (1,5,10,20,40):
    path=frozen.parent/f'T{end}'/'checkpoint.json'
    key=f'0-0-{end}'
    add(key,path,read(path)['output']['M'],None)
if len(rows)!=528:
    raise ValueError(f'expected 528 accepted independent windows, got {len(rows)}')
atomic_json(root/'A_M_FREEZE.json',dict(count=len(rows),windows=rows,
            oracle='privileged archived numerical weight reference',status='FROZEN'))
def admit():
    return time()+45<deadline and not (root/'BUDGET_STOP').exists()
archive=Archive()
tracks=population('train',pilot=True)
frozen_data=frozen_module(Path('/tmp/ocamo-phase-ii-rc1/base'),'data')
cache={}
def weights(key):
    i,begin,end=map(int,key.split('-'))
    if i not in cache:
        cache.clear()
        cache[i]=load_track(archive,tracks[i],None,frozen_data,'X0')
    return _weights_at_window(cache[i],begin,end)
for key,row in rows.items():
    if row['oracle_margin'] is None:
        counts,q,z,y=weights(key)
        row['oracle_margin']=float(min(z@y))
    row['gain_lower']=row['certificate']['lower']-row['oracle_margin']
    row['gain_upper']=row['certificate']['upper']-row['oracle_margin']
    row['scene']=tracks[int(key.split('-')[0])].scene
gains=np.array([r['gain_lower'] for r in rows.values()])
qpoints=[0,.1,.5,.9,1]
chosen=sorted(rows,key=lambda k:rows[k]['gain_lower'])
samples=[chosen[int(x*(len(chosen)-1))] for x in (0.,.25,.5,.75,1.)]
witnesses={}
for key in samples:
    if not admit():break
    counts,p,z,y=weights(key)
    w,cert=max_margin(z,counts,iterations=300)
    w0,w1=z@y,z@w
    r0,r1=p@y,p@w
    witnesses[key]=dict(status=cert['status'],certified_at_frozen_bound=bool(float(min(w1))>=rows[key]['certificate']['lower']-1e-7),
        min_margin_oracle=float(min(w0)),min_margin_optimized=float(min(w1)),
        original_weak_row=int(np.argmin(w0)),optimized_weak_row=int(np.argmin(w1)),
        cap4_oracle=float(np.mean(y>=4.-1e-7)),cap4_optimized=float(np.mean(w>=4.-1e-7)),
        zero_oracle=float(np.mean(y<=1e-7)),zero_optimized=float(np.mean(w<=1e-7)),
        weight_absolute_change_quantiles=np.quantile(np.abs(w-y),qpoints).tolist(),
        restoring_row_delta_quantiles=np.quantile(w1-w0,qpoints).tolist(),
        response_rms_delta=float(np.sqrt(np.mean((r1-r0)**2))))
by_scene={}
for row in rows.values():by_scene.setdefault(row['scene'],[]).append(row['gain_lower'])
atomic_json(root/'A_M_MARGIN_ANALYSIS.json',dict(count=len(rows),window=rows,sample_witnesses=witnesses,
    quantiles=qpoints,gain_lower_quantiles=np.quantile(gains,qpoints).tolist(),
    by_scene={k:dict(windows=len(v),median=float(np.median(v))) for k,v in sorted(by_scene.items())},
    scope='frozen construction geometry and privileged Oracle comparison; representative witnesses only; no Test'))
def timeout(*_):
    raise WorkLimitExceeded('C+ bounded solve exceeded 240 seconds')
signal.signal(signal.SIGALRM,timeout)
c_summary={}
for end in (1,5,10,20,40):
    if not admit():break
    source=root/'a-numerical'/f'C-T{end}'/'checkpoint.json'
    prior=read(source)['output']['C']
    pending={a:v for a,v in prior.items() if v['status']!='ACCEPTED'}
    if not pending:continue
    counts,p,z,y=weights(f'0-0-{end}')
    oracle=float(min(z@y));w,_=max_margin(z,counts,iterations=300)
    lower=float(min(z@w))
    for label,ticket in pending.items():
        if not admit():break
        alpha=float(label)
        def run(_):
            signal.alarm(min(240,max(1,deadline-int(time())-25)))
            try:
                start=perf_counter()
                floor=(1-alpha)*oracle+alpha*lower
                _,cert=constrained_response(p,z,counts,y,(1-alpha)*y+alpha*w,floor,iterations=220)
                return dict(certificate=cert,seconds=perf_counter()-start,prior=ticket,floor=floor)
            finally:
                signal.alarm(0)
        key=f'C-T{end}-{label}'
        job=Job(root/'a-numerical-continuation'/key,dict(source_sha256=file_digest(source),alpha=alpha,window=[0,end]),
                dict(iterations=220,wall_seconds=240))
        c_summary[key]=job.execute(run)
        atomic_json(root/'A_C_CONTINUATION_PROGRESS.json',dict(jobs=c_summary,prior_accepted=3))
