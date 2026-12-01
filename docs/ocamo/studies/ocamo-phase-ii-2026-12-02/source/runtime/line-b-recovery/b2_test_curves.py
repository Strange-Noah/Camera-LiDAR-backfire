"""Offline exact Curve A/B/C/G on all locked B2 Test traces."""
from collections import defaultdict,Counter
from pathlib import Path
import json,os,subprocess,sys
from time import time
import numpy as np
from scipy.spatial.transform import Rotation

from fair_curves import case
from phase_ii.archive import Archive
from phase_ii.common import Job,PROTOCOL,WorkLimitExceeded,atomic_json,file_digest,population
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.experiments import ReferenceCandidate,build_reference,ceiling_metrics
from phase_ii.line_b.runner import LoadedTrack
from phase_ii.line_b.search import LIMIT

root=Path(sys.argv[1]); deadline=int(sys.argv[2])
freeze_path=root/'B2_PRETEST_FREEZE.json'
policy=json.loads(freeze_path.read_bytes())
assert policy['test_tracks']==108 and policy['population_sha256']==file_digest(PROTOCOL/'population.json')
cohort=population('test')
if len(sys.argv)==3:
    cores=sorted(os.sched_getaffinity(0))
    workers=[]
    for i in (0,1):
        with (root/f'B2-Test-ABCG-{i}.log').open('a') as log:
            w=subprocess.Popen(['taskset','-c',str(cores[i]),'timeout','--kill-after=10',str(max(1,int(deadline-time()-30))),
                              sys.executable,'-B',__file__,str(root),str(deadline),str(i)],stdout=log,stderr=log)
            workers.append(w)
    codes=[w.wait() for w in workers]
    raw={}
    for f in sorted((root/'B2_TEST_ABCG_by_track').glob('*/checkpoint.json')):
        row=json.loads(f.read_bytes())['state']
        raw[f.parent.name]=row
    groups=defaultdict(list)
    for row in raw.values():
        if row['status']=='accepted':
            for tag,block in row['output']['curves'].items():
                for prefix,metrics in block.items():groups[(tag,prefix)].append(metrics)
    stats=[dict(arm=k[0],prefix=int(k[1]),tracks=len(v),**{
        name+'_median':float(np.median([q[name] for q in v])) for name in ('A','B','C','G')})
        for k,v in sorted(groups.items())]
    n=sum(r['status']=='accepted' for r in raw.values())
    atomic_json(root/'B2_TEST_ABCG.json',dict(accepted=n,expected=108,stats=stats,exit_codes=codes,
        scope='offline exact finite-bank diagnostic; fresh cumulative scores; no new reference search',
        status='complete' if n==108 else 'partial',failures={k:r.get('error') for k,r in raw.items() if r['status']!='accepted'}))
    raise SystemExit(0 if n==108 else 1)

shard=int(sys.argv[3]);archive=Archive(); metadata=archive.camera_metadata(cohort[shard::2])
directions=json.loads((PROTOCOL/'directions.json').read_bytes())
radii=json.loads((PROTOCOL/'oracle_design.json').read_bytes())['radii_deg']
counts={}
for i in range(shard,len(cohort),2):
    if time()+150>=deadline or (root/'BUDGET_STOP').exists():break
    t=cohort[i]
    job=Job(root/'B2_TEST_ABCG_by_track'/f'{i:03}',
           dict(scene=t.scene,camera=t.camera,observations=t.tokens),
           dict(config=file_digest(freeze_path),code=file_digest(Path(__file__)),new_search_calls=0))
    def score(_):
        source=LoadedTrack(archive,t,RAEE(),metadata=metadata)
        source.load_until(40)
        gt=Rotation.from_rotvec(source.truth)
        bank=[ReferenceCandidate((0.,0.,0.),'zero_native',False)]
        def add(delta,label):
            theta=(gt*Rotation.from_rotvec(delta)).as_rotvec()
            if np.all(np.abs(theta)<=LIMIT):
                bank.append(ReferenceCandidate(tuple(theta),label,True))
        for v in source.reference_bank:add(v,'archive_powell')
        for deg in radii:
            for axis in directions['A']+directions['B']:
                add(np.deg2rad(deg)*np.asarray(axis),'archive_oracle_probe')
        reference=build_reference(source.original,bank,immutable_input_id=source.input_id,
                                 extra_calls=0,cpu_seconds=210.)
        results={}
        cache={}
        for alpha in policy['alphas']:
            for method in policy['test_methods']:
                if time()+30>=deadline or (root/'BUDGET_STOP').exists():
                    raise WorkLimitExceeded('offline replay lease')
                trace=case(root,i,t,method,alpha,'line-b-fair')
                if trace is None:raise ValueError(f'unavailable exact trace {method}/{alpha}')
                measures={}
                for prefix in (5,10,20,40):
                    theta=trace['trace'][prefix-1]['candidate']
                    if theta is None:continue
                    vector=tuple(theta)
                    for f,frame in enumerate(source.original[:prefix]):
                        key=f,vector
                        if key not in cache:cache[key]=frame.loss(np.asarray(vector))
                    measures[prefix]=(vector,float(np.mean([cache[f,vector] for f in range(prefix)])))
                results[f'{method}/{alpha:g}']=ceiling_metrics(reference,measures,source.truth,immutable_input_id=source.input_id)
        return dict(scene=t.scene,camera=t.camera,curves=results,reference_version=reference['version'],
                    reference_accounting=reference['accounting'],additional_output_frame_evaluations=len(cache))
    row=job.execute(score)
    counts[str(i)]={k:row.get(k) for k in ('status','wall_seconds','cpu_seconds','error')}
    atomic_json(root/f'B2_TEST_ABCG_PROGRESS_{shard}.json',counts)
