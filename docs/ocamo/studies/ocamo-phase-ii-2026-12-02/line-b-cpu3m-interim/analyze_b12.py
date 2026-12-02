"""Paired scene bootstrap on the accepted 50%-share CPU3M replay archive."""
import gzip,json,sys
from collections import defaultdict
from random import Random
from statistics import mean,median
from pathlib import Path
root=Path(sys.argv[1])
config=json.loads((root/'B12_SCOPE_FREEZE.json').read_bytes())['labels']
with gzip.open(root/'b12-by-track.jsonl.gz','rt') as f:
    next(f)
    all_records=[json.loads(row) for row in f]
assert len(all_records)==1512 and sum(r['reused'] for r in all_records)==540
test={(r['track'],r['arm']):r for r in all_records if r['split']=='test'}
def quantify(row):
    m=row['metrics']; t=row['trace']
    event=m['stable_calibration']['0.5']
    h=t[-1]['available_time']+t[-1]['slot_allowance']
    return [float(event is not None),min(event['output_time'],h) if event else h,
            m['final_so3_error'],sum(o['worker_cpu_seconds'] for o in t)]
rng=Random(20261202)
def boot(diff):
    scenes=list(diff)
    samples=[mean(diff[s] for s in rng.choices(scenes,k=len(scenes))) for _ in range(2000)]
    return {'mean':mean(diff.values()),'ci95':[sorted(samples)[49],sorted(samples)[1949]]}
out={}
for a,b in [('b1_only','baseline'),('b1_plus_b2','b2_only'),('b12_integrated','bound_control'),('b12_integrated','b2_only')]:
    scores=defaultdict(list)
    for i in sorted({t for t,_ in test}):
        x,y=test[i,config[a]],test[i,config[b]]
        assert x['scene']==y['scene']
        scores[x['scene']].append([u-v for u,v in zip(quantify(x),quantify(y),strict=True)])
    assert len(scores)==18
    out[f'{a} vs {b}']={m:boot({k:mean(x[j] for x in v) for k,v in scores.items()})
                       for j,m in enumerate(('recovery_fraction','restricted_recovery_s','mean_final_error_deg','worker_cpu_s'))}
print(json.dumps(out,indent=2,allow_nan=False))
