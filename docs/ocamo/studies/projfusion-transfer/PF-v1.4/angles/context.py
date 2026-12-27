"""Descriptive checks only. Relate first sample disagreement to pre-existing error."""
import csv,json,math
from pathlib import Path
from statistics import median
from packctl import base,get,sha
from analysis import rounded
folder=Path(__file__).resolve().parent
root=base+'angles27a/'
done=json.loads(get(root+'done','4237d3d73a753793d443d8d3d39d438032ffbe1671270ae7c28ff00c0d303b45'))
records=json.loads(get(root+'angles.json',done['outputs']['angles.json']['sha256']))
tracks=list(csv.DictReader(open(folder/'tracks.csv')))
out={}
for m in ('24','96'):
    rows={(x['index'],x['frame']):x for x in records if x['mode']==m}
    assert len(rows)==1920
    ts=[t for t in tracks if t['mode']==m]
    first=[];other=[];positions={};example=[]
    for t in ts:
        i=int(t['index'])
        seq=[rows[i,j] for j in range(1,41)]
        assert all(math.isclose(float(t[k]),seq[-1][k],rel_tol=2e-9) for k in ('ref','batch','gap','delta'))
        assert int(t['forks'])==sum(x['fork'] for x in seq)
        for key in ('ref','batch'):
            assert (t['stable_'+key]=='True')==(max(x[key] for x in seq[-5:])<=1)
        if t['first']:
            j=int(t['first'])
            assert j>1 and rows[i,j]['fork'] and not any(x['fork'] for x in seq[:j-1])
            a,b=rows[i,j-1],rows[i,j]
            first.append(dict(index=i,frame=j,initial=a['initial'],prior_ref=a['ref'],prior_batch=a['batch'],
               prior_gap=a['gap'],gap=b['gap'],ref=b['ref'],batch=b['batch'],final_gap=seq[-1]['gap']))
        elif t['crop']=='current':other.append(t)
        positions.setdefault(t['view'],[]).append(seq)
        if i==37:
            example=[{k:x[k] for k in ('frame','fork','gap','ref','batch')} for x in seq]
    def detail(xs):
        return dict(n=len(xs),first_ref_median=median(s[0]['ref'] for s in xs),last_ref_median=median(s[-1]['ref'] for s in xs),
            last_ref_min=min(s[-1]['ref'] for s in xs),last_ref_max=max(s[-1]['ref'] for s in xs),
            ref_stable=sum(all(x['ref']<=1 for x in s[-5:]) for s in xs),
            batch_stable=sum(all(x['batch']<=1 for x in s[-5:]) for s in xs),
            diverged=sum(any(x['fork'] for x in s) for s in xs))
    out[m]=dict(first=first,prior_over_1=sum(x['prior_ref']>1 for x in first),
        prior_over_start=sum(x['prior_ref']>x['initial'] for x in first),
        prior_ref_median=median(x['prior_ref'] for x in first),
        current_never_n=len(other),current_never_peak=max(float(x['peak']) for x in other),
        views={c:detail(xs) for c,xs in positions.items()},example37=example)
    print(m,rounded({k:v for k,v in out[m].items() if k not in ('first','example37')}))
    for x in first:print(x['index'],x['frame'],*[round(x[k],5) for k in ('prior_ref','prior_batch','prior_gap','gap','final_gap')])
p=folder/'context.json'
txt=json.dumps(rounded(out),indent=2,sort_keys=True)+'\n'
if p.exists():assert p.read_text()==txt
else:p.write_text(txt)
