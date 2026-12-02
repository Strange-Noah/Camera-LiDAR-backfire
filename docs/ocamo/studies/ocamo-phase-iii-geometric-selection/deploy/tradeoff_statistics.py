"""Join A-I Validation evidence on verified original checkpoint SHA and frame."""
from collections import Counter, defaultdict
import gzip,json,sys
from pathlib import Path
from statistics import mean, median
from random import Random

root=Path(sys.argv[1])
def rows(name):
    with gzip.open(root/(name+'.jsonl.gz'),'rt') as f:
        next(f)
        yield from (json.loads(s) for s in f)
def key(path):
    return tuple(map(int,path.split('/')[-3:-1]))
base={key(r['original_relative_path']):(r['original_sha256'],r['result']) for r in rows('validation')}
new={key(r['receipt']):r['data'] for r in rows('tradeoff-continuation')}
assert set(base)==set(new)=={(t,f) for t in range(24) for f in range(40)}
bank_ids={(t,f) for t in range(24) for f in (0,9,19,29,39)}
assert {k for k,r in new.items() if r['landscape']}==bank_ids
for k,r in new.items():
    original=base[k][1]['landscape']
    assert r['source_checkpoint_sha256']==base[k][0]
    if k in bank_ids: assert all(len(x)==len(original['candidates']) for x in r['landscape']['losses'].values())
def stats(v):
    x=sorted(map(float,v))
    return dict(mean=mean(x),median=median(x),p05=quantile(x,.05),maximum=x[-1])
def quantile(x,p):
    i=(len(x)-1)*p
    j=int(i)
    return x[j]+(i-j)*(x[min(j+1,len(x)-1)]-x[j])
rng=Random(20261202)
draw=[rng.choices(range(4),k=4) for _ in range(2000)]
def paired(a,b):
    d=defaultdict(list)
    for k,v in a.items():d[k[0]//6].append(float(v)-float(b[k]))
    z=[mean(d[i]) for i in range(4)]
    boot=sorted(mean(z[i] for i in a) for a in draw)
    return {'mean':mean(z),'ci95':[quantile(boot,p) for p in (.025,.975)],'scenes':4}
methods=['Oracle','Uniform','M','D4','Cplus','Wv-M','Wv-R']
series={}
for arm in methods:
    ext=arm in ('Cplus','Wv-M','Wv-R')
    probes={k:(new[k] if ext else base[k][1])['probes'][arm] for k in base}
    landscape={k:new[k]['landscape']['metrics'][arm] if ext else base[k][1]['landscape']['per_method'][arm] for k in bank_ids}
    series[arm]={'success':{k:v['success']['0.5'] for k,v in landscape.items()},
                 **{n:{k:v[n] for k,v in landscape.items()} for n in ('so3_deg','competitive_far','max_tie_error','far_minus_near')},
                 **{f'{s}_{n}':{k:v[s][n] for k,v in probes.items()}
                    for s in ('construction','held_out') for n in ('correct','hard_minimum','p05','unresolved')},
                 **{n:{k:v[n] for k,v in probes.items()} for n in ('mass','observable_mass','true_effective_mass')}}
summary={a:{n:stats(v.values()) for n,v in d.items()} for a,d in series.items()}
for a in methods:
    summary[a]['success_count']=sum(series[a]['success'].values())
    if a in new[(0,0)]['certificates']:
        c=[r['certificates'][a] for r in new.values()]
        summary[a]['certificate_status']=dict(Counter(r['status'] for r in c))
        summary[a]['certificate_gap']=stats(r['gap'] for r in c)
        summary[a]['max_domain_residual']=max(r['feasibility'][a] for r in new.values())
result={'frames':len(new),'banks':len(bank_ids),'scenes':4,'results':summary,
        'paired_vs_oracle':{a:{n:paired(v,series['Oracle'][n]) for n,v in d.items()} for a,d in series.items() if a!='Oracle'},
        'cplus_minimum_margin_slack':min(r['feasibility']['margin_slack'] for r in new.values())}
print(json.dumps(result,indent=2,allow_nan=False))
