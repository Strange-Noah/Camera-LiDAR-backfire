from store15 import *
from review import save
import math
def audit(f):
 d=load(f);ref=d['ref'];doc=get(ref);i=doc['track_ordinal'];t=load('tracks.json')[i]
 assert d['rows'][0]['i']==i and doc['partition']=='validation' and not doc['historical_test_opened']
 template=load('template.json')
 for k in ['scale_sha256','f4_admission_sha256']:assert doc[k]==template[k]
 hashes=[];rows=[]
 for r in doc['frames']['cases']:
  p=r['ratio'];j=r['frame'];k=math.ceil(p*r['n']);arms=r['arms'];q=arms['T2_A0']
  assert q['size']==k and q['physical']==k
  for name,v in arms.items():
   assert math.isfinite(v['error']) and v['physical']<=v['size']
   if name.startswith('T2_'):
    assert v['identity']==q['identity'] and abs(v['mass']-k)<1e-3
   if v['status']!='EMPTY':assert 1<=v['calls']<=12 and math.isfinite(v['loss'])
  assert 'PF2C' in arms or p==.025 or r['visible']<k
  hashes.append(q['identity'])
  c=arms.get('PF2C',{}).get('extra',{})
  rows.append(dict(i=i,j=j,p=p,k=k,rho=r['correlation']['rho'],tau=r['correlation']['tau'],pf2_margin=c.get('margin'),pf2_initial=c.get('baseline'),PF2A=arms['PF2A']['size'],PF2B=arms['PF2B']['size'],PF3A=arms['PF3A']['size'],PF3B=arms['PF3B']['size'],PF2visible=arms['PF2A']['extra']['visible'],PF3visible=arms['PF3A']['extra']['visible'],PF2pool=arms['PF2A']['extra']['pool'],PF3pool=arms['PF3A']['extra']['pool'],build=q['build_s'],compact=q['compact_s'],solver=q['solver_s'],calls=q['calls'],physical_C=arms['T2_C0']['physical'],physical_B=arms['T2_B0']['physical']))
 assert len(hashes)==80
 return rows,dict(i=i,scene_group=i//6,binding=sha(json.dumps(t,sort_keys=True).encode()),support=sha(json.dumps(hashes).encode()),versions=sha(json.dumps(doc['versions'],sort_keys=True).encode()),output=ref['sha256'])
x=list(ThreadPoolExecutor(5).map(audit,sorted(Path('red').glob('u-*.json'))))
assert len(x)==24
save('pf',[v for r,b in x for v in r]);save('bindings',[b for r,b in x])
