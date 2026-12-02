import gzip, hashlib, json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

base=Path(sys.argv[1])
names={'core':480,'landscape':60,'validation':960,'effective':480}
rng=np.random.default_rng(20261130)
rows={}
for stage,n in names.items():
 p=base/(stage+'.jsonl.gz')
 with gzip.open(p,'rt') as f:
  head=json.loads(next(f)); data=[json.loads(x) for x in f]
 assert len(data)==head['coverage']==n and len({r['original_relative_path'] for r in data})==n
 assert all(r['original_sha256'] and r['output_sha256'] for r in data)
 rows[stage]=data
def stats(series):
 a=np.asarray(series,dtype=float);return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),p05=float(np.quantile(a,.05)))
def measure(data,bank=False):
 out={}
 for r in data:
  obj=r['result']; source=obj['landscape']['per_method'] if bank else obj['probes']
  for arm,x in source.items():
   a=out.setdefault(arm,defaultdict(list))
   if bank:
    for k in ('so3_deg','competitive_far','max_tie_error','far_minus_near'):a[k].append(x[k])
    for k,v in x['success'].items():a['success_'+k].append(v)
    for k,v in x['far_minus_gt'].items():
     if v is not None:a['far_gap_'+k].append(v)
   else:
    for form in ('construction','held_out'):
     for k in ('correct','wrong','unresolved','hard_minimum','p05','mean_abs_signed_loss'):
      a[form+'_'+k].append(x[form][k])
 return {arm:{k:stats(v) for k,v in keys.items()} for arm,keys in out.items()}
def pair(data,field,arm,control,bank):
 by=defaultdict(list)
 for r in data:
  w=r['result']['landscape']['per_method'] if bank else r['result']['probes']
  def value(a):
   return (w[a]['success']['0.5'] if field=='success' else w[a][field]) if bank else w[a]['held_out'][field]
  # The frozen manifest has six cameras per scene in Validation. Track IDs are scene-sorted.
  by[int(r['original_relative_path'].split('/')[-3])//6].append(float(value(arm))-float(value(control)))
 assert len(by)==4
 v=np.array([np.mean(x) for x in by.values()]); d=rng.integers(0,len(v),size=(2000,len(v)))
 return dict(mean=float(v.mean()),ci=np.quantile(v[d].mean(1),[.025,.975]).tolist(),scenes=len(v))
val=rows['validation']; banks=[r for r in val if r['result']['landscape']]
assert len(banks)==120
assert all({int(r['original_relative_path'].split('/')[-2]) for r in banks if int(r['original_relative_path'].split('/')[-3])==j}=={0,9,19,29,39} for j in range(24))
eff={}
for key in rows['effective'][0]['result']['constrained']:
 vals=[r['result']['constrained'][key] for r in rows['effective']]
 eff[key]={ 'lp_status':{s:sum(q['lp']['status']==s for q in vals) for s in set(q['lp']['status'] for q in vals)},
 'qp_status':{s:sum(q['qp']['status']==s for q in vals) for s in set(q['qp']['status'] for q in vals)},
 'qp_gap':stats([q['qp']['gap'] for q in vals]),'floor':stats([q['floor'] for q in vals]),
 **{obj+'_'+k:stats([q[obj][key] if isinstance(key,str) else q[obj][key[0]][key[1]] for q in vals])
 for obj in ('m_probes','r_probes') for k,key in [('observable_mass','observable_mass'),('true_mass','true_effective_mass'),('minimum',('construction','hard_minimum')),('held_correct',('held_out','correct'))]}}
result=dict(coverage=names,validation_bank_count=120, train_bank=measure(rows['landscape'],True),validation_bank=measure(banks,True),validation_probe=measure(val), effective=eff,
 validation_pairs={arm+'-'+ctrl:{k:pair(banks,k,arm,ctrl,True) for k in ('success','so3_deg','competitive_far','max_tie_error')}|{'held_correct':pair(val,'correct',arm,ctrl,False)} for arm,ctrl in [('D4','M'),('M','Oracle'),('D4','Oracle')]},
 validation_linf_pass=sum(r['result']['binary_delta']['D4']['strict_positive_certificate'] for r in val),
 validation_d4_direct_positive=sum(r['result']['probes']['D4']['construction']['hard_minimum']>0 for r in val))
from scipy.spatial.transform import Rotation
radial={}
train_features={r["original_relative_path"].split("/")[-3]+"/"+r["original_relative_path"].split("/")[-2]:r["result"]["features"] for r in rows["core"]}
for label,group in (("train",rows["landscape"]),("validation",banks)):
 values=defaultdict(lambda:defaultdict(list))
 for row in group:
  b=row["result"]["landscape"]; x=np.asarray(b["candidates"]); loss=np.asarray(b["losses"])
  i=next(i for i,t in enumerate(b["sources"]) if "ground_truth" in t)
  a=np.rad2deg((Rotation.from_rotvec(x[i]).inv()*Rotation.from_rotvec(x)).magnitude())
  chosen=np.array(["frozen probes" in label or "frozen-probes" in label for label in b["sources"]])
  if not chosen.any():
   chosen=np.array([any("probe" in name for name in tags) for tags in b["sources"]])
  n=row["result"].get("features") or train_features["/".join(row["original_relative_path"].split("/")[-3:-1])]
  for radius in (.005,.01,.05,.1,.25,.5,1.,2.,5.,10.):
   mask=chosen & np.isclose(a,radius,atol=1e-7,rtol=0)
   if mask.any():
    tol=1e-7*n+1e-8*abs(loss[i,b["methods"].index("Uniform")])
    for j,arm in enumerate(b["methods"]):
     gap=loss[mask,j]-loss[i,j]
     values[arm][str(radius)].append(float(np.mean(gap>tol)))
 radial[label]={k:{r:stats(x) for r,x in v.items()} for k,v in values.items()}
result["radial_fraction_above_tolerance"]=radial
# Train bank capsules omit N. Use N from the paired core checkpoint, not a default scale.
act=defaultdict(list)
for label,pop in (("train",rows["core"]),("validation",val)):
 for row in pop:
  z=row["result"]; indices=z["lp"]["active_rows"]; inside=z["interior"]["1e-06"]
  for field in ("interior_absolute","interior_signed","interior_share"):
   if indices:act[label+"_"+field].append(np.mean([inside[field][i] for i in indices]))
  act[label+"_dual"].append(inside["interior_dual"])
result["active_constraints"]={k:stats(v) for k,v in act.items()}
print(json.dumps(result,indent=2))
