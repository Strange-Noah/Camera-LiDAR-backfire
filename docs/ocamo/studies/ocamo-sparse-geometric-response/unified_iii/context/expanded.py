from metrics import *
from store15 import load,sha
import pandas as pd
root=Path('joint');out=Path('ctx')
# Only conditions shared by the representative, anchor and extension workers.
s=pd.read_csv(root/'III_expansion.csv');d=pd.read_csv(root/'all_metrics.csv',low_memory=False)
t=d[d.condition.isin(s.condition)&d.queue.isin(['pilot','anchor','more'])].copy()
assert len(t)==624 and all(set(u.i)==set(range(24)) and len(u)==24 for _,u in t.groupby('condition'))
for q,g in t.groupby('queue'):
 rec=load(root/q/'receipt');assert (root/q/'released').exists()
 for i,h in g.groupby('i'):
  ref=load(root/q/(str(i)+'.verified'));b=(root/q/(str(i)+'.gz')).read_bytes()
  assert sha(b)==ref['sha256']
  x=json.loads(gzip.decompress(b));assert x['code']==rec['code'] and x['key']==rec['keymap'][str(i)]
  checks={hashid(c['a']):c for c in x['cases']}
  for row in h.itertuples():
   v=checks[row.condition];u=evaluate(x,v)
   assert all(np.isclose(u[k],getattr(row,k)) for k in ('confirm','held','mean','final','over'))
   assert len(v['trace'])==40
key=['condition','clock','model','solver','weight','p','engine']
t.sort_values(key+['i']).to_csv(out/'uiii_tracks.csv',columns=key+['i','queue','cpu','confirm','held','confirmation','after','rise_count','max_post','final','mean','over1','coverage','over','late','change','ms95'],index=False,float_format='%.9g')
rows=[];dif=[]
for identity,g in t.groupby(key):
 z=dict(zip(key,identity))
 for sub,a in [('all',g),('four',g[g.i.isin(reps)]),('twenty',g[~g.i.isin(reps)])]:
  rows.append(z|dict(group=sub,n=len(a),R=a.confirm.sum(),H=a.held.sum(),A=a['mean'].mean(),E=a.final.mean(),fresh=a.coverage.mean(),over=a.over.sum(),late=a.late.sum(),cpu=a.cpu.iloc[0] if a.cpu.nunique()==1 else 'stratify times'))
 for model in ['original','full']:
  v=t[(t.clock==z['clock'])&(t.model==model)].sort_values('i')
  assert (v.cpu.values==g.sort_values('i').cpu.values).all()
  cols=['confirm','final','held'];dif.append(z|dict(reference=model,**paired(g.sort_values('i')[cols].values,v[cols].values)))
pd.DataFrame(rows).to_csv(out/'uiii_summary.csv',index=False,float_format='%.9g')
pd.DataFrame(dif).to_csv(out/'uiii_paired.csv',index=False,float_format='%.9g')
print(pd.DataFrame(rows).query("group=='all'").groupby('clock')[['R','H','over','late']].agg(['min','max']))
