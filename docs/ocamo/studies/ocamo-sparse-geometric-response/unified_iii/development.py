"""Analysis at the unit of a trajectory. No selection or policy uses these scores."""
from pathlib import Path
from itertools import product
import pandas as pd
import numpy as np
import json
from metrics import paired,hashid
def review(root):
 x=pd.read_csv(root/'all_metrics.csv',dtype={'weight':str,'clock':str})
 def table(rows,name):
  if len(rows):pd.DataFrame(rows).to_csv(root/(name+'.csv'),index=False,float_format='%.10g')
 cols=['confirm','final','held','mean','over1','coverage','over','calls','ms95','queries','change']
 if 'evald' in set(x.queue):
  q=x[x.queue=='evald'].copy()
  assert not q.duplicated(['i','model','p','pool','clock','fit_seed']).any()
  k=['model','p','pool','clock','i']
  z=q.groupby(k,as_index=False).agg(seeds=('fit_seed','nunique'),**{c:(c,'mean') for c in cols})
  table(z,'D_by_track')
  table(z.groupby(k[:-1],as_index=False).agg(n=('i','nunique'),min_seeds=('seeds','min'),**{c:(c,'mean') for c in cols}),'D_matched')
 pilot=x[x.queue=='pilot']
 if len(pilot):
  out=[]
  # Each interaction is computed within one trajectory and one clock first.
  for (i,b),g in pilot[pilot.pool=='visible'].groupby(['i','clock']):
   def row(p,w,s,m='geom'):
    f=g[(g.model==m)&(g.p==p)&(g.weight==w)&(g.solver==s)].sort_values('engine')
    if not len(f):return None
    return f.iloc[-1]
   def diff(name,keys,**v):
    if any(t is None for t in keys):return
    assert len({r.cpu for r in keys})==1
    delta=sum(a*r[cols].astype(float) for a,r in zip([1,-1,-1,1],keys))
    out.append(dict(i=i,clock=b,comparison=name,**v,**delta.to_dict()))
   for w,s in product(['.1','.5','positive'],['O0','O3']):
    diff('5%-2.5% x weight-uniform',[row(p,a,s) for p,a in product([.05,.025],[w,'uniform'])],weight=w,solver=s)
   for p in [.025,.05]:
    for w in ['uniform','.5']:
     diff('geometric-BCE x hybrid-exact',[row(p,w,s,m) for m,s in product(['geom','F2'],['O3','O0'])],p=p,weight=w)
    diff('topK-dense x hybrid-exact',[row(k,'positive',s,m) for (k,m),s in product([(p,'geom'),(1.,'dense')],['O3','O0'])],p=p,weight='positive')
    for w in ['.1','.5','positive']:
     diff('weight-uniform x hybrid-exact',[row(p,v,s) for v,s in product([w,'uniform'],['O3','O0'])],p=p,weight=w)
  table(out,'III_interactions')
  conds=x[x.queue.isin(['pilot','anchor','more','evald'])].copy()
  conds=conds[conds.condition.isin(conds[conds.queue=='more'].condition)]
  if len(conds):
   assert not conds.duplicated(['i','condition']).any()
   agg=dict(n=('i','nunique'),R=('confirm','sum'),H=('held','sum'),A=('mean','mean'),E=('final','mean'),over=('over','sum'),late=('late','sum'),fresh=('coverage','mean'),max_ms=('ms100','max'))
   table(pd.concat([conds.groupby(['condition','scope'],as_index=False).agg(**agg),conds.groupby('condition',as_index=False).agg(**agg).assign(scope='pooled')]),'III_expansion')
 if 'events' in set(x.queue):
  g=x[x.queue.eq('events')].copy()
  rows=[]
  for (p,policy,event),t in g.groupby(['p','state','stress']):
   for j in {'repeat':[14,28],'jump':[20],'weak':[20],'drift':[None]}[event]:
    key='recovery'+str(j)
    rows.append(dict(p=p,policy=policy,test=event,event_frame=j,n=t.i.nunique(),reconfirmed=int(t[key].notna().sum()) if j and key in t else None,conditional_seconds=t[key].mean() if j and key in t else None,A=t['mean'].mean(),final=t.final.mean(),observed=t.coverage.mean(),over=t.over.sum(),cross=t.cross.sum()))
  table(rows,'III_events')
 q=x[x.queue.str.startswith('curve')].copy()
 if not len(q):return
 assert not q.duplicated(['arch','origin','clock','i','repeat']).any()
 stats=q.groupby(['arch','origin','clock','i'],as_index=False).agg(n=('repeat','nunique'),worker=('queue','first'),cpus=('cpu','nunique'),model=('model','first'),**{k:(k,'mean') for k in cols},exceeded=('over','sum'),late=('late','sum'),cross=('cross','sum'))
 assert (stats.cpus==1).all()
 stats=stats[stats.n.eq(3)].sort_values('i')
 rows=[]
 config=root/'reference_config.json'
 locked=None
 if config.exists():
  z=json.loads(config.read_text());locked=hashid({k:v for k,v in z.items() if k not in ('origin','clock','repeat')})
 for (key,origin,clock),cand in stats.groupby(['arch','origin','clock']):
  if len(cand)!=24:continue
  for name in ['full','original','train_reference']:
   ref=stats[(stats.origin==origin)&((stats.clock=='50')&(stats.arch==locked) if name=='train_reference' else (stats.clock==clock)&(stats.model==name))]
   # Multiple full implementations can be present. Each is a separate reference.
   for id0,r in ref.groupby('arch'):
    if len(r)!=24:continue
    r=r.sort_values('i')
    assert np.array_equal(r.i,cand.i) and np.array_equal(r.worker,cand.worker)
    t=paired(cand[cols[:3]].to_numpy(),r[cols[:3]].to_numpy())
    num=cand.confirm.sum();held=cand.held.sum()
    absolute=bool(num>=23 and held>=22)
    rows.append(dict(candidate=key,origin=origin,clock=clock,reference=name,reference_id=id0,confirm_count=num,hold_count=held,violations=cand.exceeded.sum(),late=cand.late.sum(),cross=cand.cross.sum(),A_delta=(cand['mean'].to_numpy()-r['mean'].to_numpy()).mean(),research_floor=absolute,development_quality=bool(absolute and t['NI'] and t['H']<=1/24+1e-12) if name=='train_reference' else None,strict_measured_clock=bool(cand.exceeded.sum()+cand.late.sum()==0),sensor_certified=False,**t))
 table(rows,'III_paired')
if __name__=='__main__':review(Path('joint'))
