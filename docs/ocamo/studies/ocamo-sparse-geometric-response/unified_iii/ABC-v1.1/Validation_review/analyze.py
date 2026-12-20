"""Paired development estimates. Never pool controlled directions with the natural starts."""
from pathlib import Path
import numpy as np,pandas as pd
from statistics11 import contrasts
P=Path(__file__).resolve().parent
def save(name,q):q.to_csv(P/(name+'.csv'),index=False,float_format='%.10g')
def grp(x,k):return x.groupby(k,sort=True,dropna=False)
d=pd.read_csv(P/'event_metrics.csv',keep_default_na=True)
for f in ('stable','active','preserved'):d[f]=d[f].astype(float)
d.seed=d.seed.fillna(0).astype(int)
d['method']=d.arm+np.where(d.seed.eq(0),'','.'+d.seed.astype(str))
d['idle']=d.moves.eq(0).astype(float).where(d.arm.ne('Hold'))
d['active_static']=d.idle*d.active
d['keep_rate']=d.keep.div(40).where(d.arm.ne('Hold'))
d['missing_rate']=d.missing.div(40).where(d.arm.ne('Hold'))
metrics='stable cap active preserved confirm held A E fresh_rate move_rate keep_rate missing_rate risk risk_per_frame maximum good gain precision idle active_static'.split()
def reduce(x,k):return grp(x,k)[metrics].mean().reset_index()
def summarize(t,keys,prefix):
 keys=keys+['event']
 per=reduce(t,keys+['scene','track','seed'])
 pertrack=reduce(per,keys+['scene','track'])
 perseed=reduce(per,keys+['seed'])
 perscene=reduce(pertrack,keys+['scene'])
 for a,b in [('track',pertrack),('seed',perseed),('scene',perscene),('overall',reduce(pertrack,keys)),('scene_mean',reduce(perscene,keys))]:save(prefix+'_'+a,b)
 if prefix=='delta':
  rows=[]
  for key,g in grp(perseed,keys):
   sc=perscene
   for k,u in zip(keys,key):sc=sc[sc[k]==u]
   for f in metrics:
    a=g[f].dropna().round(12);b=sc[f].dropna().round(12)
    if a.empty:continue
    loo=[b.drop(i).mean() for i in b.index] if len(b)>1 else []
    rows.append(dict(zip(keys,key))|dict(metric=f,n=len(a),mean=a.mean(),sd=a.std(),low=a.min(),high=a.max(),negative=(a<0).sum(),zero=(a==0).sum(),positive=(a>0).sum(),mixed=a.min()<0<a.max(),scenes=len(b),scene_mixed=b.min()<0<b.max(),loso_min=min(loo,default=None),loso_max=max(loo,default=None)))
  save('sensitivity',pd.DataFrame(rows))
summarize(d,['arm'],'results')
pairs=[]
for task,g in grp(d,'task'):
 assert g.worker.nunique()==1 and g.cpu.nunique()==1 and g.initial.max()-g.initial.min()<1e-7
 u=g.set_index('method')
 for m in u.index:
  for ref in contrasts(m):
   q=u.loc[m];r=u.loc[ref]
   pairs.append({k:q[k] for k in ['task','scene','track','event','arm','seed','repeat','worker','cpu']}|dict(parent=r.arm)|{k:q[k]-r[k] for k in metrics})
pairs=pd.DataFrame(pairs);save('paired_deltas',pairs);summarize(pairs,['arm','parent'],'delta')
counts=grp(d,['event','arm','seed','repeat']).agg(tracks=('track','size'),far=('stable','count'),stable=('stable','sum'),near=('active','count'),active=('active','sum'),confirmed=('confirm','sum'),held=('held','sum'),moves=('moves','sum'),harm=('harm','sum'),exits=('exits','sum'),inside=('inside','sum'),keep=('keep','sum'),missing=('missing','sum'),over=('over','sum')).reset_index()
save('counts',counts)
m=d[(d.event==0)&(d.arm!='Hold')].copy()
m['endpoint']=m.stable.fillna(m.active)
fl=grp(m,['arm','seed','track','scene','eligible']).endpoint.agg(['count','sum','nunique']).reset_index()
assert (fl['count']==5).all()
fl['flip']=fl['nunique']>1
save('clock_variability',fl)
save('flips',grp(fl,['arm','eligible']).flip.agg(['sum','count','mean']).reset_index())
f=pd.read_csv(P/'frame_metrics.csv.gz')
f.seed=f.seed.fillna(0).astype(int);f['fresh']=f.kind!='NO_RESULT'
f['move']=f.kind=='MOVE';f['mapping']=f.map_s-f.built
f['past']=f.available>0.174775165
def timing(keys,fn):
 rows=[]
 for key,g in grp(f,keys):
  t=g.done*1000
  rows.append(dict(zip(keys,key))|dict(frames=len(t),p50=t.median(),p95=t.quantile(.95),maximum=t.max(),over=g.over.sum(),rate=g.over.mean(),fresh=g.fresh.mean(),moves=g.move.mean(),late_delivery=g.past.sum(),cross=g.cross.sum(),calls=g.calls.mean(),queries=g.queries.mean(),cpu_ms=g.cpu_s.mean()*1000,queue_ms=g.queue.mean()*1000,preparation_ms=g.built.mean()*1000,mapping_ms=g.mapping.mean()*1000,assessed=g.reliable.count(),few=(g.reliable<6).sum(),valid=g.valid.mean()))
 save(fn,pd.DataFrame(rows))
timing(['arm','event','seed','repeat','cpu'],'timing')
timing(['arm','event','cpu'],'timing_overall')
timing(['arm','event','worker','cpu'],'timing_worker')
save('reason_counts',grp(f,['arm','event','kind','reason']).size().reset_index(name='n'))
save('failures',grp(d,['arm','seed','event','repeat','reason']).size().reset_index(name='n'))
w=pd.read_csv(P/'batches.csv');w=w[w.stage.isin(['controlled','original'])].sort_values('start')
w['run_s']=w.end-w.start;w['gap_s']=w.start-w.end.shift();w['collect_s']=w.readback-w.end;w['cycle_s']=w.readback.diff()
w['same_stage']=w.stage.eq(w.stage.shift());save('throughput',w)
v=w[w.same_stage & w.stage.eq('controlled')];p=pd.read_csv(P/'verified_blocks.csv');p=p[p.task.str.startswith('controlled')]
print('controlled',p.elapsed.quantile([0.05,.5,.95]).tolist(),p.elapsed.mean(),'cycle',v.cycle_s.mean(),v.cycle_s.quantile([.05,.5,.95]).tolist(),'hours remaining',v.cycle_s.mean()*(936-len(p))/6/3600)
print(len(d),len(f),len(pairs))

for nm in ['sensitivity','results_track','delta_track','clock_variability']:
 q=pd.read_csv(P/(nm+'.csv'))
 save(nm+'_original',q[q.event==0]) if 'event' in q else None
natural=d[d.event==0]
save('recovery_and_preservation',grp(natural,['arm','eligible']).agg(n=('track','size'),confirm=('confirm','sum'),held=('held','sum'),moves=('moves','sum'),harm=('harm','sum'),fresh=('fresh','sum'),keep=('keep','sum'),initial_good_decisions=('inside','sum'),exits=('exits','sum'),active_static=('active_static','sum'),active=('active','sum'),stable=('stable','sum')).reset_index())
save('by_scene_stratum',reduce(reduce(reduce(natural,['arm','scene','track','eligible','seed']),['arm','scene','track','eligible']),['arm','scene','eligible']))
save('strata',reduce(reduce(reduce(natural,['arm','scene','track','eligible','seed']),['arm','scene','track','eligible']),['arm','eligible']))
v=grp(f[f.event==0],['arm','kind']).agg(n=('j','size'),late=('past','sum'),cross=('cross','sum'),over=('over','sum')).reset_index()
save('clock_outcomes',v)
assert not v.loc[v.arm.ne('O'),'late'].sum()
