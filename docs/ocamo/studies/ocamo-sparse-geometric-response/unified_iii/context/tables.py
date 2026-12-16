"""Scoring happens after the worker has closed. Keep duplicate timings within track."""
from matrix import *
from store15 import r as storage
from metrics import evaluate,paired
import pandas as pd,numpy as np
def score():
 records=[];frames=[];o=[];sources={}
 for label in ('natural','fixed','short'):
  for p in sorted((base/label).glob('*.verified')):
   x=value(label,p.stem);i=x['i'];z=Path('joint')/('pilot' if i in reps else 'more')/str(i)
   meta=load(z.with_suffix('.verified'));b=z.with_suffix('.gz').read_bytes();assert sha(b)==meta['sha256']
   x['truth']=json.loads(gzip.decompress(b))['truth'];sources[str(i)]=meta
   assert x['input']==T[i]['tokens']
   for c in x['cases']:
    a=c['a'];tr=c['trace'];u=evaluate(x,c)
    u.update(worker=x['batch'],clock=str(a['clock']),scene=i//6,first_done=tr[0]['returned'],mean_kept=np.mean([z.get('kept',0) for z in tr]),empty=sum(z.get('V',-1)==0 for z in tr),zero=sum(z.get('zero_loss',False) for z in tr),flat=sum(z.get('flat',False) for z in tr),miss=sum(not z['fresh'] for z in tr))
    records.append(u)
    if a['model']=='O':
     for row in tr:
      frames.append(dict(i=i,scene=i//6,rep=a['repeat'],cpu=x['cpu'],frame=row['j'],work_ms=row['returned']*1000,cpu_ms=row['cpu_total']*1000,calls=row['calls'],status=row['status'],motion=row['motion'],fresh=row['fresh'],arrival=row['arrival'],publication=row['publication'],from_ready=row['from_features'],from_tree=row['tree_ready'],t0=row['t0'],done=row['t_done'],features=row['features'],tree=row['built']))
 assert len(frames)==2880
 raw=pd.DataFrame(frames);raw.to_csv(base/'native_frames.csv',index=False)
 for (rep,cpu),g in raw.groupby(['rep','cpu']):
  for sc,h in [('pooled',g),*list(g.groupby('scene'))]:
   for tag,sub in [('all',h),('seven',h[h.calls==7]),('updates',h[h.status=='UPDATED']),('burn',h[h.status=='BURN_IN']),('reject',h[h.status=='REJECTED']),('failed',h[~h.status.isin(['REJECTED','BURN_IN','UPDATED'])])]:
    r=dict(repeat=rep,cpu=cpu,scene=sc,stratum=tag,n=len(sub))
    for col in ('work_ms','cpu_ms'):
     for q in [.5,.95,.99,1.]:r[col+'_'+str(q)]=sub[col].quantile(q)
    o.append(r)
 tab=pd.DataFrame(o);tab.to_csv(base/'native_time.csv',index=False)
 num=tab[(tab.scene=='pooled')&(tab.stratum=='seven')];assert len(num)==3 and num.n.min()>0
 native=float(num['work_ms_0.95'].median())
 data=pd.DataFrame(records);data.to_csv(base/'individual.csv',index=False)
 for p in (base/'natural').glob('*matched.verified'):
  x=value('natural',p.stem);assert np.isclose(native,np.median(x['native_p95'])*1000,rtol=1e-12)
 keys=['worker','cpu','clock','p','model','lag']
 cols=['held','confirm','mean','over1','final','confirmation','after','rise_count','first_update','first_done','change','coverage','ms50','ms95','ms99','ms100','cpu_ms','mean_kept','zero','flat','empty']
 g=data.groupby(keys+['i'],as_index=False)
 df=g[cols].mean();df[['over','late','cross']]=g[['over','late','cross']].sum()[['over','late','cross']]
 df.to_csv(base/'tracks.csv',index=False);paired_rows=[];summ=[]
 for key,h in df.groupby(keys):
  h=h.sort_values('i');assert list(h.i)==list(range(24))
  a=dict(zip(keys,key))
  for subname,part in [('all',h),('rep',h[h.i.isin(reps)]),('extension',h[~h.i.isin(reps)]),*list(h.groupby(h.i//6))]:
   summ.append(a|dict(scope=subname,n=len(part))|part[cols].mean().to_dict()|part[['over','late','cross']].sum().to_dict())
  ref=df[(df.worker==a['worker'])&(df.clock==a['clock'])&(df.p==a['p'])&(df.model=='C0')&(~df.lag)].sort_values('i')
  if len(ref)!=24:continue
  vs=['confirm','final','held']
  paired_rows.append(a|paired(h[vs].to_numpy(),ref[vs].to_numpy())|{col+'_difference':(h[col].to_numpy()-ref[col].to_numpy()).mean() for col in cols})
 pd.DataFrame(paired_rows).to_csv(base/'contrasts.csv',index=False)
 pd.DataFrame(summ).to_csv(base/'population.csv',index=False)
 assets={}
 for f in sorted(base.glob('*.csv')):
  b=gzip.compress(f.read_bytes(),mtime=0);v=dict(key=root+'context/tables/'+sha(b)+'-'+f.name+'.gz',bytes=len(b),sha256=sha(b))
  try:storage.put_object(Bucket=bucket,Key=v['key'],Body=b,IfNoneMatch='*')
  except storage.exceptions.ClientError as e:
   if e.response['ResponseMetadata']['HTTPStatusCode']!=412:raise
  assert read(v)==b;assets[f.name]=v
 dump(base/'tables.ref',persist('SGR_CONTEXT_TABLES',dict(inputs=sources,B_O_ms=native,worker_only=True,assets=assets)))
if __name__=='__main__':score()
