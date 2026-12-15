"""Derived checks for the four representative Validation tracks. No policy fitting."""
from pathlib import Path
import pandas as pd
import numpy as np
import json,hashlib,gzip
from architecture import suite,reps,hashid
def review(d):
 t=pd.read_csv(d/'all_metrics.csv',dtype={'weight':str,'clock':str})
 x=t[t.queue=='pilot'].copy()
 assert set(x.i)==set(reps) and len(x)==540
 assert t[t.queue=='evald'].shape[0]==336 and t[t.queue=='anchor'].shape[0]==8
 def name(a):
  return hashid({k:v for k,v in a.items() if k not in ['clock','guard','reserve_select']})
 rows=[];l5=[]
 configs={}
 for i in reps:
  raw=(d/f'pilot/{i}.gz').read_bytes()
  assert hashlib.sha256(raw).hexdigest()==json.loads((d/f'pilot/{i}.verified').read_text())['sha256']
  batch=json.loads(gzip.decompress(raw))
  cases=batch['cases']
  margin=next(c['a']['margin'] for c in cases if 'margin' in c['a'])
  ids={name(v):n for n,v in enumerate(suite('D4',margin,3))}
  assert len(ids)==45
  assert len({(name(c['a']),c['a']['clock']) for c in cases})==135
  for c in cases:
   a=c['a'];idx=ids[name(a)];key=hashid(a);tr=c['trace']
   configs[key]=a
   if a['model']=='head':
    other=next(e for e in cases if e['a']['model']=='geom' and e['a']['pool']=='visible' and e['a']['engine']==3 and e['a']['weight']=='.5' and e['a']['p']==a['p'] and e['a']['clock']==a['clock'])
    same=[(z,w) for z,w in zip(tr,other['trace']) if z['before']==w['before'] and z.get('identity') and w.get('identity')]
    assert all(z['identity']==w['identity'] for z,w in same)
    l5.append(dict(i=i,clock=a['clock'],p=a['p'],shared_start_scored=len(same),ids_equal=len(same),diverged_start=sum(z['before']!=w['before'] for z,w in zip(tr,other['trace']))))
   rows.append(dict(i=i,condition=key,config=idx+1,base25=int(idx<25),no_query=sum(z['calls']>0 and z.get('queries',0)==0 for z in tr),no_eval=sum(z['calls']==0 for z in tr),issued=sum(z['fresh'] for z in tr),valid_updates=sum(z['motion']>0 for z in tr),tree_p50=np.median([z['tree'] for z in tr])*1000))
 x=x.merge(pd.DataFrame(rows),on=['i','condition'],validate='one_to_one')
 assert len(x)==540 and x.base25.sum()==300
 keys=['config','base25','model','p','weight','solver','pool','engine','clock','condition']
 agg=dict(n=('i','size'),R=('confirm','sum'),H=('held','sum'),A=('mean','mean'),F=('over1','mean'),E=('final','mean'),fresh=('issued','sum'),moves=('valid_updates','sum'),no_eval=('no_eval','sum'),no_query=('no_query','sum'),queries=('queries','mean'),calls=('calls','mean'),over=('over','sum'),late=('late','sum'),cross=('cross','sum'),mean_cpu_ms=('cpu_ms','mean'),mean_solver_ms=('solver_ms','mean'),mean_track_p95_ms=('ms95','mean'),max_ms=('ms100','max'),after=('after','sum'))
 summary=x.groupby(keys,as_index=False).agg(**agg)
 assert len(summary)==135 and summary.n.eq(4).all()
 def save(data,p):data.to_csv(d/(p+'.csv'),index=False,float_format='%.8g')
 save(summary,'rep_matrix')
 save(pd.DataFrame(l5),'rep_head_identity')
 (d/'rep_configs.json').write_text(json.dumps(configs,sort_keys=True,indent=2)+'\n')
 for i in reps:
  u=x[x.i==i].sort_values(['clock','config'])
  save(u[['config','clock','condition','i','confirm','held','after','rise_count','rise_time','max_post','confirmation','mean','final','over1','ms50','ms95','ms99','ms100','cpu_ms','tree_p50','solver_ms','queries','calls','issued','valid_updates','no_query','no_eval','over','late','cross']],f'rep_{i:03}')
 print(summary.groupby('clock')[['R','H','fresh','moves','over','late','cross']].sum())
 print(summary[(summary.config.isin([1,2,7,8,9,10,15,16,17,18,19,24,25,26]))&(summary.clock=='50')][['config','model','weight','p','solver','A','E','R','H','calls','queries','over','mean_cpu_ms','mean_solver_ms']].round(3).to_string(index=False))
 print(pd.DataFrame(l5).sum(numeric_only=True))
if __name__=='__main__':review(Path('joint'))
