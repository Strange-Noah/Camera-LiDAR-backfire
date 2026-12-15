"""Validation-only paired reviews. Run after effects.py and finalstage.py against the same receipts."""
from pathlib import Path
import gzip,hashlib,json
import pandas as pd
import numpy as np
from spec import models,reps
def results(root,label,i):
 p=root/label/str(i)
 b=p.with_suffix('.gz').read_bytes()
 assert hashlib.sha256(b).hexdigest()==json.loads(p.with_suffix('.verified').read_text())['sha256']
 return json.loads(gzip.decompress(b))
def review(root):
 def save(x,n):x.to_csv(root/(n+'.csv'),index=False,float_format='%.10g')
 x=pd.read_csv(root/'all_metrics.csv',dtype={'clock':str,'weight':str})
 x=x[x.queue.isin(['repa','exta','repb','repc'])].copy()
 assert len(x)==1312 and x.slots.sum()==52480 and not x.duplicated(['condition','i']).any()
 x['scene']=x.i//6
 a=x[x.queue.isin(['repa','exta'])].copy()
 a['arm']=2*(a.pool=='visible').astype(int)+(a['sem']=='legacy').astype(int)
 assert len(a.query("model in @models and rule=='top' and queue=='repa' and clock=='calls'"))==288
 q=a.query("model=='F2MLP' and rule=='top'").copy()
 assert len(q)==576 and q.groupby(['arm','p','clock']).i.nunique().min()==24
 def group(df,cols):
  return df.groupby(cols,dropna=False).agg(n=('i','size'),R=('confirm','sum'),H=('held','sum'),follow=('after','sum'),rise=('rise_count','sum'),post_max=('max_post','max'),A=('mean','mean'),F=('over1','mean'),E=('final','mean'),median=('final','median'),p90=('final',lambda z:z.quantile(.9)),worst=('final','max'),gain=('best_gain','mean'),confirmation_RMST=('confirmation','mean'),first_change=('first_update','mean'),gain05=('improve05','mean'),t3=('t3','mean'),t2=('t2','mean'),fresh=('coverage','mean'),update_rate=('change','mean'),calls=('calls','mean'),query_points=('queries','mean'),CPU_ms=('cpu_ms','mean'),solver_ms=('solver_ms','mean'),traj_p50_ms=('ms50','mean'),traj_p95_ms=('ms95','mean'),traj_p99_ms=('ms99','mean'),max_ms=('ms100','max'),over=('over','sum'),late=('late','sum'),cross=('cross','sum')).reset_index()
 keys=['clock','p','arm']
 save(group(q,keys),'ABC_population');save(group(q,keys+['scope','scene']),'ABC_scenes')
 save(group(a.query("model in ['visible','random']"),['model','p','seed']),'ABC_anchors')
 save(q[q.confirm>0][['i','condition','p','arm','clock','confirmation','held','after','rise_time','rise_count','max_post','final','over']],'ABC_held')
 for b,z in q.groupby('clock'):
  save(z[['i','scene','p','arm','confirm','held','after','mean','over1','final','confirmation','best_gain','first_update','improve05','t3','t2','coverage','change','calls','queries','cpu_ms','ms50','ms95','ms99','ms100','over','late','cross']].sort_values(['i','p','arm']),'paired_'+b)
 op=x[(x.queue=='repc')|((x.queue=='repa')&(x.model=='F2MLP')&(x.pool=='all')&(x['sem']=='legacy')&(x.rule=='top'))|((x.queue=='repb')&(x.solver=='O4'))]
 assert len(op)==176 and not op.duplicated(['model','p','clock','solver','i']).any()
 save(group(op,['queue','model','p','clock','solver']),'ABC_operators')
 bank=pd.read_csv(root/'bank.csv')
 meta=a.drop_duplicates('condition')[['condition','model','sem','pool','p','rule','seed']]
 b=bank.merge(meta,left_on='id',right_on='condition',validate='many_to_one')
 assert len(b)==14720
 bm=b.groupby(['model','sem','pool','p','rule','seed']).agg(frames=('j','size'),K=('n','mean'),effective=('v','mean'),recall=('recall','mean'),cos=('cos','mean'),amplitude=('amp','mean'),pairs=('pairs','sum'),correct=('wins','sum'),ties=('ties','sum'),gain=('gain','mean'),regret=('regret','mean'),empty=('empty','sum'),zero=('zero','sum'),near_zero=('near_zero','sum')).reset_index()
 bm['ordering']=bm.correct/bm.pairs
 save(bm,'fixed_bank')
 par=[]
 for i in reps:
  original=results(root,'repa',i)['cases']+results(root,'repc',i)['cases']
  for c in results(root,'repb',i)['cases']:
   a=c['a']
   before=next(y for y in original if y['a']==(a|dict(engine=0,solver='O3' if a['solver']=='O4' else 'O0')))
   seq=list(zip(c['trace'],before['trace']))
   assert len(seq)==40 and all(m['identity']==n['identity'] for m,n in seq)
   delta=max(np.linalg.norm(np.array(m['theta'])-n['theta']) for m,n in seq)
   par.append(dict(i=i,engine=a['engine'],p=a['p'],max_rotvec=delta))
 save(pd.DataFrame(par),'parity')
 if all((root/'switch'/f'{i}.verified').exists() for i in reps):
  s=pd.DataFrame([dict(i=i,**v) for i in reps for v in results(root,'switch',i)['switch']])
  assert len(s)==640 and not s.duplicated(['i','p','model','j']).any()
  s['warm_gain']=s.before-s.switch;s['refine_gain']=s.switch-s.end
  s['net_ms']=(s.direct-s.cert-s.prep)*1000
  save(s,'switch_rows')
  u=s.groupby(['model','p']).agg(n=('j','size'),saved=('saved','sum'),queries=('queries','sum'),seq=('equal_seq','sum'),same_best=('winner_equal','sum'),max_rad=('delta','max'),max_loss=('lossmax','max'),warm_gain=('warm_gain','mean'),refine_gain=('refine_gain','mean'),mean_gain_ms=('net_ms','mean'),paired_median_ms=('net_ms','median'),setup_s=('prep','sum'),direct_s=('direct','sum'),cert_s=('cert','sum')).reset_index()
  u['fraction']=u.saved/u.queries
  save(u,'switch_summary')
if __name__=='__main__':review(Path('joint'))
