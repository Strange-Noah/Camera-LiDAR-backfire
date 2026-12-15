from metrics import *
from pathlib import Path
import gzip,pandas as pd
base=Path('joint')
def derive():
 results=[];incidents=[];cases=[]
 for entry in base.glob('*/receipt'):
  folder=entry.parent;label=folder.name
  if label in ['frames','train','aux','inner']:continue
  for mark in sorted(folder.glob('*.verified')):
   f=mark.with_suffix('.gz');x=json.loads(gzip.decompress(f.read_bytes()))
   for c in x['cases']:
    a=c['a'];u=evaluate(x,c)
    u.update(queue=label,arch=hashid({k:v for k,v in a.items() if k not in ('repeat','clock','origin')}))
    tr=c['trace'];times=[z['returned']*1000 for z in tr];fr=[z['publication']*1000 for z in tr if z['fresh']]
    u.update(slots=len(tr),p99=np.percentile(times,99),query95=np.percentile([z.get('queries',0) for z in tr],95),pub95=np.percentile(fr,95) if fr else None,accept=sum(sum(t[-1] for t in z['trials']) for z in tr),hit=sum(z.get('cache',0) for z in tr),analytic_calls=sum(sum(t[0]=='trial' for t in z['trials']) for z in tr),accepted_trials=sum(sum(t[0]=='trial' and t[-1] for t in z['trials']) for z in tr))
    results.append(u)
    if x['i'] in (8,14,20) or not u['held']:
     truth=R.from_rotvec(np.deg2rad([[0,r['shift'],0] for r in tr]))*R.from_rotvec(x['truth'])
     err=np.rad2deg((truth.inv()*R.from_rotvec([r['theta'] for r in tr])).magnitude())
     cause='no current publication' if not fr else 'no confirmation' if not u['confirm'] else 'post-confirmation drift' if not u['held'] else 'sentinel'
     incidents.append(dict(i=x['i'],condition=u['condition'],cause=cause,best_frame=int(np.argmin(err)),best_deg=min(err),worst_frame=int(np.argmax(err)),worst_deg=max(err),last_deg=err[-1],no_output=sum(not z['fresh'] for z in tr),over=u['over']))
 df=pd.DataFrame(results);df.to_csv(base/'all_metrics.csv',index=False);write(base/'incidents.csv',incidents)
 if not any(df.queue.str.startswith('curve')):return
 q=df[df.queue.str.startswith('curve')].copy()
 curve=q.groupby(['arch','origin','clock','i'],as_index=False).agg(n=('i','size'),R=('confirm','mean'),H=('held','mean'),A=('mean','mean'),E=('final','mean'),ms=('ms95','mean'),violations=('over','sum'),late=('late','sum'))
 curve.to_csv(base/'curve_trajectories.csv',index=False)
 s=curve.groupby(['arch','origin','clock'],as_index=False).agg(trajectories=('i','size'),R=('R','sum'),H=('H','sum'),A=('A','mean'),E=('E','mean'),ms=('ms','mean'),violations=('violations','sum'),min_repeats=('n','min'))
 s['complete']=(s.trajectories==24)&(s.min_repeats==3)
 vals=s[['R','H','A','E','ms']].to_numpy()*[-1,-1,1,1,1]
 s['pareto']=[bool(s.complete.iloc[j] and not (np.all(vals<=x,axis=1)&np.any(vals<x,axis=1)&s.complete&(s.origin==s.origin.iloc[j])).any()) for j,x in enumerate(vals)]
 s.to_csv(base/'curve_front.csv',index=False)
if __name__=='__main__':
 derive()
 from development import review
 review(base)
