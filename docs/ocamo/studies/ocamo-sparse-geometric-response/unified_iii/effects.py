"""Produce per-trajectory contrasts; no exposure to held-out Test."""
import pandas as pd,numpy as np
from pathlib import Path
from metrics import *
def tables(base):
 x=pd.read_csv(base/'results.csv',dtype={'clock':str,'weight':str})
 x=x[x.i<24]
 a=x[(x.engine==0)&(x.rule=='top')&(x.solver=='O0')&x.model.isin(models)]
 out=[];nl=[]
 for (model,p,clock),g in a.groupby(['model','p','clock']):
  q=g.copy();q['arm']=(q.pool=='visible')*2+(q['sem']=='legacy').astype(int)
  z=q.pivot(index='i',columns='arm',values=['mean','final','confirm','held','coverage','best_gain','over','over1'])
  if set(q.arm)!={0,1,2,3}:continue
  for v in z.columns.levels[0]:
   d=z[v];diff=d[1]-d[0];dv=d[3]-d[2]
   out.extend(dict(i=i,model=model,p=p,clock=clock,metric=v,input_all=diff[i],input_visible=dv[i],pool_old=d[2][i]-d[0][i],pool_aligned=d[3][i]-d[1][i],interaction=dv[i]-diff[i]) for i in d.index)
  if len(z)==24:
   for u,v in [(0,1),(2,3),(0,2),(1,3)]:
    arr=lambda k:q[q.arm==k].sort_values('i')[['confirm','final','held']].to_numpy()
    nl.append(dict(model=model,p=p,clock=clock,ref=u,cand=v,**paired(arr(v),arr(u))))
 write(base/'contrasts.csv',out);write(base/'NI.csv',nl)
 group=['condition','model','clock','weight','solver','p','pool','sem','engine','rule']
 by=x.groupby(group,dropna=False).agg(n=('i','size'),R=('confirm','sum'),H=('held','sum'),post=('after','mean'),A=('mean','mean'),F=('over1','mean'),final=('final','mean'),median=('final','median'),p90=('final',lambda y:y.quantile(.9)),worst=('final','max'),time=('confirmation','mean'),coverage=('coverage','mean'),over=('over','sum'),late=('late','sum'),cross=('cross','sum'),calls=('calls','mean'),ms=('ms50','mean')).reset_index()
 by.to_csv(base/'summary.csv',index=False)
 x[(x.held<1)|(x.over>0)].to_csv(base/'failures.csv',index=False)
 if (base/'benchmark.csv').exists():
  t=pd.read_csv(base/'benchmark.csv')
  t.groupby(['i','live','e','p']).agg(n=('j','size'),tree=('tree','median'),selection=('select','median'),pre=('pre','median'),compact=('compact','median'),initial=('initial','median'),analytic=('analytic','median'),total=('total','median'),hashes=('hashes','mean'),loss=('loss_max','max'),step=('step','max'),rank=('rank','min'),identical=('same_ids','min')).to_csv(base/'micro.csv')
if __name__=='__main__':
 base=Path(sys.argv[1]);main(base);tables(base)
