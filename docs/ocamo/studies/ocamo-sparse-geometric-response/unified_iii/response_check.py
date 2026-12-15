"""Train holdout diagnostics using saved unweighted candidate matrices. No re-solving."""
from fit import decode
from learn import FixedMass,top,pairs
import torch,numpy as np,math,time,os,pickle
@torch.inference_mode()
def execute(job,paths):
 t=time.monotonic()
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 i=job['i'];assert 72<=i<84
 with open(paths['frames'],'rb') as fp:data=pickle.load(fp)
 assert len(data)==40
 out=[]
 for token,state in job['exports'].items():
  m,seed=token.split('_')
  assert m in ('F2','D1','D2','D3','D4')
  net=decode(m,state,int(seed))
  for j,(ids,X,_,_,v,rank,B,E,theta,_) in enumerate(data):
   scores=net.deploy(torch.tensor(X[:,:7],dtype=torch.float32))
   a,b=[p.numpy() for p in pairs(E)]
   ref=np.asarray(B,dtype=np.float64)
   for col,p in enumerate([.025,.05]):
    s=scores[:,col];k=math.ceil(len(ids)*p)
    ix=top(ids,s.numpy(),k,True)[0]
    h=np.zeros(len(v));h[ix]=1.
    soft=FixedMass.apply(s,k,1.).numpy()
    for form,w in [('soft',soft),('hard',h)]:
     y=(ref@w)/k;d=y[b]-y[a]
     ties=np.abs(d)<=1e-8
     out.append(dict(i=i,j=j,model=m,seed=int(seed),form=form,p=p,k=k,visible_mass=float(w[v].sum()/k),zero=int(not np.any(y)),span=float(np.ptp(y)),amplitude=float(np.linalg.norm(y-y[0])),flat=int(np.ptp(y)<=1e-8),count=len(a),ties=int(ties.sum()),correct=int((d>1e-8).sum()),regret=float(E[y.argmin()]-E.min()),saturated=float(np.mean(w*(1-w)<1e-7)),crowded=float(np.mean(np.abs(w-.5)<.05))))
 return dict(key=job['key'],stage=job['stage'],i=i,rows=out,cases=[],elapsed=time.monotonic()-t)
