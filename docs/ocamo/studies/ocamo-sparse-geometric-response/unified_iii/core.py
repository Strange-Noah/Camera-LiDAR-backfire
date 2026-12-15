import os,math,json,hashlib,time,copy
from time import perf_counter as now
import numpy as np,torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from scipy.special import expit
import pybobyqa
from original import PaperTracker,project
from sgr_pilot import order
from truncation import variants
from spec import *
LIMIT=np.deg2rad(18)
torch.set_num_threads(1)
class End(Exception):pass
def idskey(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def visible(f,th,ix=None):
 x=R.from_rotvec(th).inv().apply(f.x if ix is None else f.x[ix])
 u,v=project(x,f.K,*f.size)
 return x,u,v
def jac(x,u,K):
 return np.cross((K[:2]-u[:,:,None]*K[2])/(x@K[2])[:,None,None],x[:,None,:])
def descr(f,t,norm):
 x,u,v=visible(f,t);K=f.K
 d,j=f.tree.query(u[v],k=11)
 r=u[v,None]-f.tree.data[j[:,:10]]
 h=np.exp(-d[:,:10]**2/162)
 gu=np.einsum('nm,nmi->ni',h,r)/81
 J=jac(x[v],u[v],K)
 g=np.einsum('nij,ni->nj',J,gu)
 a=np.zeros((len(x),10))
 def z(a,b,k):return np.where(np.isfinite(a),(a-norm[b][0,k])/norm[b][1,k],0)
 a[v,:2]=z(r[:,0],'XS',slice(2));a[:,2]=z(x[:,2],'XV',0);a[v,3]=z(d[:,10]-d[:,9],'XV',5)
 a[:,4]=z((~v).astype(float),'XV',8);a[v,5:7]=z(gu,'XS',slice(7,9));a[v,7:]=z(g,'XJ',slice(6,9))
 b=a.copy();b[:,2]=~v;b[:,3]=z(f.size[0]-u[:,0],'XV',3)
 b[:,4]=0;b[v,4]=z(np.linalg.norm(J,ord=2,axis=(1,2)),'XV',6)
 b[v,7:]=z(np.column_stack([J[:,1,1:],g[:,0]]),'XJ',slice(4,7))
 return dict(designed=a.astype('f'),legacy=b.astype('f'),v=v,x=x,u=u,J=J,h=h,r=r,j=j,d=d,gu=gu,g=g)
def cols(m):
 return list(range(5))+({'F1':[],'F2':[5,6],'F3':[7,8,9],'F4':[5,6,7,8,9]}.get(m[:2],[5,6]))
def infer(net,X,p):
 with torch.inference_mode():
  x=torch.from_numpy(np.ascontiguousarray(X))
  y=net.deploy(x) if hasattr(net,'deploy') else net(x)
  return y[:,int(p==.05)].numpy().astype(float)
def top(ids,s,k,fast,seed=0):
 if not fast:return order(ids,s,seed)[:k],len(ids)
 if ids.dtype.kind not in 'iu' or len(np.unique(ids))!=len(ids) or not np.isfinite(s).all():raise ValueError('invalid numeric identities or scores')
 if not k:return np.empty(0,int),0
 t=s[np.argpartition(-s,k-1)[k-1]];a=np.flatnonzero(s>t);b=np.flatnonzero(s==t)
 n=k-len(a);count=0
 if n<len(b):count=len(b);b=b[order(ids[b],s[b],seed)[:n]]
 return np.r_[a,b],count
def balanced(ix,b,k):
 _,j=np.unique(b[ix],return_index=True);mask=np.ones(len(ix));mask[j]=0
 return ix[np.argsort(mask,kind='stable')[:k]]
def group(ix,s,c,k,rule):
 a=ix[:3*k];v=c['v'];u=c['u']
 g=np.zeros((len(v),3));g[v]=c['g'];g/=np.maximum(1e-10,np.linalg.norm(g,axis=1,keepdims=True))
 dirs=np.round(g*3).astype(int)@np.array([100,10,1])
 bins=np.full(len(v),-1);bins[v]=(u[v,0]//64+100*(u[v,1]//64)).astype(int)
 if rule in ('space','dir','region'):return balanced(a,dict(space=bins,dir=dirs,region=bins*1000+dirs)[rule],k)
 n=int(.9*k);keep=a[:n];rest=a[n:]
 if rule=='fill':return np.r_[keep,balanced(rest,dirs,k-n)]
 H=np.eye(3)*1e-4+g[keep].T@g[keep];z=(s[rest]-s[rest].mean())/max(1e-8,s[rest].std());add=[]
 for _ in range(k-n):
  j=(z+np.log1p(np.maximum(0,np.sum((g[rest]@np.linalg.inv(H))*g[rest],axis=1)))).argmax()
  add.append(rest[j]);z[j]=-np.inf;H+=np.outer(g[rest[j]],g[rest[j]])
 return np.r_[keep,add].astype(int)
def weight(s,w):
 if w=='uniform' or len(s)<2 or np.ptp(s)<1e-12:return np.ones(len(s))
 if w=='positive':
  a=expit(s);return a/max(a.mean(),1e-300)
 b=np.tanh((s-s.mean())/max(1e-8,s.std()));b-=b.mean()
 if w=='permuted':b=np.random.default_rng(1213).permutation(b)
 return 1+({'reverse':-.5,'permuted':.5}[w] if w in ('reverse','permuted') else float(w))*b/max(1.,abs(b).max())
def select(f,t,a,models,norm,priv=None,frozen=None):
 N=len(f.ids);k=math.ceil(N*a['p']);start=now();m=a['model'];engine=a['engine']
 c=None;hashed=0;s=np.ones(N);allid=np.arange(N);infer_s=0
 if m=='T2':
  assert priv is not None
  ix=priv[:k];v=visible(f,t)[2]
  if engine==4:c=descr(f,t,norm)
 elif m=='full' or m=='original':ix=allid;v=visible(f,t)[2]
 elif m in ('random','visible'):
  v=visible(f,t)[2];pool=allid[v]
  if m=='visible':ix=pool
  else:ix=pool[order(f.ids[pool],s[pool],a['seed'])[:k]];hashed=len(pool)
 else:
  c=descr(f,t,norm);v=c['v'];pool=allid
  if a['pool']=='visible':pool=pool[v]
  if a['pool']=='margin':
   u=c['u'];b=a['margin'];pool=allid[(c['x'][:,2]>0)&np.all((u>=-b)&(u<np.array(f.size)+b),axis=1)]
  if m=='gradient':s[v]=np.linalg.norm(c['gu'],axis=1)
  elif frozen is not None:s=frozen
  else:
   tick=now();net=models.get((m,a.get('fit_seed')),models.get(m));X=c[a['sem']][:,cols(net.name if hasattr(net,'name') else m)]
   s=np.zeros(N);s[pool]=infer(net,X[pool],a['p']);infer_s=now()-tick
  if m=='dense':ix=pool
  elif a['rule']!='top':ix=group(pool[order(f.ids[pool],s[pool])],s,c,k,a['rule']);hashed=len(pool)
  else:
   sel,hashed=top(f.ids[pool],s[pool],min(k,len(pool)),engine>0);ix=pool[sel]
 ix=np.sort(ix);tick=now()
 if m=='head':
  with torch.inference_mode():s[ix]=models['aux'](net.mid(torch.tensor(X[ix]))).flatten().numpy()
 w=weight(s[ix],a['weight'])
 if m=='T2' and a.get('privWeight'):w=a['privWeight'][ix]
 if engine<2 and len(w):w=dict(variants(w,N))['raw']
 points=f.x[ix];ids=f.ids[ix]
 return ix,w,c,points,dict(K=k,n=N,V=int(v.sum()),kept=len(ix),visible=int(v[ix].sum()),hashes=hashed,identity=idskey(ids),mass=float(w.sum()),neff=float(w.sum()**2/max(1e-30,w@w)),uniform=bool(len(w) and np.ptp(w)==0),copied=points.nbytes+w.nbytes+ids.nbytes,infer=infer_s,pre=tick-start,compact=now()-tick)
def kernel(f,pts,w,t,analytic=False):
 x=R.from_rotvec(t).inv().apply(pts);u,v=project(x,f.K,*f.size)
 d,j=f.tree.query(u[v],k=10);h=np.exp(-d*d/162)
 loss=-float(w[v]@h.sum(1))
 if not analytic:return loss,int(v.sum()),None
 return loss,int(v.sum()),(jac(x[v],u[v],f.K),u[v,None]-f.tree.data[j],w[v,None]*h)
def reuse(c,ix,w):
 v=c['v'][ix];pos=np.cumsum(c['v'])[ix[v]]-1
 h=c['h'][pos];return -float(w[v]@h.sum(1)),0,(c['J'][pos],c['r'][pos],w[v,None]*h)
def delta(info):
 J,r,a=info;H=np.einsum('nij,nik,n->jk',J,J,a.sum(1)/162)
 b=np.einsum('nij,ni->j',J,np.einsum('nm,nmi->ni',a/162,r))
 d=-np.linalg.solve(H+max(1e-8,np.trace(H)*1e-4)*np.eye(3),b)
 return d*min(1.,.05/max(1e-12,np.linalg.norm(d)))
def solve(f,theta,support,a,deadline,tracker=None):
 ix,w,c,pts,log=support;op=a['solver'];hy=op in ['O2','O3','O4']
 tic=now();cost=time.process_time();trace=[];best=np.inf;win=theta.copy();pub=None;mem={};phase='start';hit=0;queries=0;ana=0;sw=None
 cap=(8 if op=='O1' else 12) if deadline==np.inf else 100000
 def guard():
  if now()+a.get('guard',0)>=deadline or len(trace)>=cap:raise End
 def fun(t,der=False):
  nonlocal best,win,pub,hit,queries
  guard();t=np.asarray(t,float);key=t.tobytes();tm=now()
  if key in mem:val,aux=mem[key];q=0;hit+=1
  else:
   if a['engine']>=3 and c is not None and np.array_equal(theta,t) and (not der or a['engine']==4):
    val,q,aux=reuse(c,ix,w);hit+=1
   else:val,q,aux=kernel(f,pts,w,t,der)
   mem[key]=val,aux
  queries+=q;stamp=now()
  assert np.isfinite(val) and max(abs(t))<=LIMIT+1e-12
  ok=val<best and stamp<deadline and op!='paper'
  if ok:
   x=t.copy();stamp=now()
   if stamp<deadline:win=x;best=val;pub=stamp
   else:ok=False
  trace.append((phase,t.tolist(),val,q,tm-tic,stamp-tic,ok))
  if stamp>=deadline:raise End
  return (val,aux) if der else val
 status='empty'
 if len(ix):
  try:
   guard()
   if op=='paper':
    t=copy.deepcopy(tracker);status=t.update(fun)['status'];stamp=now()
    if stamp<deadline and max(abs(t.theta))<=LIMIT:tracker.__dict__.update(t.__dict__);win=t.theta.copy();pub=stamp
   else:
    if hy:
     val,aux=fun(theta,True);guard();tm=now();d=delta(aux);ana=now()-tm;phase='trial'
     for h in [1.,.5,.25]:
      y=(R.from_rotvec(theta)*R.from_rotvec(d*h)).as_rotvec()
      if max(abs(y))<=LIMIT and fun(y)<val:break
     if op=='O2' and deadline==np.inf:cap=len(trace)+8
     sw=win.tolist()
    phase='Q';guard()
    if cap-len(trace)>=5:
     sol=pybobyqa.solve(fun,win.copy(),bounds=(np.full(3,-LIMIT),np.full(3,LIMIT)),rhobeg=.05,rhoend=1e-6,maxfun=cap-len(trace),do_logging=False)
     status=int(sol.flag)
    else:status='short'
  except End:status='limit'
 log.update(status=status,calls=len(trace),queries=queries,cache=hit,analytic=ana,switch=sw,trials=trace,solver=now()-tic,cpu=time.process_time()-cost,pub=pub,theta=win.tolist())
 return win,log
