"""LS-v1.1. Synchronous worker: legal observation API, score only after rollout."""
from lsbank import *
from lsclock import score
from importlib.metadata import version
import random,platform
def identity():
 return dict(pybobyqa=version('Py-BOBYQA'),scipy=scipy.__version__,torch=torch.__version__,flags=next((s.split(':')[1].split() for s in open('/proc/cpuinfo') if s.startswith('flags')),[]),threads=torch.get_num_threads(),serial=True)
def legal(obs,t0,net,method,norm,mode='F12',native=False):
 t=t0.copy();out=[];state=None
 for j,(arr,obs_j) in enumerate(obs):
  tic=now();cpu=time.process_time()
  if native:
   f=front(obs_j)[0];f.x=(f.pts-f.pose[:3,3])@f.pose[:3,:3];xy=f.xy
  else:
   ids,x,K,xy=obs_j;f=NS(x=x,ids=ids,K=K,size=[1600,900])
  features=now()-tic;f.tree=tree(xy);built=now()-tic
  if method=='W0':
   ix=np.flatnonzero(visible(f,t)[2]);w=np.ones(len(ix));fallback=False
  else:
   s=channels(f,t,norm);ix=np.flatnonzero(s['v']);scores,state=predict(f,s,net,state)
   w,fallback=weightmap(scores,method)
  pts=f.x[ix];prev=t.copy();solve=now()-tic
  if len(ix):
   best,data=optimize(t,lambda q:kernel(f,pts,w,q)[:2],mode)
   assert np.array_equal(np.array(data['trials'][0][0]),t)
   inc=data['incumbent_at']+solve;ret=now()-tic
   t=best.copy();commit=now()-tic
   out.append(t.copy());available=now()-tic
  else:
   data=dict(status='empty',trials=[],calls=0,physical=0)
   inc=commit=available=None;ret=now()-tic
  done=now()-tic;spent=time.process_time()-cpu
  check_commit(inc,ret,commit,available,done)
  trace=dict(data,j=j,arrival=arr,features=features,built=built,solve_at=solve,incumbent_at=inc,solver_returned_at=ret,committed_at=commit,available_at=available,done_at=done,returned=done,publication=available,cpu=spent,fresh=available is not None,before=prev.tolist(),theta=t.tolist(),motion=float(np.linalg.norm(t-prev)),consumed=True,pose_sha=idskey(t),support=idskey(f.ids[ix]),weights=idskey(w),K=len(ix),N=len(f.ids),fallback=fallback)
  if len(w):
   L=[r[1] for r in data['trials']]
   trace.update(mass=w.sum(),eff=w.sum()**2/(w@w),zero=np.mean(w==0),weight_q=np.percentile(w,[0,5,50,95,100]),span=np.ptp(L),ties=sum(v==min(L) for v in L),queries=sum(v[2] for v in data['trials']))
  if not j:rows=[]
  rows.append(trace)
 assert len(out)==sum(r['fresh'] for r in rows)
 return rows
def fixture(data,state):
 q=data[0][-1];assert all(np.allclose(q,z[-1],atol=1e-9,rtol=0) for z in data)
 obs=[(a,(i,x,K,e)) for i,x,K,e,a,_ in data]
 if state<0:return obs,np.zeros(3),q
 r,d=grid[state];base=R.from_rotvec(q)*R.from_rotvec(np.deg2rad(r)*d)
 t=base.as_rotvec()
 if np.max(abs(t))>LIMIT:
  obs=[(a,(i,base.inv().apply(x),K,e)) for a,(i,x,K,e) in obs]
  t=np.zeros(3);q=(base.inv()*R.from_rotvec(q)).as_rotvec()
 assert abs(angle(q,t)-r)<1e-6
 return obs,t,q
def execute(a,paths):
 with threadpool_limits(limits=1):
  cv2.setNumThreads(1);norm,nets=models(paths);data=pickle.loads(paths['saved'].read_bytes())[1]
  assert len(data)==40
  seq=[('shared','W0')]+[(name,m) for name in sorted(nets) for m in mappings]
  assert len(seq)==22
  rows=[];s=a['s'];obs,t,q=fixture(data,s)
  rng=random.Random(20261127+1000*a['i']+s);rng.shuffle(seq)
  for model,mapping in seq:
   trace=legal(obs,t,nets.get(model),mapping,norm)
   metric=score(trace,q,'synchronous')
   rows.append(dict(model=model,mapping=mapping,score=metric,trace=trace))
  return dict(rows=rows,s=s,theta=t,mode='F12',instrument=identity(),boundary='in-memory features, Train internal only',schema=schema(norm),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
