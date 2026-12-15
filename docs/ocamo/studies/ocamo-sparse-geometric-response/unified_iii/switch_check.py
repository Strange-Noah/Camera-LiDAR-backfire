"""Counterfactual pure refinement from recorded O2 switches plus local-only certificate timing."""
from core import *
from run import NS
def fixed(f,pts,w,t,ref):
 x=R.from_rotvec(t).inv().apply(pts);u,v=project(x,f.K,*f.size)
 n=int(v.sum())
 if ref is None:
  d=f.tree.query(u[v],k=10)[0]
  return -float(w[v]@np.exp(-d*d/162).sum(1)),0,n
 anchor,known,neighbors,radius=ref
 ok=known&v
 ok[ok]=np.linalg.norm(u[ok]-anchor[ok],axis=1)<radius[ok]
 fallback=v&~ok
 vals=np.zeros(len(u))
 if ok.any():
  offsets=u[ok,None]-f.tree.data[neighbors[ok]]
  vals[ok]=np.exp(-np.einsum('ijk,ijk->ij',offsets,offsets)/162).sum(1)
 if fallback.any():
  d=f.tree.query(u[fallback],k=10)[0]
  vals[fallback]=np.exp(-d*d/162).sum(1)
 return -float(w[v]@vals[v]),int(ok.sum()),n
def measure(f,x,w,start,seq):
 tic=now();u,v=project(R.from_rotvec(start).inv().apply(x),f.K,*f.size)
 d,j=f.tree.query(u[v],k=11);nb=np.zeros((len(x),10),int);nb[v]=j[:,:10]
 margin=np.zeros(len(x));margin[v]=(d[:,10]-d[:,9])/2-1e-8
 ref=u,v,nb,margin;prep=now()-tic
 tic=now();out=[fixed(f,x,w,p,ref) for p in seq];return out,prep,now()-tic
def diagnose(frames,nets,norm,ts,prior,truth):
 out=[];rng=np.random.default_rng(1213)
 for case in prior['cases']:
  a=case['a']
  if a['solver']!='O2' or a['clock']!='calls':continue
  for j,(f,row) in enumerate(zip(frames,case['trace'])):
   t=np.array(row['before']);s=select(f,t,a,nets,norm,ts[j] if a['model']=='T2' else None)
   ix,w,_,pts,meta=s;assert meta['identity']==row['identity']
   initial=np.array(row['switch']);src=[q for q in row['trials'] if q[0]=='Q']
   best,log=solve(f,initial,s,a|dict(solver='O1'),np.inf)
   seq=[np.array(q[1]) for q in log['trials']]
   assert seq
   same=len(seq)==len(src) and all(np.array_equal(p,q[1]) for p,q in zip(seq,src))
   if same:assert max(abs(a[2]-b[2]) for a,b in zip(src,log['trials']))<1e-7
   times=[]
   for flag in rng.permutation(2):
    if flag:cert,setup,cert_t=measure(f,pts,w,initial,seq)
    else:
     tic=now();direct=[fixed(f,pts,w,p,None) for p in seq];plain_t=now()-tic
   lossmax=max(abs(a[0]-b[0]) for a,b in zip(cert,direct))
   err=lambda v:np.rad2deg((R.from_rotvec(truth[j]).inv()*R.from_rotvec(v)).magnitude())
   out.append(dict(j=j,p=a['p'],model=a['model'],queries=sum(t[2] for t in cert),saved=sum(t[1] for t in cert),prep=setup,cert=cert_t,direct=plain_t,lossmax=lossmax,equal_seq=same,delta=np.linalg.norm(best-row['theta']),before=err(t),switch=err(initial),end=err(best),calls=len(seq),winner_equal=np.argmin([t[0] for t in cert])==np.argmin([t[0] for t in direct])))
 assert len(out)==160
 return out
