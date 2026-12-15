from core import *
from types import SimpleNamespace as NS
def paired(fs,nets,norm,ts,ww,qref,truth):
 rng=np.random.default_rng(1213)
 rows=[];bank=[];zero=np.zeros(3)
 for j,f in enumerate(fs):
  c=descr(f,zero,norm)
  guesses=solve(f,zero,select(f,zero,cfg('visible',1,3),nets,norm),cfg(),np.inf)[1]['trials']
  angles=np.unique(np.vstack([zero,*[x[1] for x in guesses],*[np.deg2rad(a)*np.eye(3) for a in (.1,-.1,1,-1,3,-3)]]),axis=0)
  loss=[];vis=[]
  for t in angles:
   x,u,v=visible(f,t);d=f.tree.query(u[v],k=10)[0]
   y=np.zeros(len(x));y[v]=-np.exp(-d**2/162).sum(1);loss.append(y);vis.append(v)
  target=R.from_rotvec(truth[j]);errs=np.degrees((target.inv()*R.from_rotvec(angles)).magnitude());E=np.linalg.norm(truth[j])*180/np.pi
  Q=ww[j]@qref[j]
  for p in P:
   s=infer(nets['F2MLP'],c['legacy'][:,cols('F2')],p)
   for a in matrix('A',0):
    if a['p']!=p or a['clock']!='calls':continue
    ix,w,_,_,info=select(f,zero,a,nets,norm)
    q=w@qref[j][ix];r=np.linalg.norm(q);R0=np.linalg.norm(Q)
    l=np.asarray(loss)[:,ix]@w
    ii,jj=np.triu_indices(len(l),1);de=errs[ii]-errs[jj];dl=l[ii]-l[jj]
    mask=np.abs(de)>1e-8;ties=np.abs(dl)<1e-8
    best=l.argmin()
    bank.append(dict(j=j,id=hashid(a),n=len(ix),v=info['visible'],recall=len(set(ix)&set(ts[j][:info['K']]))/info['K'],cos=q@Q/(r*R0) if r*R0 else None,amp=r/R0 if R0 else None,pairs=mask.sum(),wins=((de*dl>0)&mask&~ties).sum(),ties=(ties&mask).sum(),gain=E-errs[best],regret=errs[best]-errs.min(),empty=not len(ix),zero=r==0,near_zero=E<1e-8))
   for live in (False,True):
    for rep in range(5):
     ref={}
     for e in rng.permutation(5):
      a=cfg(p=p,engine=int(e));t0=now();h=NS(x=f.x,ids=f.ids,edge=f.edge,tree=cKDTree(f.edge),K=f.K,size=f.size)
      t1=now();ix,w,ctx,x,log=select(h,zero,a,nets,norm,frozen=None if live else s)
      t2=now()
      y,n,aux=(reuse(ctx,ix,w) if e>=3 else kernel(h,x,w,zero,e<3))
      t3=now()
      if e==3:aux=kernel(h,x,w,zero,True)[2]
      step=delta(aux);t4=now()
      seq=np.asarray([y]+[kernel(h,x,w,t)[0] for t in angles])
      rows.append(dict(j=j,p=p,live=live,rep=rep,e=int(e),tree=t1-t0,select=t2-t1,initial=t3-t2,analytic=t4-t3,total=t4-t0,query=n,**log))
      ref[e]=(ix,w,seq,step,rows[-1])
     for e,(ix,w,seq,step,log) in ref.items():
      i0,w0,L,d,_=ref[0];log.update(same_ids=np.array_equal(i0,ix),same_weight=np.array_equal(w0,w),loss_max=np.max(abs(L-seq)),rank=np.array_equal(np.argsort(L),np.argsort(seq)),step=np.max(abs(step-d)))
 return rows,bank
