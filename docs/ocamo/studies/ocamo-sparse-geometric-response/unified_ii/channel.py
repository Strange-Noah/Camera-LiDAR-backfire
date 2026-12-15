# Reuse archived frame loading and worker definitions. No trajectory optimization.
from pathlib import Path
src0=Path('sample.py').read_text()
exec(src0[:src0.index('for i in (0,6,12,18)')])
from review import save
from time import perf_counter as clock
from math import ceil
src1=Path('u_mech_worker.py').read_text()
exec(src1[src1.index('def balanced'):src1.index('def local')])
exec(textwrap.dedent(src1[src1.index("    def features"):src1.index("    from scipy.stats import kendalltau",src1.index("    def features"))]))
fn=textwrap.dedent(src1[src1.index('    def choose'):src1.index('    nn_cache=[]')])
exec(fn.replace('return ids,s,tm-t,clock()-tm','return ids'))
nn_cache=[];out=[];diag=[];history=[];fast=[]
def testframe():
 theta=np.zeros(3)
 uv,valid=project_at(theta)
 J=jac(f.points[valid],uv[valid],f.intrinsic)
 JJ=np.zeros((n,3,3));JJ[valid]=J.transpose(0,2,1)@J
 for col,p in enumerate((.025,.05)):
  k=ceil(p*n);top=rank[:k]
  for kind in ['top','dir','space','region','logdet','fill']:
   ix=choose(f,theta,p,kind)
   H=JJ[ix].sum(0);h=np.linalg.eigvalsh(H)
   u=uv[ix[valid[ix]]]
   out.append(dict(i=i,p=p,kind=kind,visible=len(u),bins=len(np.unique(np.floor(u/64),axis=0)),lmin=h[0],cond=h[-1]/h[0] if h[0]>0 else None,logdet=np.log(h+1e-8).sum(),match=len(np.intersect1d(ix,top))/k,margin=con[ix].sum(0).min()/k))
  if i:continue
  a=np.load('small-audit.npz');assert np.array_equal(ids,a['feature_ids'][:n])
  xs,xj,xv=[a['module_'+k][:n] for k in ('XS','XJ','XV')]
  assert (xs.shape[1],xj.shape[1],xv.shape[1])==(14,15,15)
  cols=[]
  for xx,name in zip([xs,xj,xv],['XS','XJ','XV']):
   cols.extend([np.where(np.isfinite(xx),(xx-norm[name][0])/norm[name][1],0),~np.isfinite(xx)])
  X=torch.tensor(np.column_stack(cols),dtype=torch.float32)
  for name,net in models.items():
   old=[0,1,56,61,64]+{'F1':[],'F2':[7,8],'F3':[32,33,34]}[name[:2]]
   real=[0,1,58,63,66]+{'F1':[],'F2':[7,8],'F3':[34,35,36]}[name[:2]]
   nn_cache.clear();xp,_=features(f,theta,name[:2])
   with torch.no_grad():
    s=net(X[:,old])[:,col].numpy();r=net(xp)[:,col].numpy()
   v=order(ids,s)[:k];u=order(ids,r)[:k]
   history.append(dict(name=name,p=p,recall_cache=len(np.intersect1d(v,top))/k,recall_online=len(np.intersect1d(u,top))/k,match=len(np.intersect1d(v,u))/k,teacher_max=float(np.max(np.abs(a['teacher'][:n]-w))),mae_to_cache=(X[:,old]-xp).abs().mean(0).tolist(),mae_to_corrected=(X[:,real]-xp).abs().mean(0).tolist(),direct_tie_diff=len(set(v)^set(np.lexsort((ids,-s))[:k]))))
  # Hash only score ties in the retained region, including the boundary. No identity cache.
  for score in (s,r,np.zeros_like(r),np.round(r,2)):
   for seed in [0,20261130,20261134]:
    ref=order(ids,score,seed)[:k];ts0=[]
    for _ in range(5):
     t0=clock();assert len(np.unique(ids))==n and np.isfinite(score).all()
     a0=np.argsort(-score,kind='stable');b0=score[a0];near=np.flatnonzero(b0[:k]==b0[1:k+1])
     for st in near:
      if st and b0[st-1]==b0[st]:continue
      en=st+1
      while en<n and b0[en]==b0[st]:en+=1
      sub=a0[st:en];a0[st:en]=sub[order(ids[sub],score[sub],seed)]
     np.sort(a0[:k]);ts0.append(1000*(clock()-t0));assert np.array_equal(a0[:k],ref)
    fast.append(dict(p=p,seed=seed,equal=len(near),ms=float(np.median(ts0))))
body=src0[src0.index('for i in (0,6,12,18)'):src0.index('  for col,p')].replace('[0,19,39]','[0]').replace('SimpleNamespace(points=', 'SimpleNamespace(feature_ids=ids,points=')
exec(body+'  testframe()\n')
save('channels',history);save('selection_geometry',out);save('lazy_hash',fast)
