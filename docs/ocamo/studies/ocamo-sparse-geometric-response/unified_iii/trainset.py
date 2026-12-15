from run import *
# No source pixels are exported. Only per-feature observable channels and pair costs are retained.
def prepare(job,paths):
 t0=now();tr=job['track'];norm={k:np.asarray(v) for k,v in json.loads(paths['norm'].read_bytes()).items()}
 geo=json.loads(gzip.decompress(paths['geometry'].read_bytes()))['records']
 with np.load(paths['cache']) as z:
  assert str(z['identity'])==job['token']
  data={k:z[k] for k in ['module_XS','module_XJ','module_XV','feature_ids','counts','teacher','odd','even','scale_a','scale_c']}
 end=np.r_[0,data['counts'].cumsum()]
 saved=[];diag=[];state=np.zeros(3);trigger=[];margin=[]
 for j,tok in enumerate(tr['tokens']):
  sl=slice(end[j],end[j+1]);g=geo[j]['states'][tr['camera']];pose=np.array(g['perturbed_camera2lidar']);assert geo[j]['sample_token']==tok
  with np.load(paths['x'+str(j)],allow_pickle=False) as z:
   ids=z['feature_id'];n=len(ids);assert z['conditions'].tolist()==[tr['condition']]
   xyz=(z['xyz']-pose[:3,3])@pose[:3,:3];edge=z['image_edge_xy']
  sid=data['feature_ids'][sl];order0=np.argsort(sid);ii=order0[np.searchsorted(sid[order0],ids)]
  assert n==len(sid)==len(np.unique(ids)) and np.array_equal(sid[ii],ids)
  d={m:data['module_'+m][sl][ii] for m in ('XS','XJ','XV')}
  u=d['XV'];mask=np.isfinite(u[:,1])&(xyz[:,2]>.1)
  assert mask.sum()>=10
  val=xyz[mask,:2]/xyz[mask,2:3]
  K=np.eye(3)
  for k in range(2):
   K[k,k],K[k,2]=np.linalg.lstsq(np.c_[val[:,k],np.ones(len(val))],u[mask,k+1],rcond=None)[0]
  size=np.rint((u[mask,1:3]+u[mask,3:5]).mean(0)).astype(int)
  f=NS(x=xyz,K=K,tree=cKDTree(edge),ids=ids,size=size)
  q=np.c_[data['odd'][sl][ii]/data['scale_a'],data['even'][sl][ii]/data['scale_c']]
  rank=order(ids,data['teacher'][sl][ii]*np.linalg.norm(q,axis=1))
  a=cfg('visible',1,3,engine=2)
  initial=np.zeros(3)
  start=state.copy()
  state,log=solve(f,start,select(f,start,a,{},norm),a,np.inf)
  trigger.append(np.rad2deg(np.linalg.norm(state-start)))
  # rollback-free Train-only state augmentation
  roll=descr(f,start,norm);v=roll['v']
  xy=visible(f,state)[1];good=v&np.isfinite(xy[:,0])
  if good.any():margin.append(float(np.percentile(np.linalg.norm(xy[good]-roll['u'][good],axis=1),99)))
  Z=zcol(d,norm)
  X=fromcache(Z,'designed');old=fromcache(Z,'legacy')
  check=descr(f,initial,norm)
  diff=np.max(abs(check['designed']-X),axis=0)
  assert np.array_equal(check['v'],u[:,8]==0) and np.max(abs(xyz[:,2]-u[:,0]))<1e-6
  theta,base=solve(f,initial,select(f,initial,a,{},norm),a,np.inf) if np.any(start) else (state,log)
  points=np.unique(np.round(np.vstack([initial,*[x[1] for x in base['trials']],*[np.deg2rad(a0)*np.eye(3) for a0 in (.1,-.1,1,-1,3,-3)]]),12),axis=0)
  truth=R.from_matrix(g['injected_Q']).inv()
  E=np.degrees((truth.inv()*R.from_rotvec(points)).magnitude())
  L=np.zeros((len(points),n),dtype='f')
  for m,theta in enumerate(points):
   x,uv,w=visible(f,theta);dist=f.tree.query(uv[w],k=10)[0];L[m,w]=-np.exp(-dist**2/162).sum(1)
  saved.append((ids,X,old[:,:7],roll['designed'][:,:7],check['v'],rank,L,E,points,roll['v']))
  diag.append(dict(j=j,N=n,identity=idskey(ids),maxdiff=diff.tolist(),candidates=len(E),K=K.tolist(),degenerate=int(np.sum(abs(check['designed']-X)>1e-5)),valid=int(sum(check['v']))))
 import pickle
 return dict(i=job['i'],key=job['key'],cases=[],diag=diag,elapsed=now()-t0,trigger=trigger,margin=margin),pickle.dumps(saved,protocol=5)
