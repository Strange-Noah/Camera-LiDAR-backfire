"""ABC-v1.1 legal stream. Receives one observation and a preinitialized rotation only."""
from clocks import *
from plan11 import CFG
from scipy.ndimage import map_coordinates
from scipy.special import expit

def rel(t,q):return (R.from_rotvec(t).inv()*R.from_rotvec(q)).as_rotvec()
def plus(t,d):return (R.from_rotvec(t)*R.from_rotvec(d)).as_rotvec()
def clip(d,c):return d*min(1.,c/max(1e-12,np.linalg.norm(d)))
def net11(family):
 n=42 if family=='B' else 57
 return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3 if n==42 else 2))
def predict11(m,x):
 with torch.no_grad():return m[0](torch.as_tensor(np.clip((x-m[1])/m[2],-8,8),dtype=torch.float32)).double().numpy()

def maps(f):
 gray=cv2.cvtColor(f.image,cv2.COLOR_BGR2GRAY).astype('f')/255
 grad=np.stack([cv2.Sobel(gray,cv2.CV_64F,a,b,ksize=3) for a,b in [(1,0),(0,1)]],axis=2)
 mag=np.linalg.norm(grad,axis=2)
 unit=grad/np.maximum(mag[:,:,None],1e-12)
 mask=np.ones(gray.shape,np.uint8)
 x,y=f.xy.T.astype(int);mask[y,x]=0
 dist=np.minimum(cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE),64)/64
 sign=np.where(unit[y,x,0]!=0,unit[y,x,0],unit[y,x,1])
 return unit[y,x]*np.where(sign<0,-1.,1.)[:,None],dist,mag,unit

def sample(f,t,planes):
 normal,D,M,U=planes
 x,u,v=visible(f,t);ix=np.flatnonzero(v);d,j=f.tree.query(u[v],k=1)
 n=normal[j];good=np.linalg.norm(n,axis=1)>.5
 ix=ix[good];n=n[good];p=u[ix]
 assert len(np.unique(f.ids[ix]))==len(ix)
 J=jac(x[ix],p,f.K)
 a=np.einsum('nji,nj->ni',J,n)
 pts=p[:,None,:]+np.array([-64,-32,-16,-8,-4,-2,0,2,4,8,16,32,64])[None,:,None]*n[:,None,:]
 coords=pts[:,:,::-1].transpose(2,0,1)
 valid=((pts>=0)&(pts<=np.asarray(f.size)-1)).all(2)
 def interp(z):return map_coordinates(z,coords,order=1,mode='constant',cval=0,prefilter=False)
 cosine=np.zeros_like(pts[:,:,0])
 for j in range(0,len(n),256):
  # Bilinear interpolation of the absolute cosine map at the four pixel corners.
  h=slice(j,j+256);q=pts[h];lo=np.floor(q).astype(int);frac=q-lo
  for dx in range(2):
   for dy in range(2):
    pix=np.clip(lo+[dx,dy],0,np.asarray(f.size)-1)
    unit=U[pix[:,:,1],pix[:,:,0]]
    cosine[h]+=abs((unit*n[h,None]).sum(2))*np.prod(1-abs(frac-[dx,dy]),axis=2)*valid[h]
 X=np.column_stack([np.stack([interp(D),interp(M),cosine,valid],2).reshape(len(ix),52),x[ix,2],d[good],n,np.linalg.norm(a,axis=1)])
 assert X.shape==(len(ix),57) and np.isfinite(X).all()
 return X,a,ix,p,n,int(v.sum())

def equation(a,c,d):
 H=a.T@(c[:,None]*a);b=a.T@(c*d);tr=float(H.trace())
 ratio=float(np.linalg.eigvalsh(H)[0]/max(tr,1e-12))
 if (c>=.5).sum()<6 or ratio<1e-5:return None,ratio
 try:return clip(np.linalg.solve(H+np.eye(3)*max(1e-8,tr*1e-4),b),.05),ratio
 except np.linalg.LinAlgError:return None,ratio

def loss_details(f,pts,w,t):
 # Match core.kernel scalar, order, dtype, and cKDTree call exactly.
 x=R.from_rotvec(t).inv().apply(pts);u,v=project(x,f.K,*f.size)
 d,j=f.tree.query(u[v],k=10);h=np.exp(-d*d/162)
 loss=-float(w[v]@h.sum(1))
 r=np.zeros(len(pts));r[v]=h.sum(1);near=np.full(len(pts),-1);near[v]=j[:,0]
 dst=np.zeros(len(pts));dst[v]=d[:,0]
 return loss,int(v.sum()),(u,v,r,near,dst)

def features42(t,q,l0,l,origin,trial,N,w,size):
 u,v,h,j,d=origin;_,b,hq,k,dq=trial
 z=(hq-h)/10;delta=np.degrees(rel(t,q));common=v&b
 block=np.minimum((u/(np.array(size)/[4,3])).astype(int),[3,2])@np.array([1,4])
 count=np.bincount(block,minlength=12)
 area=np.c_[np.bincount(block,z,minlength=12)/np.maximum(1,count),count/len(z)]
 match=[np.mean(j[common]!=k[common]),np.mean(d[common]-dq[common])] if common.any() else [0,0]
 x=np.r_[delta,np.linalg.norm(delta),(l0-l)/(10*w.sum()+1e-12),(l0-l)/(abs(l0)+1e-6),v.sum()/N,b.sum()/N,
  z.mean(),z.std(),np.percentile(z,[10,50,90]),np.mean(z>1e-4),np.mean(z< -1e-4),area.ravel(),match,np.mean(~b)]
 assert x.shape==(42,) and np.isfinite(x).all()
 return x
def unique(t,rows):
 taken=[t]
 for i,row in enumerate(rows):
  q=row[0]
  if not any(np.linalg.norm(rel(p,q))<1e-8 for p in taken):
   taken.append(q);yield i

def search(f,t,sup,cap=12,radius=.05,until=np.inf,side=False):
 ix,w,_,pts,_=sup;rows=[];memo={};stop='empty';tic=now()
 def fn(x):
  if len(rows)>=cap or now()+(CFG['guard'] if cap==100000 else 0.)>=until:raise End
  q=np.asarray(x,dtype=float);key=q.tobytes()
  assert np.isfinite(q).all() and np.max(abs(q))<=LIMIT+1e-12
  hit=key in memo
  if not hit:memo[key]=(loss_details if side else kernel)(f,pts,w,q)
  val,n,aux=memo[key];stamp=now()
  if not np.isfinite(val):raise FloatingPointError()
  rows.append((q.copy(),val,0 if hit else n,stamp,aux,hit))
  if stamp>=until:raise End
  return val
 if len(ix):
  try:
   sol=pybobyqa.solve(fn,t.copy(),bounds=(np.full(3,-LIMIT),np.full(3,LIMIT)),rhobeg=radius,rhoend=1e-6,maxfun=cap,do_logging=False)
   stop=int(sol.flag)
  except End:stop='deadline'
 ready=[i for i,r in enumerate(rows) if r[3]<until]
 win=min(ready,key=lambda i:rows[i][1]) if ready else None
 if rows and not np.array_equal(rows[0][0],t):raise ValueError('initial request changed')
 return rows,win,ready,stop

def vectorize(f,t,sup,rows,eligible):
 ix,w,_,pts,_=sup
 ids=[i for i in unique(t,rows) if i in eligible]
 X=[features42(t,rows[i][0],rows[0][1],rows[i][1],rows[0][4],rows[i][4],len(f.ids),w,f.size) for i in ids]
 return ids,np.asarray(X,dtype=float).reshape(-1,42)
def choose(t,Q,pred,short):
 ok=[i for i,(l,g,a) in enumerate(pred) if expit(l)>=.65 and g>.01 and (not short or a>.01)]
 if not ok:return None,t
 i=min(ok,key=lambda k:(-pred[k,1],np.linalg.norm(rel(t,Q[k])),k))
 return i,plus(t,clip(rel(t,Q[i]),np.deg2rad(pred[i,2]))) if short else Q[i]

def evolve(c,last,direction):
 if direction is None:return max(np.deg2rad(.1),c*.5),None
 if last is None:return c,direction
 m=last@direction/np.linalg.norm(last)/np.linalg.norm(direction)
 return np.clip(c*(1.5 if m>=.5 else .5 if m<=0 else 1.),np.deg2rad(.1),.05),direction
def cached(sup,f):
 return (NS(tree=f.tree,size=f.size,K=f.K),sup[3],sup[1])
def current(f,t,net,norm):
 return support(f,t,norm,net,1.,(torch.zeros(16),None),False)[0]
def valid(q):return np.isfinite(q).all() and np.max(np.abs(q))<=LIMIT

def rollout(observations,initial,method,nets,norm,gate,trained=None,full=False,keepX=False):
 assert valid(initial)
 track=PaperTracker();track.theta=initial.copy();t=initial.copy()
 hist=[];last=None;radius=.05;trace=[]
 for obs in observations:
  before=t.copy();native_o=method=='O';begin=now();cpu=time.process_time()
  end=begin+CFG['budget_s'] if full and not native_o else np.inf
  log=dict(calls=0,queries=0,requests=[],reason='front',radius=radius);candidate=cache=inc=None
  if full:
   f,dec,pts=front(obs,end)
   log.update(decode=dec-begin,points=pts-begin,features=now()-begin)
   if f is not None and now()+CFG['guard']<end:
    f.tree=KDTree(f.xy);f.x=(f.pts-f.pose[:3,3])@f.pose[:3,:3]
   else:f=None
  else:f=obs
  log['built']=now()-begin
  if f is not None and now()+CFG['reserve_select']<end:
   if native_o:
    assert np.array_equal(track.theta,t)
    score,accepted,trials,reason,started=native(f,track,gate)
    assert len(trials)==7*int(accepted)
    if reason=='UPDATED':candidate=track.theta.copy()
    log.update(gate=score,calls=len(trials),queries=None,requests=trials,reason=reason,search=started-begin)
   elif method.startswith('C-N'):
    assert hasattr(f,"image")
    planes=maps(f);log['map_s']=now()-begin
    X,a,ix,_,_,nv=sample(f,t,planes);log.update(valid=len(ix),queries=nv,reason='support',sample=now()-begin)
    if len(ix) and now()<end:
     y=predict11(trained,X);c=expit(y[:,1]);d=64*np.tanh(y[:,0])
     delta,ratio=equation(a,c,d);log.update(reliable=int((c>=.5).sum()),condition=ratio,reason='degenerate')
     if delta is not None:candidate=plus(t,delta);log['reason']='normal'
   else:
    A3=method.endswith('A3');A2=method.endswith('A2');B=method.startswith('B')
    sup=current(f,t,nets[method[:2] if method.startswith('C') else 'C2'],norm)
    cache=cached(sup,f) if A3 and len(sup[0]) else None
    until=end-(0 if method=='C2-Open' else .025 if A3 else .010)
    cap=100000 if method=='C2-Open' else 8 if A3 else 12
    log.update(search=now()-begin,visible=len(sup[0]),reason='no_trial')
    rows,win,ready,stop=search(f,t,sup,cap,radius,until,B)
    log.update(stop=stop,returned=now()-begin,calls=len(rows),queries=sum(q[2] for q in rows))
    if win is not None:inc=rows[win][3]-begin
    if win is not None and any(i and np.linalg.norm(rel(t,rows[i][0]))>=1e-8 for i in ready):
     q=rows[win][0];d=rel(t,q);s=np.linalg.norm(d)
     log.update(raw=d,winner=win,reason='minimum')
     if B:
      ids,X=vectorize(f,t,sup,rows,ready);Q=[rows[i][0] for i in ids];pred=predict11(trained,X)
      idx,candidate=choose(t,Q,pred,method.startswith('B2'))
      log.update(indices=ids,pred=pred,selected=idx,reason='gated' if idx is None else 'selected')
      if keepX:log.update(X=X,Q=Q)
     elif s<1e-8:candidate=t
     elif method.endswith('A1') or A2:candidate=plus(t,clip(d,radius if A2 else np.deg2rad(.5)))
     elif A3:
      ds=[(rows[0][1]-rows[win][1])/(10*sup[1].sum()+1e-12)]
      refs=[];aborted=False
      for slot in hist:
       if slot is None:continue
       hf,hp,hw=slot;cost=[]
       for point in (t,q):
        if now()>=end:aborted=True;break
        v,n,_=kernel(hf,hp,hw,point);log['calls']+=1;log['queries']+=n;cost.append(v)
       refs.append(cost)
       if aborted:break
       ds.append((cost[0]-cost[1])/(10*hw.sum()+1e-12))
      assert log['calls']<=12
      passed=ds[0]>1e-6 and (len(ds)==1 or max(ds[1:])>1e-6 and sum(ds)>0)
      log.update(history=refs,D=ds,reason='incomplete' if aborted else 'accepted' if passed else 'veto')
      if not aborted:candidate=q if passed else t
     else:candidate=q
    log['requests']=[(q,l,n,stamp-begin,hit) for q,l,n,stamp,_,hit in rows]
  solver=now()-begin
  if candidate is not None and not valid(candidate):
   if native_o:raise ValueError('native out of domain')
   log['reason']='bounds';candidate=None
  kind='NO_RESULT';delivered=None
  if candidate is not None:
   action=rel(t,candidate);move=np.linalg.norm(action)>=1e-8
   newradius,newlast=evolve(radius,last,R.from_rotvec(t).apply(action) if move else None) if method.endswith('A2') else (radius,last)
   pending=candidate.copy() if move else t.copy()
   committed=now();published=pending.copy();stamp=now()
   if stamp<=end:
    kind='MOVE' if move else 'KEEP';delivered=stamp-begin;t=published;radius,last=newradius,newlast
    log['committed']=committed-begin
   else:log['reason']='late'
  if kind=='NO_RESULT':
   last=None;cache=None
   if now()>=end:log['reason']='late'
  hist=(hist+[cache])[-2:]
  done=now()-begin
  log.update(theta=t.copy(),before=before,kind=kind,inc=inc,solver_end=solver,available=delivered,done=done,cpu=time.process_time()-cpu,over=done>CFG['budget_s'])
  trace.append(log)
 return trace

