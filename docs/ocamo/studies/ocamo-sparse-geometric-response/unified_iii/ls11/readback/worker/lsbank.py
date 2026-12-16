"""Private LS B/C. Common poses are constructed without teacher or evaluator access."""
from lsgeo import *
from lsrun import unpack
from lsclock import angle
from scipy import sparse as sp
from scipy.optimize import linprog
import itertools,base64,zlib,resource
mappings=['W1-raw','W1','W2','W3','W4','W5','W6']
axes=np.r_[np.eye(3),-np.eye(3)]
diagonal=np.array(list(itertools.product([-1.,1.],repeat=3)))/np.sqrt(3)
grid=[(0.,np.zeros(3))]+[(r,d) for r in [.25,.5,1,2,5,10] for d in axes]
def encode_mat(x):
 y=np.ascontiguousarray(x);return [y.dtype.str,y.shape,base64.b64encode(zlib.compress(y.tobytes(),1)).decode()]
def decode_mat(p):return np.frombuffer(zlib.decompress(base64.b64decode(p[2])),dtype=p[0]).reshape(p[1])
def shifted(f,truth,r,d):
 star=R.from_rotvec(truth);pose=star*R.from_rotvec(np.deg2rad(r)*d)
 t=pose.as_rotvec();assert abs(angle(truth,t)-r)<1e-6
 if max(abs(t))<=LIMIT:return f,t,truth,False
 x=pose.inv().apply(f.x);q=(pose.inv()*star).as_rotvec()
 assert np.allclose(x@R.from_rotvec(q).as_matrix(),f.x@star.as_matrix(),atol=1e-9,rtol=1e-10)
 return NS(**(vars(f)|dict(x=x))),np.zeros(3),q,True
def cost(f,t):
 x,u,v=visible(f,t);y=np.zeros(len(v))
 y[v]=-np.exp(-f.tree.query(u[v],10,eps=0)[0]**2/162).sum(axis=1)
 return y
def generate(f,t,norm,nets):
 s=channels(f,t,norm);ix=np.flatnonzero(s['v'])
 if not len(ix):return None
 X,b,c=physics(f,s);V=f.x[ix];w={'W0':np.ones(len(ix))};scores={};falls=[]
 for k,net in nets.items():
  scores[k]=predict(f,s,net)[0]
  for m in mappings:
   name=k+'_'+m;w[name],fall=weightmap(scores[k],m)
   if fall:falls.append(name)
 def trial(name):return optimize(t,lambda q:kernel(f,V,w[name],q)[:2],'F12')[1]
 pure=trial('W0');test=trial('C0_W1-raw')
 poses=[];why=[];dropped=[];base=R.from_rotvec(t)
 def add(q,key):
  if np.max(abs(q))>LIMIT:dropped.append([key,q]);return
  if not any(np.max(abs(p-q))<1e-12 for p in poses):poses.append(q);why.append(key)
 add(t,'start')
 for row in pure['trials']:add(np.array(row[0]),'uniform')
 for r in [.1,.5,1,3]:
  for d in axes:add((base*R.from_rotvec(np.deg2rad(r)*d)).as_rotvec(),'axis')
 split=len(poses)
 for r in [.25,.75,2]:
  for d in diagonal:add((base*R.from_rotvec(np.deg2rad(r)*d)).as_rotvec(),'diagonal')
 for row in test['trials']:add(np.array(row[0]),'C0')
 F=np.stack([cost(f,q) for q in poses]);assert split<len(F)
 for k,z in [('W0',pure),('C0_W1-raw',test)]:
  for q,L,*_ in z['trials']:
   pos=np.argmin(np.max(abs(np.array(poses)-q),axis=1))
   assert abs(F[pos,ix]@w[k]-L)<=1e-9*(1+abs(L))
 return dict(F=F,ix=ix,X=X,b=b,c=c,fallback=falls,score=scores,w=w,split=split,poses=np.array(poses),sources=why,outside=dropped,plain=pure,probe=test)
def view(L,E,n):
 def one(I):
  v=L[I];e=E[I];k=int(v.argmin())
  return dict(error=e[k],regret=e[k]-e.min(),index=I[k],span=np.ptp(v),ties=int((v-v.min()<=1e-9*(1+abs(v.min()))).sum()))
 return dict(base=one(np.arange(n)),extra=one(np.r_[0,n:len(L)]))
def analyze(a,f,t,q,oracle,rank,norm,nets):
 g=generate(f,t,norm,nets)
 if g is None:return dict(empty=True)
 E=angle(q,g['poses']);F=g.pop('F');ix=g.pop('ix');V=F[:,ix];n=g['split']
 maps={};w=g.pop('w')
 for name,v in (w|{'F4-intersection':oracle[ix],'F4-original':oracle}).items():
  A=F if name=='F4-original' else V
  if v.sum()<=1e-12:maps[name]=dict(zero=True);continue
  L=A@v
  maps[name]=view(L,E,n)|dict(mass=v.sum(),effective=v.sum()**2/(v@v),quantiles=np.percentile(v,[0,5,50,95,100]),zero_fraction=np.mean(v==0),ratio=v.max()/v.min() if v.min()>0 else None,loss=L)
 for k in ['b','c','X']:g[k]=encode_mat(g[k])
 return g|dict(V=encode_mat(V),selection=encode_mat(ix),rank=encode_mat(rank[ix]),N=len(f.ids),ids=idskey(f.ids),sel_id=idskey(f.ids[ix]),maps=maps,E=E,t=t,q=q)
def frame(a,paths,j,geo):
 tr=a['track'];assert tr['tokens'][j]==geo[j]['sample_token']
 state=geo[j]['states'][tr['camera']];pose=np.array(state['perturbed_camera2lidar'])
 with np.load(paths['x'+str(j)],allow_pickle=False) as z:
  f=NS(ids=z['feature_id'],x=(z['xyz']-pose[:3,3])@pose[:3,:3],K=np.array(a['K'][j]),size=[1600,900],tree=tree(z['image_edge_xy']))
 return f,R.from_matrix(state['injected_Q']).inv().as_rotvec()
def models(paths):
 norm={k:np.asarray(v) for k,v in json.loads(paths['norm'].read_bytes()).items()}
 fit=unpack(paths['fit'])
 return norm,{k:load_net(v|dict(schema=schema(norm)),norm) for k,v in fit['models'].items() if k in ['C0','C2','C3']}
def execute(a,paths):
 with threadpool_limits(limits=1):
  if a['stage']=='train-cert':return certificates(a,paths)
  norm,nets=models(paths);geo=unpack(paths['geometry'])['records']
  data=pickle.loads(paths['derived'].read_bytes());rows=[]
  with np.load(paths['cache'],allow_pickle=False) as h:
   ends=np.r_[0,np.cumsum(h['counts'])];ids=h['feature_ids'];teacher=h['teacher']
  for j in a['frames']:
   f,q=frame(a,paths,j,geo)
   fid,_,_,_,_,order0=data[j][:6];assert np.array_equal(fid,f.ids)
   sl=slice(ends[j],ends[j+1]);u=ids[sl];p=np.argsort(u);ii=p[np.searchsorted(u[p],fid)]
   assert np.array_equal(u[ii],fid);oracle=teacher[sl][ii]
   for k,(r,d) in enumerate(grid):
    start=now();ff,t,qq,rebase=shifted(f,q,r,d)
    g=analyze(a,ff,t,qq,oracle,np.argsort(order0),norm,nets)
    rows.append(g|dict(j=j,k=k,r=r,axis=d,rebased=rebase,seconds=now()-start))
  return dict(rows=rows,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
DOMAINS=['09','05','01','4V','Free','09fixed','05fixed','01fixed']
def constraints(m,name):
 I=sp.eye(m,format='csc');h=np.ones(m);col=sp.csc_matrix(h[:,None]);zero=col*0
 if name in ('4V','Free'):
  A=sp.hstack([-I,zero]);b=h*0
  if name=='4V':A=sp.vstack([A,-A]);b=np.r_[b,4*h]
 else:
  d={'09':.1,'05':.5,'01':.9}[name[:2]];lo,hi=1-d,1+d
  A=sp.bmat([[-I,col*lo],[I,-hi*col],[None,sp.csc_matrix([[-1.],[1.]])]],format='csc')
  b=np.r_[h*0,h*0,[-1.,1.] if name.endswith('fixed') else [-1/hi,1/lo]]
 return sp.csc_matrix(A),b
def solve(V,name,bad,good,prior=None):
 import clarabel as cl
 m=V.shape[1];A,b=constraints(m,name)
 if name in ('4V','Free'):
  A=sp.vstack([A,sp.csc_matrix(([1.,-1.],([0,1],[m,m])),shape=(2,m+1))]);b=np.r_[b,1.,-1.]
 if prior is not None:
  P,cut=prior;A=sp.vstack([A,sp.hstack([-sp.csc_matrix(P),np.zeros((len(P),1))])]);b=np.r_[b,np.full(len(P),-cut*m)]
 # Variables are m*u, m*q, m*gamma. Feasibility and gaps below use physical units.
 settings=cl.DefaultSettings();settings.verbose=False;settings.max_iter=200
 settings.tol_gap_rel=1e-10;settings.tol_gap_abs=1e-9;settings.tol_feas=1e-10
 def opt(C,bd,c,diag,dim):
  eq=sp.csc_matrix(np.r_[np.ones(m),np.zeros(dim-m)][None,:])
  M=sp.vstack([eq,C],format='csc');rhs=np.r_[m,bd]
  z=cl.DefaultSolver(sp.diags(diag,format='csc'),c,M,rhs,[cl.ZeroConeT(1),cl.NonnegativeConeT(len(bd))],settings).solve()
  x=np.asarray(z.x);y=np.asarray(z.z);g=M@x-rhs
  cert=dict(status=str(z.status),primal=float(max(abs(g[0]),np.max(g[1:]))/m),dual=float(max(np.max(abs(diag*x+c+M.T@y)),-np.min(y[1:]))),gap=float(abs(z.obj_val-z.obj_val_dual)/m),iters=z.iterations)
  cert['ok']=str(z.status) in ('Solved','AlmostSolved') and max(cert[k] for k in ['primal','dual','gap'])<=1e-7
  invalid=[k for k in ['primal','dual','gap'] if not np.isfinite(cert[k])]
  if invalid or not np.isfinite(x).all():
   cert.update(ok=False,nonfinite=invalid,finite_solution=bool(np.isfinite(x).all()))
   for k in invalid:cert[k]=None
  return x,cert
 if not len(bad):return dict(status='NA')
 proofs=[]
 for h in good:
  D=V[bad]-V[h]
  C=sp.vstack([sp.hstack([A,sp.csc_matrix((len(b),1))]),sp.hstack([-sp.csc_matrix(D),np.zeros((len(D),1)),np.ones((len(D),1))])],format='csc')
  x,rec=opt(C,np.r_[b,np.zeros(len(D))],np.r_[np.zeros(m+1),-1.],np.zeros(m+2),m+2)
  proofs.append(rec|dict(h=int(h),gamma=x[-1]/m,q=x[m]/m,observed=np.min(D@(x[:m]/m))) if np.isfinite(x).all() else rec|dict(h=int(h)))
 if not proofs or not all(p['ok'] for p in proofs):return dict(status='unresolved',proofs=proofs)
 z=max(proofs,key=lambda x:x['gamma']);D=V[bad]-V[z['h']]
 C=sp.vstack([A,sp.hstack([-sp.csc_matrix(D),np.zeros((len(D),1))])])
 x,cert=opt(C,np.r_[b,np.full(len(D),-m*(z['gamma']-1e-7))],np.zeros(m+1),np.r_[np.ones(m),0.],m+1)
 if not np.isfinite(x).all():return dict(status='qp_unresolved',proofs=proofs,secondary=cert,gamma=z['gamma'],h=z['h'])
 u=x[:m]/m
 return dict(status='verified' if cert['ok'] and np.min(D@u)>=z['gamma']-2e-7 else 'qp_unresolved',proofs=proofs,secondary=cert,gamma=z['gamma'],positive=z['gamma']>1e-6,h=z['h'],u=encode_mat(u),q=x[m]/m,achieved=np.min(D@u))
def certify(row,domains=DOMAINS):
 if row.get('empty'):return dict(empty=True)
 n=row['split'];allF=decode_mat(row['V']);V=allF[:n];E=np.array(row['E']);e=E[:n];m=V.shape[1]
 masks={'recovery':(np.where(e>=e.min()+.05)[0],np.where(e<=e.min()+.01)[0])}
 near=row['r']<=1
 if near:
  masks.update(cross=(np.where(e>1)[0],[0]),damage=(np.where(e>=e[0]+.05)[0],[0]),protect=(np.where((e>1)|(e>=e[0]+.05))[0],[0]))
 res={};gaps=[]
 for group,(bad,good) in masks.items():
  if not len(bad):res[group]=dict(na=True);continue
  uniform=V.mean(1);sol={'U':dict(gamma=uniform[bad].min()-uniform[good].min())}
  for name in domains:
   z=solve(V,name,bad,good)
   if 'u' in z:z.update(view(allF@decode_mat(z['u']),E,n))
   sol[name]=z
   if group!='recovery' and z.get('gamma',1)<=1e-6:
    allowed=np.setdiff1d(np.arange(n),bad)
    sol[name+'-allowed']=solve(V,name,bad,allowed) if len(allowed)>1 else dict(same_anchor=True)
  res[group]=sol
  for chain in [('U','09','05','01','Free'),('U','4V','Free')]:
   for lo,hi in zip(chain,chain[1:]):
    if lo in sol and hi in sol and sol[lo].get('gamma',-1e6)>sol[hi].get('gamma',1e6)+2e-7:gaps.append((group,lo,hi))
 if near and 'protect' in masks and len(masks['protect'][0]) and len(masks['recovery'][0]):
  P=V[masks['protect'][0]]-V[0]
  res['protected_ranking']={}
  for name in domains:
   if name.endswith('fixed') or name=='09':continue
   first=res['protect'][name]
   if first['status']=='verified':
    s=solve(V,name,*masks['recovery'],prior=(P,first['gamma']-1e-7))
    if 'u' in s:s.update(view(allF@decode_mat(s['u']),E,n))
    res['protected_ranking'][name]=s
 return dict(results=res,nesting_errors=gaps,m=m)
def certificates(a,paths):
 import clarabel
 bank=unpack(paths['bank']);assert bank['i']==a['i']
 rows=[]
 for row in bank['rows']:
  t=now();x=certify(row);rows.append(x|dict(j=row['j'],k=row['k'],r=row['r'],seconds=now()-t))
 return dict(rows=rows,solver=clarabel.__version__,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
