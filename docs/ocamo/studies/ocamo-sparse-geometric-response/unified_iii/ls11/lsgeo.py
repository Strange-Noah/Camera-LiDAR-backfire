"""Common C geometry. Keep the two historical implementations available as controls."""
from clocks import *
from lsclock import check_commit
import scipy
FIELDS=('edge_du_px','edge_dv_px','depth_m','gap_11_10_px','invalid','grad_u','grad_v')
def schema(norm):
 return hashid([FIELDS,'local camera right / designed7',[(k,np.asarray(norm[k]).tolist()) for k in sorted(norm)]])
def tree(xy,mode='train'):
 e=np.ascontiguousarray(xy,dtype=np.float64)
 return (KDTree if mode=='old' else cKDTree)(e,leafsize=10 if mode=='old' else 16,compact_nodes=True,balanced_tree=True,copy_data=False)
def neighbors(tr,u,stable=False):
 if tr.n<10:raise ValueError('insufficient edges')
 d,ix=tr.query(u,k=min(tr.n,11),eps=0.)
 if stable:
  for n in np.where((np.diff(d,axis=1)[:,0]==0)|((d[:,9]==d[:,10]) if tr.n>=11 else False))[0]:
   ids=np.asarray(tr.query_ball_point(u[n],np.nextafter(d[n,-1],np.inf)+1e-11,eps=0))
   xy=tr.data[ids];sq=((xy-u[n])**2).sum(1)
   take=np.lexsort((xy[:,0],xy[:,1],sq))[:d.shape[1]]
   ix[n]=ids[take];d[n]=np.sqrt(sq[take])
 if tr.n==10:
  d=np.c_[d,np.full(len(u),np.nan)];ix=np.c_[ix,np.full(len(u),-1)]
 return d,ix
def channels(f,t,norm,stable=False):
 x,u,v=visible(f,t);d,j=neighbors(f.tree,u[v],stable)
 r=u[v,None]-f.tree.data[j[:,:10]];h=np.exp(-d[:,:10]**2/162)
 gu=np.einsum('nm,nmi->ni',h,r)/81;J=jac(x[v],u[v],f.K)
 g=np.einsum('nij,ni->nj',J,gu)
 def z(x,k,l):return (x-norm[k][0,l])/norm[k][1,l]
 X=np.zeros((len(x),7),np.float32)
 X[v,:2]=z(r[:,0],'XS',slice(2));X[:,2]=z(x[:,2],'XV',0);X[:,4]=z((~v).astype(float),'XV',8)
 if f.tree.n>10:X[v,3]=z(d[:,10]-d[:,9],'XV',5)
 X[v,5:]=z(gu,'XS',slice(7,9))
 return dict(designed=X,j=j,d=d,r=r,h=h,gu=gu,g=g,J=J,x=x,u=u,v=v,missing_gap=f.tree.n==10)
def net_for(base,history=False,seed=20261127,record=None):
 with torch.random.fork_rng(devices=[]):
  m=Context(base,history)
  if record is not None:m.load_state_dict({k:torch.tensor(v) for k,v in record['weights'].items()})
  else:
   torch.manual_seed(seed)
   for mod in m.modules():
    if isinstance(mod,torch.nn.Linear):mod.reset_parameters()
  return m
def load_net(record,norm,seed=20261127):
 assert schema(norm)==record['schema']
 return net_for(record['base'],record['history'],seed,record).eval()
def init_id(net):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
def predict(f,s,net,state=None):
 x,b,c=physics(f,s);m=torch.zeros(16) if state is None else state
 with torch.no_grad():y,mem,ctx=net(x,b,c,m)
 assert torch.isfinite(y).all()
 return y.mean(1).numpy().astype(float),mem
def weightmap(score,name):
 if name=='W0' or not len(score):return np.ones(len(score)),False
 if not np.isfinite(score).all():raise ValueError('score')
 if np.std(score)<1e-8:return np.ones(len(score)),True
 z=(score-score.mean())/score.std()
 w={'W1-raw':lambda:1+.5*np.tanh(z),'W1':lambda:1+.5*np.tanh(z),'W2':lambda:1+.9*np.tanh(z),'W3':lambda:expit(z),'W4':lambda:expit(2*z),'W5':lambda:np.logaddexp(0,z),'W6':lambda:np.maximum(z,0)}[name]()
 if w.sum()<1e-12:return np.ones(len(score)),True
 return (w if name=='W1-raw' else w/w.mean()),False
def optimize(t,objective,mode):
 assert mode in ('F12','NAT');cap=12 if mode=='F12' else 500
 history=[];cache={};start=now();best=np.inf;theta=t.copy();inc=None
 def query(q):
  nonlocal theta,best,inc
  if len(history)>=cap:raise End
  assert np.max(np.abs(q))<=LIMIT+1e-12
  k=q.tobytes();hit=k in cache
  if not hit:cache[k]=objective(q)
  L,n=cache[k];assert np.isfinite(L)
  accept=L<best
  if accept:theta=q.copy();best=L;inc=now()-start
  history.append((q.tolist(),L,0 if hit else n,hit,accept,now()-start))
  return L
 try:
  result=pybobyqa.solve(query,t.copy(),bounds=(np.full(3,-LIMIT),np.full(3,LIMIT)),rhobeg=.05,rhoend=1e-6,maxfun=cap,do_logging=False)
  status=int(result.flag)
 except End:status='guard'
 if len(history)>=500:status='abnormal_500_guard'
 return theta,dict(status=status,incumbent_at=inc,solver_returned_at=now()-start,trials=history,physical=len(cache),calls=len(history))
def controls():
 from lsclock import tests
 assert tests()
 n=net_for(0);digest=init_id(n)
 assert digest==init_id(net_for(0)) and digest!=init_id(net_for(0,seed=20261128))
 xy=np.array([(x,y) for y in range(-10,11) for x in range(-10,11)],float);u=np.array([[.5,.5]])
 res={}
 for mode in ['old','train','stable']:
  d,j=neighbors(tree(xy,mode),u,mode=='stable')
  res[mode]=[j[0].tolist(),-np.exp(-d[0,:10]**2/162).sum(),(np.exp(-d[0,:10]**2/162)@(u-xy[j[0,:10]])/81).tolist()]
  if mode=='stable':
   assert np.array_equal(j[0],np.lexsort((xy[:,0],xy[:,1],((xy-u)**2).sum(1)))[:11])
 assert np.isnan(neighbors(tree(xy[:10]),u)[0][0,-1])
 try:neighbors(tree(xy[:9]),u)
 except ValueError:pass
 else:raise AssertionError
 def obj(t):return float(((t-[.133,.034,-.092])**2).sum()),1
 demo={k:optimize(np.zeros(3),obj,k)[1] for k in ('F12','NAT')}
 assert demo['F12']['calls']<=12<demo['NAT']['calls']<500
 return dict(scipy=scipy.__version__,knn=res,solver=demo,init=digest)
