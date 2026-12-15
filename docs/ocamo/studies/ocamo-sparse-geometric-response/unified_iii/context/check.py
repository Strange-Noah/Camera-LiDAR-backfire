from contextnet import *
import motion
for i in range(5):
 for history in (False,True):
  net=Context(i,history)
  with torch.no_grad():
   for n in (0,1,33):
    s=np.random.default_rng(0)
    X=s.normal(size=(n,7)).astype('f');b=np.arange(n)%12;c=s.normal(size=(n,3)).astype('f')
    y,m,origin=net(X,b,c,torch.zeros(16));assert y.shape==(n,2) and torch.isfinite(y).all()
    z,_,_=net(X,b,c,m,True,origin);assert torch.isfinite(z).all()
f=NS(K=np.array([[810.,0,800],[0,810,450],[0,0,1]]),x=s.normal(size=(300,3))+[0.,0.,4.],size=[1600,900],tree=cKDTree(s.uniform(size=(1000,2))*[1600,900]),ids=np.arange(300))
norm={k:np.array([[0.]*15,[1.]*15]) for k in ('XS','XJ','XV')}
t=np.zeros(3);d=descr(f,t,norm);X,b,c=physics(f,d)
J=d['J'];g=d['g']/2;H=np.einsum('nij,nik,n->njk',J,J,d['h'].sum(1)/162)
for j in range(len(c)):
 outside=b!=b[j];M=H[outside].sum(0);M+=np.eye(3)*max(1e-8,1e-4*M.trace())
 delta=-np.linalg.solve(M,g[outside].sum(0));delta*=min(1,.05/max(1e-12,np.linalg.norm(delta)))
 assert np.allclose(c[j],[np.arcsinh(-g[j]@delta-.5*delta@H[j]@delta),0,np.log1p(np.linalg.solve(M,H[j]).trace())],atol=2e-6)
for i in range(5):
 for p in (.025,.05,1.):
  sup,state=support(f,t,norm,Context(i),p,(torch.zeros(16),None),False)
  assert len(sup[0])==min(len(X),math.ceil(300*p)) and np.all((sup[1]>=.5)&(sup[1]<=1.5))
  _,log=solve(f,t,sup,cfg('context',p,engine=2),np.inf)
  assert log['calls']<=12 and len(log['trials'])==log['calls']
print('context branch and empty/singleton checks; direct leave-region-out equality',len(c),'points; 15 bounded selection/solver pairs passed')
