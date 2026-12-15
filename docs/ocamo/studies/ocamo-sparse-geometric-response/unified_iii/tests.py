from learn import *
from core import order,top
for n in [0,1,3,51,2048]:
 ids=np.arange(n)*10000000001
 for seed in (0,1213,20261130):
  for s in (np.zeros(n),np.arange(n)%4,np.random.default_rng(seed).random(n)):
   for k in sorted({0,n,min(n,1),n//3}):
    ix,count=top(ids,s,k,True,seed)
    assert np.array_equal(np.sort(ix),np.sort(order(ids,s,seed)[:k]))
for ids,s in [(np.array([1,1]),np.ones(2)),(np.arange(2),np.array([1,np.nan]))]:
 try:top(ids,s,1,True)
 except ValueError:pass
 else:raise AssertionError
x=torch.linspace(-3,2,9,dtype=torch.double,requires_grad=True)
for k in (0,3,9):assert torch.autograd.gradcheck(lambda z:FixedMass.apply(z,k,1.),(x,),eps=1.e-5)
print('passed top-k and implicit derivative')
rng=np.random.default_rng(1213);n=99
sample=(np.arange(n),rng.normal(size=(n,10)),rng.normal(size=(n,7)),rng.normal(size=(n,7)),np.arange(n)%2==0,rng.permutation(n),rng.normal(size=(20,n)).astype('f'),rng.random(20),rng.normal(size=(20,3)),np.arange(n)%2==1)
for name in ('F1','F2','F3','F4','legacy','D1','D2','D3','D4','visibleIntersect','visibleFill','rolling'):
 net=Net(name,42);l,t=frame(net,sample,True)
 l.backward();assert all(torch.isfinite(w.grad).all() for w in net.parameters() if w.requires_grad)
head=nn.Linear(16,1);l,t=frame(Net('D3',42),sample,False,head);l.backward();assert torch.isfinite(head.weight.grad).all()
print('objective finite-gradient checks passed')
