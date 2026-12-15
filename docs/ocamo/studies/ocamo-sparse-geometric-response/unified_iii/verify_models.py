from architecture import *
from learn import *
from core import *
from run import replay,NS
def check():
 rng=np.random.default_rng(7);ids=np.arange(231);f=NS(x=np.c_[rng.normal(0,.12,(231,2)),np.ones(231)],ids=ids,K=np.array([[400,0,300],[0,400,150],[0,0,1.]]),edge=rng.uniform(0,300,(400,2)),size=[600,300],time=0.)
 norm={k:np.vstack([np.zeros(n),np.ones(n)]) for k,n in [('XS',14),('XJ',15),('XV',15)]}
 nets={(n,s):Net(n,s) for s in range(20261127,20261130) for n in ['F1','F2','F3','F4','legacy','D1','D2','D3','D4','visibleIntersect','visibleFill','rolling']}
 nets['aux']=nn.Linear(16,1)
 for m in ['dense','geom','head']:nets[m,20261127]=nets['D3',20261127]
 for c in list(diagnostics())+suite('D3',20,3)+suite('D3',20,2):
  x=replay([f],c,nets,norm)[0]
  assert (c['clock']!='calls' or x['calls']<=12) and np.isfinite(x['theta']).all()
 print('API shapes and replay passed')
if __name__=='__main__':check()
