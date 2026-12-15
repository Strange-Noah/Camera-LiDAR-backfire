"""Train-only point, ordinal and pair objectives. No validation input."""
import torch, numpy as np, math, io, time, pickle
from torch import nn
from torch.nn import functional as F
from core import cols,top
RATIOS=[.0125,.025,.05,.1]
class FixedMass(torch.autograd.Function):
 @staticmethod
 def forward(ctx,s,k,temp):
  if k<=0 or k>=len(s):
   m=torch.full_like(s,float(k>0))
  else:
   l,h=s.min().item()-50*temp,s.max().item()+50*temp
   for _ in range(42):
    t=(l+h)/2
    if ((s-t)/temp).sigmoid().sum().item()>k:l=t
    else:h=t
   m=((s-(l+h)/2)/temp).sigmoid()
  ctx.save_for_backward(m*(1-m)/temp)
  return m
 @staticmethod
 def backward(ctx,grad):
  (v,)=ctx.saved_tensors
  return v*(grad-(v*grad).sum()/v.sum().clamp_min(1e-12)),None,None
class Net(nn.Module):
 def __init__(self,name,seed):
  super().__init__();self.name=name
  self.ordered=name in ('D2','D3','D4')
  torch.manual_seed(seed);w=len(cols(name));h=1 if self.ordered else 4 if name=='D1' else 2
  self.mid=nn.Sequential(nn.Linear(w,16),nn.ReLU())
  self.out=nn.Linear(16,h)
  if name in ('D2','D3'):self.sep=nn.Parameter(torch.zeros(3))
  if name=='D4':self.out.bias.requires_grad_(False)
 def forward(self,x):
  r=self.out(self.mid(x))
  if hasattr(self,'sep'):
   levels=torch.cat([self.sep.new_zeros(1),F.softplus(self.sep).cumsum(0)])
   return r+levels-levels.mean()
  return r
 def deploy(self,x):
  y=self(x)
  if self.name=='D4':return y.expand(-1,2)
  if self.ordered:return y.mean(1,keepdim=True).expand(-1,2)
  return y[:,1:3] if self.name=='D1' else y
def pairs(E):
 a,b=np.nonzero(E[:,None]+.01<E[None,:])
 return torch.from_numpy(a),torch.from_numpy(b)
def hinge(L,w,p):
 a,b=p;l=L@w/max(1.,float(w.sum().detach()))
 if not len(a):return l.sum()*0
 return (.01+l[a]-l[b]).relu().mean()
def frame(net,item,diag=False,head=None):
 ids,X,legacy,roll,v,rank,B,E,theta,vr=item
 name=net.name;n=len(ids)
 pool=np.flatnonzero(v) if name.startswith('visible') or head is not None else np.arange(n)
 if not len(pool):return None,{'empty':1}
 X=legacy if name=='legacy' else roll if name=='rolling' else X[:,cols(name)]
 x=torch.tensor(X[pool],dtype=torch.float32)
 pred=net(x);z=pred[:,0] if name=='D4' else pred.mean(1)
 rr=np.empty(n,int);rr[rank]=np.arange(n)
 rank0=rr[pool]
 if name=='visibleFill':rank0=np.argsort(np.argsort(rank0))
 ratios=RATIOS if pred.shape[1]==4 else RATIOS[1:3]
 y=torch.from_numpy(rank0[:,None]<np.ceil(np.array(ratios)*n))
 active=(y.any(0)&(~y).any(0))
 l=pred.sum()*0
 if name!='D4' and head is None and active.any():
  p=pred[:,active];q=y[:,active].float();k=q.sum(0)
  l=.5*((F.softplus(-p)*q).sum(0)/k+(F.softplus(p)*(1-q)).sum(0)/(len(q)-k)).mean()
 info=dict(inactive=int((~active).sum()),sd=float(z.detach().std(unbiased=False)))
 if name in ('D3','D4') or head is not None or diag:
  L=torch.tensor(B[:,pool]);ab=pairs(E);cost=[]
  for col,r in enumerate((.025,.05)):
   score=z if net.ordered else pred[:,col+int(name=='D1')]
   k=min(math.ceil(r*n),len(x))
   if head is not None:
    chosen=top(ids[pool],score.detach().numpy(),k,True)[0]
    h=head(net.mid(x[chosen]).detach()).flatten()
    t=torch.tanh((h-h.mean())/h.std(unbiased=False).clamp_min(1e-8));b=t-t.mean()
    w=1+.5*b/b.abs().max().clamp_min(1)
    cost.append(hinge(L[:,chosen],w,ab))
   else:
    m=FixedMass.apply(score,k,1.)
    val=hinge(L,m,ab);cost.append(val)
    if diag:
     ix=top(ids[pool],score.detach().numpy(),k,True)[0]
     hard=hinge(L[:,ix],torch.ones(k),ab)
     info[str(r)]=[float(val.detach()),float(hard),float(m.detach().sum()-k),float(((m>.45)&(m<.55)).float().mean()),float((m*(1-m)<1e-7).float().mean())]
  if head is not None or name in ('D3','D4'):l=l+torch.stack(cost).mean()
 return l,info
def train(data,name,seed,save,gate=None):
 net=Net(name,seed)
 if gate is not None:
  net.load_state_dict(gate);net.requires_grad_(False);head=nn.Linear(16,1)
 else:head=None
 active=net if head is None else head
 opt=torch.optim.AdamW(active.parameters(),lr=.001,weight_decay=.01)
 rng=np.random.default_rng(seed+1);best=np.inf;history=[]
 for epoch in range(4):
  train_loss=[];dev=[];info=[];t0=time.monotonic();grad=[]
  for i in [*rng.permutation(72).tolist(),*range(72,84)]:
   opt.zero_grad(set_to_none=True);total=0.
   with torch.set_grad_enabled(i<72):
    for j,item in enumerate(data[i]):
     v,stat=frame(net,item,i>=72,head)
     if v is None:continue
     if not torch.isfinite(v):raise ArithmeticError('bad objective')
     total+=v.detach().item()/40
     if i<72:(v/40).backward()
     else:info.append(stat)
    if i<72:
     grad.append(float(nn.utils.clip_grad_norm_(active.parameters(),float('inf'),error_if_nonfinite=True)))
     opt.step();train_loss.append(total)
    else:dev.append(total)
  history.append(dict(epoch=epoch+1,train=train_loss,holdout=dev,stats=info,grad=grad,seconds=time.monotonic()-t0))
  if np.mean(dev)<best:
   best=np.mean(dev);chosen={k:v.detach().clone() for k,v in active.state_dict().items()};which=epoch+1
  buf=io.BytesIO()
  torch.save(dict(epoch=epoch+1,seed=seed,state=active.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),rng=rng.bit_generator.state,history=history,best=chosen,which=which),buf)
  save(epoch+1,buf.getvalue())
 return chosen,which,history
