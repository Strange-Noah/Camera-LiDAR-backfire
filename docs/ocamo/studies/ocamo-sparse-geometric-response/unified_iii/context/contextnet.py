from features import *
from torch import nn
from torch.nn import functional as F
from metrics import evaluate
SEED=20261127
def stats(h):
 if not len(h):return h.new_zeros(48)
 return torch.cat((h.mean(0),h.std(0,unbiased=False),h.amax(0)))
class Context(nn.Module):
 def __init__(self,base,history=False):
  super().__init__();self.base=base;self.history=history
  torch.manual_seed(SEED)
  self.mid=nn.Sequential(nn.Linear(7,16),nn.ReLU())
  self.out=nn.Linear(16,2)
  self.width=[0,48,48,2,3][base]+16*history
  if self.width:self.mod=nn.Linear(self.width,32)
 def forward(self,X,b,c,m,lag=False,previous=None):
  h=self.mid(torch.from_numpy(X));z=[];base=self.base
  if base==1:z=[stats(h).expand(len(h),-1)]
  if base==2:
   bins=torch.from_numpy(b)
   z=[torch.stack([stats(h[bins==j]) for j in range(12)])[bins]]
  if base in (3,4):z=[torch.from_numpy(c[:, :base-1])]
  if self.history:z.append(m.expand(len(h),-1))
  next_m=.8*m+.2*(h.mean(0).detach() if len(h) else m)
  origin=None
  if z:
   y=origin=torch.cat(z,1)
   if lag:
    y=torch.zeros_like(y) if previous is None or not len(previous) else previous[(torch.arange(len(y))*7919+17)%len(previous)]
   a,d=self.mod(y).chunk(2,1);h=F.relu(h*(1+torch.tanh(a))+d)
  return self.out(h),next_m,origin
def decode(record):
 net=Context(record['base'],record['history']);net.load_state_dict({k:torch.tensor(v) for k,v in record['weights'].items()})
 return net.eval()
def train(name,net,data,publish):
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
 rng=np.random.default_rng(SEED+1);best=np.inf;history=[];checks={}
 for epoch in range(1,5):
  start=now();tr=[];val=[];sd=[];grad=[]
  for i in [*rng.permutation(72).tolist(),*range(72,84)]:
   opt.zero_grad(set_to_none=True);total=0.;m=torch.zeros(16)
   with torch.set_grad_enabled(i<72):
    for X,b,c,r,n in data[i]:
     p,m,_=net(X,b,c,m);y=torch.from_numpy(r[:,None]<np.ceil(np.array([.025,.05])*n))
     active=y.any(0)&(~y).any(0)
     if not active.any():continue
     q=y[:,active].float();k=q.sum(0);a=p[:,active]
     L=.5*((F.softplus(-a)*q).sum(0)/k+(F.softplus(a)*(1-q)).sum(0)/(len(q)-k)).mean()
     assert torch.isfinite(L);total+=float(L.detach())/40
     if i<72:(L/40).backward()
     else:sd.append(float(p.mean(1).std(unbiased=False)))
    if i<72:
     grad.append(float(nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)));opt.step();tr.append(total)
    else:val.append(total)
  v=float(np.mean(val));history.append(dict(epoch=epoch,train=tr,held=val,sd=sd,grad=grad,seconds=now()-start))
  buf=io.BytesIO();torch.save(dict(epoch=epoch,model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),numpy_state=rng.bit_generator.state,base=net.base,history=net.history),buf)
  key=name+'_'+str(epoch);checks[key]=publish(key,buf.getvalue())
  if v<best:
   best=v;record=dict(name=name,epoch=epoch,base=net.base,history=net.history,width=net.width,parameters=sum(p.numel() for p in net.parameters()),weights={k:v.detach().tolist() for k,v in net.state_dict().items()})
   torch.testing.assert_close(net(X,b,c,m)[0],decode(record)(X,b,c,m)[0],rtol=0,atol=0)
 return record,history,checks
def support(f,t,norm,net,p,state,lag):
 start=now();s=descr(f,t,norm);X,b,c=physics(f,s) if net.base>=3 else (s['designed'][s['v'],:7].copy(),None,None)
 if net.base==2:b=np.minimum((s['u'][s['v']]/[f.size[0]/4,f.size[1]/3]).astype(int),[3,2])@np.array([1,4])
 with torch.no_grad():
  y,m,prev=net(X,b,c,*state[:1],lag,state[1]);score=y.mean(1).numpy().astype(float)
 v=np.flatnonzero(s['v']);k=len(v) if p==1 else math.ceil(p*len(f.ids))
 loc=np.arange(len(v)) if p==1 else top(f.ids[v],score,min(len(v),k),True)[0]
 loc=np.sort(loc);ix=v[loc];z=score[loc];uniform=not len(z) or np.std(z)<1e-8
 w=np.ones(len(ix)) if uniform else 1+.5*np.tanh((z-z.mean())/z.std())
 pts=f.x[ix]
 log=dict(K=k,V=len(v),N=len(f.ids),kept=len(ix),short=len(ix)<k,mass=float(w.sum()),neff=float(w.sum()**2/max(1e-30,w@w)),uniform=uniform,setup=now()-start)
 return (ix,w,s,pts,log),(m,prev if lag else None)
def inner(record,hold,norm):
 net=decode(record);stats=[]
 for i,frames in hold.items():
  truth=[x[-1] for x in frames]
  for p in (1.,.025,.05):
   a=cfg(record['name'],p,engine=2,pool='visible');state=(torch.zeros(16),None);t=np.zeros(3);trace=[]
   for j,(ids,x,K,edge,arr,_) in enumerate(frames):
    ts=now();f=NS(ids=ids,x=x,K=K,size=[1600,900],tree=cKDTree(edge))
    sup,state=support(f,t,norm,net,p,state,False);old=t;t,row=solve(f,t,sup,a,np.inf)
    row.update(j=j,theta=t,before=old,arrival=arr,fresh=row['pub'] is not None,publication=now()-ts,shift=0.,returned=now()-ts,motion=np.linalg.norm(t-old),cpu_total=row['cpu'],tree_ready=now()-ts,over=False,budget=None)
    trace.append(row)
   stats.append(evaluate(dict(i=i,truth=truth,cpu='train'),dict(a=a,trace=trace)))
 return stats
def quality(stats):
 return tuple(float(np.mean([row[k] for row in stats]))*sign for k,sign in [('held',-1),('confirm',-1),('mean',1),('final',1)])
def fit(job,paths,publish):
 st=now();data=[];hold={};norm={k:np.array(v) for k,v in json.loads(paths['norm'].read_bytes()).items()}
 for i in range(84):
  with paths['t'+str(i)].open('rb') as h:x,y=pickle.load(h)
  assert len(x)==40 and len(y)==40*(i>=72);data.append(x)
  if y:hold[i]=y
 r=dict(i=0,key=job['key'],checks={},cases=[],models={},curves={},scores={})
 for k in range(6):
  if k==5:r['spatial']=min(range(5),key=lambda j:quality(r['scores']['C'+str(j)]))
  name='C'+str(k);net=Context(k if k<5 else r['spatial'],k==5)
  model,curve,checks=train(name,net,data,publish);r['checks'].update(checks);r['models'][name]=model;r['curves'][name]=curve
  r['scores'][name]=inner(model,hold,norm)
 r['shortlist']={str(p):min(r['models'],key=lambda m:quality([a for a in r['scores'][m] if a['p']==p])) for p in (1.,.025,.05)}
 r['elapsed']=now()-st;return r
