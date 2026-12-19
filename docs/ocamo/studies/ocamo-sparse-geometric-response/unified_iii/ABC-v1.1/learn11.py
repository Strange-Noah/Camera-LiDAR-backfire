"""Offline labels and fitting. No evaluation frames in normalization or learning."""
from legal11 import *
import base64,zlib,io
def packarray(x):
 f=io.BytesIO();np.save(f,x,allow_pickle=False);return base64.b64encode(f.getvalue()).decode()
def unpackarray(s):return np.load(io.BytesIO(base64.b64decode(s)),allow_pickle=False)
def packstate(state):
 f=io.BytesIO();torch.save(state,f);return base64.b64encode(f.getvalue()).decode()
def readstate(s):return torch.load(io.BytesIO(base64.b64decode(s)),map_location='cpu',weights_only=True)
def model(d):
 m=net11(d['family']);m.load_state_dict(readstate(d['checkpoint'])['net'])
 return m.eval(),np.asarray(d['mean']),np.asarray(d['std'])
def error(t,q):return float(np.degrees(np.linalg.norm(rel(t,q))))
def labels(t,Q,star):
 d=rel(t,star);theta=np.linalg.norm(d);u=d/theta if theta else np.zeros(3)
 out=[]
 for q in Q:
  s=rel(t,q);l=np.linalg.norm(s);assert l>=1e-8
  proj=u@(s/l);a=2*np.arctan2(np.sin(theta/2)*proj,np.cos(theta/2))
  after=np.linalg.norm(rel(star,q));g=np.degrees(theta-after)
  assert abs(np.cos(after/2)-(np.cos(theta/2)*np.cos(l/2)+np.sin(theta/2)*np.sin(l/2)*proj))<1e-12
  if abs(g)>1e-9:assert (g>0)==(l<2*a)
  out.append([float(g>.01),g,np.degrees(a)])
 return np.array(out).reshape(-1,3)
def base_state(i,j,k,star):
 rng=np.random.default_rng(np.random.SeedSequence([20261218,i,j,k]))
 if not k:
  assert valid(star)
  return star,0.,0
 r=rng.uniform(*CFG['angles_deg'][k-1:k+1])
 for attempt in range(10000):
  v=rng.normal(size=3);t=plus(star,np.deg2rad(r)*v/np.linalg.norm(v))
  if valid(t):
   assert abs(error(t,star)-r)<1e-8
   return t,r,attempt
 raise ValueError('state outside rotation bounds')
def generate(i,frames,star,norm,nets):
 rows=[];ts=now()
 for j,f in enumerate(frames):
  planes=maps(f)
  for k in range(5):
   t,r,redraw=base_state(i,j,k,star)
   sup=current(f,t,nets['C2'],norm)
   req,win,ready,stop=search(f,t,sup,side=True)
   idx,x=vectorize(f,t,sup,req,ready);Q=[req[h][0] for h in idx]
   B=np.c_[x,labels(t,Q,star)]
   X,a,ix,p,n,nv=sample(f,t,planes)
   uv,good=project(R.from_rotvec(star).inv().apply(f.x[ix]),f.K,*f.size)
   move=np.zeros(len(ix));m=np.zeros(len(ix),bool)
   move[good]=np.sum(n[good]*(uv[good]-p[good]),axis=1)
   dist,ind=f.tree.query(uv[good],k=1)
   same=abs((planes[0][ind]*n[good]).sum(1))>=np.cos(np.pi/6)
   m[good]=(abs(move[good])<=64)&(dist<=3)&same
   C=np.c_[X,m,move];assert np.isfinite(C).all() and np.isfinite(B).all()
   rows.append(dict(j=j,k=k,t=t,r=r,redraw=redraw,requests=[v[:3] for v in req],stop=stop,indices=idx,
    B=packarray(B),C=packarray(C),nB=len(B),nC=len(C),positive=int(m.sum()),visible=nv,ids=packarray(f.ids[ix]),digest=idskey(f.ids[ix]),
    reasonB=None if len(B) else 'no distinct action',reasonC=None if len(C) else 'no valid normal'))
 return rows,now()-ts

def mine(rows,score,star):
 pool=[]
 valid=[j for j,q in enumerate(rows) if len(q.get('Q',[]))]
 for j in valid:
  q=rows[j];t=q['before'];Y=labels(t,q['Q'],star);idx=q['selected']
  e=error(t,star);a=error(q['theta'],star);gain=e-a
  flags=[a-e>.5 or (e<=1+1e-8<a),Y[:,1].max()>.1 and gain<=.01,
    idx is not None and expit(q['pred'][idx,0])>=.9 and gain<0,score['eligible'] and not score['stable'] and j in valid[-5:]]
  if any(flags):pool.append(dict(frame=j,rules=np.flatnonzero(flags)+1,X=packarray(np.c_[q['X'],Y])))
 return pool
def loadrows(p):
 with gzip.open(p) as fp:return json.load(fp)
def fit(fam,seed,paths,adapt=False):
 torch.manual_seed(seed);net=net11(fam)
 gen=np.random.default_rng(np.random.SeedSequence([seed,int(adapt)]))
 hardrng=np.random.default_rng(np.random.SeedSequence([seed,2]))
 width=42 if fam=='B' else 57;groups=[];counts=np.zeros((5,4),int)
 total=0;mu=np.zeros(width);m2=mu.copy()
 for i in range(72):
  d=loadrows(paths['b'+str(i)]);assert d['track']==i
  assert [(q['j'],q['k']) for q in d['rows']]==list(__import__('itertools').product(range(40),range(5)))
  for q in d['rows']:
   x=unpackarray(q[fam]);k=q['k']
   if k==0:groups.append([])
   if fam=='C':
    ids=unpackarray(q['ids']);assert len(x)==len(np.unique(ids))==len(ids) and idskey(ids)==q['digest']
   n=len(x);assert n==q['n'+fam] and np.isfinite(x).all()
   counts[k]+=[1,int(n>0),n,int(q['positive']) if fam=='C' else int(x[:,width].sum())]
   if n:
    a=x[:,:width];shift=a.mean(0)-mu;m2+=a.var(0)*n+shift**2*total*n/(total+n)
    total+=n;mu+=shift*n/total
   groups[-1].append(x.astype('f'))
 assert len(groups)==2880 and total>0
 std=np.maximum(1e-6,np.sqrt(m2/total));hard=[]
 if adapt:
  prior=loadrows(paths['prior'])['result'];assert prior['seed']==seed and prior['family']=='B'
  assert np.array_equal(mu,prior['mean']) and np.array_equal(std,prior['std'])
  net.load_state_dict(readstate(prior['checkpoint'])['net'])
  for i in range(72):
   d=loadrows(paths['h'+str(i)])
   assert d['track']==i and d['seed']==seed and len({a['frame'] for a in d['pool']})==len(d['pool'])
   hard.extend(unpackarray(a['X']).astype('f') for a in d['pool'])
  if not hard:return prior|dict(hard_size=0,adapted=False,reason='no trainable hard states')
 for x in (z for group in groups for z in group):
  x[:,:width]=np.clip((x[:,:width]-mu)/std,-8,8)
 for x in hard:x[:,:width]=np.clip((x[:,:width]-mu)/std,-8,8)
 lr,epochs,size,updates=CFG['adamw']['hard' if adapt else 'base'][:4]
 opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001)
 log=[];saved=[];net.train()
 for epoch in range(epochs):
  order=gen.permutation(2880)
  extra=[];vis=np.zeros(5,int)
  if adapt:
   while len(extra)<4800:extra.extend(hardrng.permutation(len(hard)).tolist())
   extra=extra[:4800];assert len(set(extra))==len(hard)
  for step in range(updates):
   batch=order[step*size:(step+1)*size]
   arrays=[];weights=[]
   def add(x,w):
    if not len(x):return
    arrays.append(x);weights.append(np.broadcast_to([w/len(x),w/max(1,x[:,width].sum())],(len(x),2)))
   for i in batch:
    for k,x in enumerate(groups[i]):
     vis[k]+=len(x);add(x,CFG['mass'][k]*(.75 if adapt else 1.)/size)
   if adapt:
    for h in extra[step*40:(step+1)*40]:add(hard[h],.25/40)
   opt.zero_grad(set_to_none=True);loss=0.;seen=0
   if arrays:
    data=torch.from_numpy(np.concatenate(arrays));weights_=torch.tensor(np.concatenate(weights),dtype=torch.float32)
    for x,w in zip(data.split(32768),weights_.split(32768)):
     y=net(x[:,:width]);v=x[:,width:];seen+=len(x)
     z=F.binary_cross_entropy_with_logits(y[:,0],v[:,0],reduction='none')
     if fam=='B':
      e=F.huber_loss(y[:,1:],v[:,1:],reduction='none')
      term=(w[:,0]*(z+e[:,0]+.5*e[:,1])).sum()
     else:
      e=F.huber_loss(16*y[:,0].tanh(),v[:,1]/4,reduction='none')
      term=(w[:,0]*F.binary_cross_entropy_with_logits(y[:,1],v[:,0],reduction='none')+w[:,1]*e*v[:,0]).sum()
     assert torch.isfinite(term);term.backward();loss+=term.item()
   assert seen==sum(map(len,arrays))
   grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
   opt.step();log.append([epoch,step,loss,float(grad),seen])
  assert np.array_equal(vis,counts[:,2]) and len(set(order.tolist()))==2880
  saved.append(packstate(dict(net=net.state_dict(),opt=opt.state_dict(),epoch=epoch,torch_rng=torch.get_rng_state(),gen=gen.bit_generator.state,hard_rng=hardrng.bit_generator.state,order=order.tolist(),extra=extra)))
 out=dict(seed=seed,family=fam,checkpoint=saved[-1],earlier=saved[:-1],mean=mu,std=std,counts=counts,history=log,hard_size=len(hard),adapted=adapt)
 probe=torch.zeros(3,width);assert torch.equal(net(probe),model(out)[0](probe))
 return out

