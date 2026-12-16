"""LS-D independent parameter and point-model controls on locked Train banks."""
from lsbank import *
from torch.nn import functional as fun
def response_weights(s,kind):
 std=s.std(unbiased=False)
 if not torch.isfinite(s).all():raise ValueError('nonfinite logits')
 if std<1e-8:return torch.ones_like(s)+s*0,True
 z=(s-s.mean())/std
 w={'W1-raw':lambda:1+.5*torch.tanh(z),'W1':lambda:1+.5*torch.tanh(z),'W2':lambda:1+.9*torch.tanh(z),'W3':lambda:torch.sigmoid(z),'W4':lambda:torch.sigmoid(2*z),'W5':lambda:fun.softplus(z),'W6':lambda:z.relu()}[kind]()
 if w.sum()<1e-12:return torch.ones_like(s)+s*0,True
 return (w if kind=='W1-raw' else w/w.mean()),False
def terms(s,bank,kind):
 v,deg=response_weights(s,kind);u=v/v.sum();a=bank
 r=a.F@u;D=a.D@u
 lw=((u-a.u)*len(u)).square().mean()
 resp=(a.B@(u-a.u)/a.scale).square().mean()
 rank=(.01+(r[a.better]-r[a.worse])/a.scale).relu().mean() if len(a.better) else 0*r[0]
 safe=(.01+(r[0]-r[a.hurt])/a.scale).relu().mean() if len(a.hurt) else 0*r[0]
 return dict(hinge=(.01-D.min()/a.scale).relu(),direct=-D.min()/a.scale,weight=lw,response=resp,LT=lw+resp,LG=lw+resp+rank,LS=lw+resp+rank+safe),u,D.min(),deg
def tensor(x):return torch.tensor(x,dtype=torch.float64)
def materialize(b,z,domain):
 if b.get('empty'):return None
 n=b['split'];e=np.asarray(b['E'])[:n];near=b['r']<=1
 task='protect' if near else 'recovery';cert=z['results'][task].get(domain,{})
 if cert.get('status')!='verified':return None
 E=np.array(b['E']);v=decode_mat(b['V']);F=v[:n];B=F-F[0];m=F.shape[1]
 bad=np.where((e>1)|(e>=e[0]+.05))[0] if near else np.where(e>=e.min()+.05)[0]
 D=F[bad]-F[cert['h']];better,worse=np.where(e[:,None]+.05<=e[None,:])
 assert len(bad)
 return NS(u=tensor(decode_mat(cert['u'])),Q=cert['gamma'],F=tensor(F),B=tensor(B),D=tensor(D),X=tensor(decode_mat(b['X'])),m=m,scale=max(1e-6,np.max(abs(B).sum(1))/m),better=better,worse=worse,hurt=bad if near else [],extra=tensor(v[np.r_[0,n:len(E)]]),ee=E[np.r_[0,n:len(E)]],e=e,anchor=cert['h'],frozen=tensor(b['score']['C0']))
def reverse(u):
 from scipy.optimize import brentq
 x=u.numpy()
 if x.min()<=0:return dict(witness=False)
 lo=.5/x.min();hi=1.5/x.max()
 if lo>=hi:return dict(witness=False)
 def residual(c):return np.arctanh(np.clip(2*(c*x-1),-1+1e-15,1-1e-15)).mean()
 if residual(lo)*residual(hi)>0:return dict(witness=False)
 c=brentq(residual,lo,hi)
 zz=2*(c*x-1)
 if np.any(abs(zz)>=1):return dict(witness=False)
 z=np.arctanh(zz);w=weightmap(z,'W1-raw')[0];err=np.max(abs(w/w.sum()-x))
 return dict(witness=bool(abs(z.std()-1)<=1e-7 and err<=1e-7),std=z.std(),mean=z.mean(),maximum=err)
def diagnose(row,level,kind,seed,start,objective,lr,nsteps):
 torch.manual_seed(seed)
 if level==2:
  s0={'random':torch.randn(row.m,dtype=torch.float64),'frozen':row.frozen,'teacher':row.u.argsort().argsort().double()/row.m+.001*torch.randn_like(row.u)}[start]
  param=nn.Parameter(s0.clone());parameters=[param];forward=lambda:param
 else:
  net=nn.Sequential(nn.Linear(7,16),nn.ReLU(),nn.Linear(16,2)).double()
  parameters=list(net.parameters());forward=lambda:net(row.X).mean(1)
 opt=(torch.optim.Adam if level==2 else torch.optim.AdamW)(parameters,lr=lr,weight_decay=0)
 trace=[];best=-np.inf
 for step in range(nsteps+1):
  opt.zero_grad(set_to_none=True);s=forward();parts,u,g,deg=terms(s,row,kind)
  obj=parts['direct' if objective=='hinge' and step>=300 else objective];obj.backward()
  grad=nn.utils.clip_grad_norm_(parameters,float('inf'),error_if_nonfinite=True)
  with torch.no_grad():
   if float(g)>best:best=float(g);witness=encode_mat(s.numpy())
   if step in (0,10,30,100,300,1000) or step==nsteps:
    w=u.numpy();e=row.e;loss=row.F.numpy()@w;extra=row.extra.numpy()@w
    trace.append(dict(step=step,grad=float(grad),margin=float(g),depth=float(s.std(unbiased=False)),effective=1/(w@w),zero_fraction=np.mean(w==0),degenerate=deg,saturation=float(((s-s.mean()).abs()>3*s.std(unbiased=False)).double().mean()),regret=e[loss.argmin()]-min(e),escape=bool(e[0]<=1<e[loss.argmin()]),independent_regret=row.ee[extra.argmin()]-min(row.ee),loss={k:float(v) for k,v in parts.items()}))
  if step==300 and level==2 and best>1e-6 and best>=.8*row.Q and objective=='hinge':break
  if step<nsteps:opt.step()
 return dict(level=level,kind=kind,start=start,objective=objective,lr=lr,seed=seed,trace=trace,witness=witness,best=best)
def execute(a,paths):
 with threadpool_limits(limits=1):
  b=unpack(paths['bank']);z=unpack(paths['cert'])
  assert b['i']==z['i']==a['i']<72
  sm=unpack(paths['mapping']);domain=unpack(paths['domain'])
  assert not domain['resolve_first'] and sm['holdout_only']
  rows=[];certs={(q['j'],q['k']):q for q in z['rows']}
  for r in b['rows']:
   if r['j'] or r['k'] not in [0,7,25]:continue
   for name in domain['selected'].split('+'):
    row=materialize(r,certs[0,r['k']],name)
    log=dict(k=r['k'],domain=name,r=r['r'],tests=[])
    rows.append(log)
    if row is None:log['missing']='uncertified or no supervision';continue
    log.update(Q=row.Q,anchor=row.anchor,inverse=reverse(row.u),m=row.m)
    for mapping in dict.fromkeys(['W1-raw',sm['selected']]):
     for level in [2,3]:
      for objective in ['hinge','LT','LS','weight','response']:
       for start in (['random','frozen','teacher'] if level==2 else ['network']):
        run=diagnose(row,level,mapping,20261127,start,objective,.03 if level==2 else .001,1000)
        log['tests'].append(run)
        if level==2 and row.Q>1e-6 and run['best']<.8*row.Q:
         log['tests'].append(diagnose(row,level,mapping,20261127,start,objective,.01,1000))
  return dict(rows=rows,scope='L2-L3 diagnostic only')
