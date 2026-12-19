"""Offline adjudication. No result feeds back to the online policy."""
from learn11 import *
import lsclock
def boundary(v):return 1. if abs(v-1.)<=1e-8 else v
def rate(n,d):return n/d if d else None
def start_pose(star,e):
 if e==0:return np.zeros(3)
 if e==1:t=star.copy()
 else:
  axis=np.eye(3)[((e-2)%6)//2]*(-1 if e%2 else 1);r=.5 if e<8 else 5.
  t=plus(star,np.deg2rad(r)*axis);assert abs(error(t,star)-r)<1e-8
 if not valid(t):raise ValueError('initial out of bounds')
 return t
def judge(rows,t,star,times,full):
 dt=np.median(np.diff(times));H=times[-1]+dt;assert len(times)==40 and times[0]==0 and dt>0
 init=error(t,star);pairs=[];cursor=0.;n=bad=breach=eligible=0;gain=[];conf=[]
 if rows:assert len(rows)==40
 for j,row in enumerate(rows):
  assert np.array_equal(row['before'],t)
  b=max(cursor,times[j]);cursor=b+row['done']
  fresh=row['available'] is not None
  arrival=times[j];p=(b+row['available'] if full else arrival) if fresh else None
  assert not fresh or (row['available']<=row['done'] and row['kind']!='NO_RESULT')
  row.update(arrival=arrival,begin=b,finish=cursor,delivery=p,queue=b-arrival,latency=p-arrival if fresh else None)
  e0=error(t,star);q=row['theta'];e1=error(q,star);row.update(e_before=e0,e_after=e1)
  if fresh and p<H:
   pairs.append((p,e1))
   eligible+=int(boundary(e0)<=1);breach+=int(boundary(e0)<=1<boundary(e1))
   if row['kind']=='MOVE':
    n+=1;bad+=int(e1-e0>.05);gain.append(e0-e1)
   if 'indices' in row:
    for idx,y in zip(row['indices'],row['pred']):
     if y[0]>=0:conf.append(e0-error(row['requests'][idx][0],star)>.01)
  elif not fresh:assert np.array_equal(t,q)
  t=q
 s=lsclock.event(0,H,dt,boundary(init),[(p,boundary(e)) for p,e in pairs])
 length=np.diff([0]+[p for p,_ in pairs]+[H]);es=[init]+[e for _,e in pairs]
 s.update(A=float(length@es/H),E=es[-1],maximum=max(es),initial=init,moves=n,harm=bad,risk=rate(bad,n),risk_per_frame=rate(bad,len(rows)),inside=eligible,exits=breach,exit_rate=rate(breach,eligible),gain=rate(sum(gain),n),precision=rate(sum(conf),len(conf)),fresh_rate=rate(len(pairs),len(rows)),move_rate=rate(n,len(rows)),keep=sum(q['kind']=='KEEP' for q in rows),missing=sum(q['kind']=='NO_RESULT' for q in rows),over=sum(q['over'] for q in rows) if full and rows else None)
 if not rows:s.update(active=None,coverage=None)
 return s
def controls(frames,nets,norm,star):
 assert lsclock.tests() and boundary(1+1e-9)==1
 t=np.zeros(3);v=np.array([.002,0.,0.]);Z=np.zeros(3)
 assert np.allclose(rel(v,plus(v,v)),v) and not valid(np.ones(3))
 for truth in [Z,v]:
  y=labels(Z,[v,-v,np.roll(v,1)],truth)
  assert np.allclose(y[:,2],np.degrees([truth[0],-truth[0],0]))
 for f in frames[:2]:
  x,u,m=visible(f,t);x=x[m][:40];J=jac(x,u[m][:40],f.K)
  uv=lambda d:project(R.from_rotvec(d).inv().apply(x),f.K,*f.size)[0]
  FD=np.stack([(uv(d)-uv(-d))/2e-7 for d in np.eye(3)*1e-7],axis=2)
  assert np.allclose(FD,J,atol=1e-4,rtol=1e-6)
 rng=np.random.default_rng(20261218);a=rng.normal(size=(40,3));c=np.ones(len(a));d=a@v
 u,_=equation(a,c,d);assert np.allclose(u,equation(-a,c,-d)[0]) and u@v>0 and np.linalg.norm(v-u)<np.linalg.norm(v)
 assert equation(a,c*0,d)[0] is None and choose(t,[],[],False)[0] is None
 result=[]
 for f in frames[:2]:
  sup=current(f,t,nets['C2'],norm)
  old,log=solve(f,t,sup,dict(solver='O0',engine=2),np.inf)
  rows,w,ready,stop=search(f,t,sup,side=True)
  assert len(rows)==len(log['trials'])==12
  dq=max(np.max(abs(x[0]-y[1])) for x,y in zip(rows,log['trials']))
  dl=max(abs(x[1]-y[2]) for x,y in zip(rows,log['trials']))
  assert dl==dq==0 and np.array_equal(rows[w][0],old)
  result.append(dict(n=len(rows),winner=w,loss_diff=dl,coord_diff=dq))
 for k in ('C2-A3','C0-A2'):
  z=rollout(frames[:2],t,k,nets,norm,None)
  assert all(r['calls']<=12 for r in z)
  assert np.array_equal(z[0]['theta'],rollout(frames[:1],t,k,nets,norm,None)[0]['theta'])
 assert search(f,t,sup,until=0)[0]==[]
 assert evolve(.05,None,None)==(.025,None)
 assert equation(a,c*0,d)[0] is None
 assert np.array_equal(choose(Z,[v],np.array([[-1.,0.,0.]]),False)[1],Z)
 # Exercise actual admission and non-publication on a simulated late return.
 original=rollout.__globals__['now'];front0=rollout.__globals__['front']
 try:
  import copy
  q=copy.copy(f);q.pose=np.eye(4);q.pts=q.x
  rollout.__globals__['front']=lambda obs,end:(q,0.,0.)
  it=iter([0.,0.,0.,0.,0.,0.,0.,.2,.2,.2,.2,.2])
  rollout.__globals__['now']=lambda:next(it,.2)
  test=rollout([None],t,'C2-A0',nets,norm,None,full=True)[0]
  assert test['kind']=='NO_RESULT' and np.array_equal(test['theta'],t)
 finally:rollout.__globals__['now']=original;rollout.__globals__['front']=front0
 return result

