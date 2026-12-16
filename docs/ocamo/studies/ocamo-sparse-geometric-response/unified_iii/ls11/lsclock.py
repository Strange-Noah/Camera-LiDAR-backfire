"""LS-v1.1 single constant-truth event. Times in seconds. Never feed scores back to a worker."""
import numpy as np
from scipy.spatial.transform import Rotation
def angle(truth,t):
 return np.degrees((Rotation.from_rotvec(truth).inv()*Rotation.from_rotvec(t)).magnitude())
def fifo(rows,clock):
 d=-np.inf;out=[]
 for r in rows:
  a=r['arrival'];b=max(a,d);d=b+r['returned']
  delta={'legacy_internal':r['publication'],'return_proxy':r['returned'],'synchronous':r.get('available_at')}[clock]
  p=b+delta if r['fresh'] else None
  if p is not None:assert b<=p<=d
  out.append((b,p,d))
 return out
def check_commit(inc,solver,commit,available,done):
 if inc is None:assert available is None and commit is None and 0<=solver<=done
 else:assert 0<=inc<=solver<=commit<=available<=done
def event(start,end,step,initial,pairs,tol=1.,follow=5):
 m=[(t-start,e) for t,e in pairs if start<=t<end];h=end-start
 assert step>0 and h>0 and all(a[0]<b[0] for a,b in zip(m,m[1:]))
 assert all(np.isfinite(e) and 0<=e<=180 for e in [initial]+[r[1] for r in m])
 ts=np.array([0.]+[p for p,e in m]+[h]);es=np.array([initial]+[e for p,e in m]);dt=np.diff(ts)
 n=len(m);ok=es<=tol;count=0;confirm=[];last=-1
 for i,(p,e) in enumerate(m):
  if e>tol:last=i;count=0
  else:count+=1
  if count==5:confirm.append(i)
 c=confirm[0] if confirm else None
 after=n-c-1 if c is not None else None
 rise=[i for i in range(n) if c is not None and i>c and not ok[i+1]]
 eligible=bool(initial>tol);k=last+1
 enough=k+follow<n and h-m[k][0]+1e-10>=follow*step
 stable=bool(enough) if eligible else None
 start_good=not eligible
 gap=float(max(dt));sgap=float(max(dt[k+1:])) if stable else None
 cap=(m[k][0] if stable else h) if eligible else None
 tc=m[c][0] if confirm else None
 reason=('preserved' if ok.all() else 'breach') if start_good else ('stable' if stable else 'no_publish' if not n else 'never_inside' if not ok[1:].any() else 'rebound' if last==n-1 else 'tail_short')
 return dict(H=h,initial=initial,eligible=eligible,fresh=n,confirm=int(bool(confirm)),tc=tc,held=int(bool(confirm) and not rise),after=after,rises=len(rise),first_rise=m[rise[0]][0]-tc if rise else None,peak=float(max(es[c+1:])) if confirm else None,reconfirm=m[confirm[1]][0] if len(confirm)>1 else None,post_bad=float(dt[c+1:]@(~ok[c+1:])/(h-tc)) if confirm else None,stable=stable,entry=m[k][0] if stable else None,evidence=m[k+follow][0] if stable else None,cap=cap,normalized=cap/h if eligible else None,gap=gap,tail_gap=sgap,continuous=(bool(stable and sgap<=3*step) if eligible else None),reason=reason,preserved=bool(ok.all()) if start_good else None,active=bool(ok.all() and n>=5) if start_good else None,breach=next((p for p,e in m if e>tol),None) if start_good else None,maximum=float(max(es)),A=float(dt@es/h),good=float(dt@ok/h),E=float(es[-1]))
def score(rows,truth,clock):
 a=np.array([r['arrival'] for r in rows]);step=np.median(np.diff(a));end=a[-1]+step
 assert step>0 and np.all(np.diff(a)>0)
 if np.ndim(truth)==2:
  assert len(truth)==len(rows) and np.all(np.array(truth)==truth[0]);truth=truth[0]
 tl=fifo(rows,clock);errs=angle(truth,[rows[0]['before']]+[r['theta'] for r in rows])
 pairs=[(p,e) for (_,p,_),e in zip(tl,errs[1:]) if p is not None]
 out=event(a[0],end,step,errs[0],pairs)
 for label,tol,n in [('tail5',1,4),('tail11',1,10),('half',.5,5)]:
  x=event(a[0],end,step,errs[0],pairs,tol,n)
  out[label]=x['stable'];out[label+'_cap']=x['cap'];out[label+'_active']=x['active']
 valid=[(p,e) for p,e in pairs if p<end]
 tt=np.array([a[0]]+[p for p,e in valid]);ee=np.array([errs[0]]+[e for p,e in valid])
 right=np.r_[a[1:],end]
 out.update(last5=float(np.mean(ee[np.searchsorted(tt,right[-5:],side='left')-1])),coverage=len(valid)/len(rows),backlog=max(b-t for (b,p,d),t in zip(tl,a)),cross=sum(d>t for (_,_,d),t in zip(tl,right)),outside=len(pairs)-len(valid),changes=sum(r['motion']>0 and p is not None and p<end for r,(_,p,_) in zip(rows,tl)),wrong_activation=bool(out['maximum']>1) if errs[0]<=1 else None)
 return out
def tests():
 r=lambda a,t,p:dict(arrival=a,returned=t,publication=p,fresh=p is not None)
 y=fifo([r(0,.8,.01),r(.5,.1,.02)],'return_proxy')
 assert y[0][1]==.8 and y[1][1]==.9 and y[1][0]==.8
 assert fifo([r(0,.8,None)],'return_proxy')[0][1] is None
 try:check_commit(.01,.7,.75,.01,.8)
 except AssertionError:pass
 else:raise AssertionError('premature publication accepted')
 g=[(i,1.) for i in range(1,13)]
 def test(end=10,p=g[:5],initial=2):return event(0,end,1,initial,p)
 assert test()['held'] and test()['after']==0 and not test()['stable']
 assert test(7,g[:6])['entry']==1 and test(7,g[:6])['evidence']==6
 assert not test(6,g)['stable'] and not test(7,[(5+i/10,.1) for i in range(6)])['stable']
 assert not test(7,[(1,3)])['stable'] and test(7,[])['cap']==7
 assert not test(7,[],.4)['active'] and test(7,[],.4)['preserved']
 assert not test(7,[(1,1.01)],0)['preserved']
 assert test(13,g[:5]+[(6,3.)]+g[6:])['entry']==7
 assert event(6,13,1,2,g)['tc']==4 and event(0,6,1,2,g)['fresh']==5
 assert event(0,10,.8,2,[(i*.74,1.) for i in range(1,7)])['stable']
 assert event(0,9,1,2,[(2,.1)])['confirm']==0
 assert fifo([r(0,.1,None),r(.5,.1,0.)],'legacy_internal')[1][1]==.5
 return True
