"""Causal closed loops. Separate post-hoc judge, per-arm state and history."""
from geometry import *
from data import rawframe
import lsclock
from plan import BUDGET,ARMS,COLD,N,AXES

def initial(G,event):
    if event=='original':
        return R.identity()
    k=AXES.index(event[-2:])
    r=float(event[:-2])
    t=G*R.from_rotvec(np.eye(3)[k//2]*(1 if k%2==0 else -1)*r,degrees=True)
    insist(np.max(abs(t.as_rotvec()))<=LIMIT and abs(dist(G,t)-r)<1e-8,'start')
    return t
def rollout(data,t,arm,seeds,clock,tick):
    rows=[];hist=[]
    for j,obs in enumerate(data):
        tick()
        a=perf_counter()
        end=a+BUDGET if clock else np.inf
        f=Frame(*rawframe(obs),verify=False) if clock else obs
        b=perf_counter()
        n0,p0=f.calls,f.points
        if b>=end-.01:
            z,h,log=None,None,dict(reason='frontend_deadline',calls=0)
        else:
            z,h,log=step(f,t,arm,hist,seeds[j],end-.01)
        if z is not None:
            insist(np.isfinite(z.as_rotvec()).all() and np.max(abs(z.as_rotvec()))<=LIMIT+1e-12,'invalid action')
        hist2=(hist+[h if z is not None else None])[-5:]
        kind='NO_RESULT' if z is None else 'MOVE' if dist(z,t)>1e-8 else 'KEEP'
        updated=z if kind=='MOVE' else t
        pose=updated.as_rotvec().tolist()
        ready=perf_counter()
        if ready>=end:
            kind='NO_RESULT'; updated=t;pose=t.as_rotvec().tolist()
            hist2[-1]=None
            log['reason']='deadline'
        hist=hist2
        t=updated
        log.update(frame=j,kind=kind,pose=pose,front_s=b-a,available=None if kind=='NO_RESULT' else ready-a,
                   requests=f.calls-n0,points=f.points-p0)
        rows.append(log)
        log['done']=perf_counter()-a
    return rows
def judge(rows,t0,G,times,clock):
    insist(len(rows)==len(times)==N and times[0]==0 and np.diff(times).min()>0,'judge population')
    dt=float(np.median(np.diff(times))); H=times[-1]+dt
    def boundary(e):
        return 1. if abs(e-1)<=1e-8 else float(e)
    pairs=[];cursor=0.;t=t0
    moves=bad=breaches=0
    for i,row in enumerate(rows):
        arrival=times[i]
        b=max(arrival,cursor)
        cursor=b+row['done']
        fresh=row['kind']!='NO_RESULT'
        q=R.from_rotvec(row['pose'])
        p=(b+row['available'] if clock else arrival) if fresh else None
        if not fresh:
            insist(dist(t,q)<1e-8 and row['available'] is None,'late write')
        else:
            insist(0<=row['available']<=row['done'] and (not clock or row['available']<=BUDGET),'deadline')
        e0=float(dist(t,G));e=float(dist(q,G))
        row.update(arrival=arrival,queue=b-arrival,delivery=p,before_error=e0,error=e)
        if fresh and p<H:
            pairs.append((p,e))
            if row['kind']=='MOVE':
                moves+=1;bad+=int(e-e0>.05)
            breaches+=int(boundary(e0)<=1<boundary(e))
        t=q
    init=float(dist(t0,G))
    out=lsclock.event(0,H,dt,boundary(init),[(p,boundary(e)) for p,e in pairs])
    out.update(initial=init,E=pairs[-1][1] if pairs else init,moves=moves,harm=bad,exits=breaches,
               no_result=sum(a['kind']=='NO_RESULT' for a in rows),
               over=sum(a['done']>BUDGET for a in rows) if clock else None,
               elapsed_sum=sum(a['done'] for a in rows),p95=float(np.percentile([a['done'] for a in rows],95)))
    return out
def closed(data,t,G,times,i,event,tick,clock=False):
    seeds=[[20261219,1,i,j,event] for j in range(N)]
    order=COLD if clock else ARMS
    if clock and i%2:
        order=order[::-1]
    result={}
    for a in order:
        trace=rollout(data,t,a,seeds,clock,tick)
        result[a]=dict(trace=trace,metrics=judge(trace,t,G,times,clock))
    return result
