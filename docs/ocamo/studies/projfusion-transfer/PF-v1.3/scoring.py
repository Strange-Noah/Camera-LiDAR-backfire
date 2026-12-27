"""Private offline scoring. Never feed results back to the trackers."""
import numpy as np
from online13 import inv,validate
def errors(X,T):
    X=np.asarray(X,dtype=np.float64);T=np.asarray(T,dtype=np.float64)
    if not validate(X) or not validate(T):raise ValueError('nonrigid')
    rot=X[:3,:3]@T[:3,:3].T
    angle=float(np.degrees(np.arccos(np.clip((np.trace(rot)-1)*.5,-1,1))))
    position=float(np.linalg.norm(inv(X)[:3,3]-inv(T)[:3,3])*100)
    return angle,position
def score_track(rows,T,expected_samples):
    if [r['token'] for r in rows]!=list(expected_samples) or len(rows)<5:
        raise ValueError('missing or unordered frames')
    if len(set(expected_samples))!=len(rows):raise ValueError('duplicate frame')
    initial,d0=errors(rows[0]['before'],T)
    if d0>1e-4:raise ValueError('initial translation')
    e=[]; d=[]; ok=[]
    previous=rows[0]['before']
    for r in rows:
        if r['status'] not in ('OK','NO_POINTS','INVALID_UPDATE'):raise ValueError('infrastructure failure')
        if not np.allclose(r['before'],previous,atol=1e-10,rtol=0):raise ValueError('state chain')
        if r['status']!='OK' and not np.array_equal(previous,r['after']):raise ValueError('invalid rollback')
        if not np.array_equal(r['frozen'],rows[0]['after']):raise ValueError('frozen drift')
        previous=r['after']
        a,p=errors(previous,T)
        e.append(a); d.append(p); ok.append(r['status']=='OK')
    e=np.array(e);d=np.array(d);hit=e<=1
    first=int(np.argmax(hit)) if np.any(hit) else None
    stable=bool(np.all(hit[-5:]))
    enter=int(np.nonzero(~hit)[0][-1]+2 if np.any(~hit) else 1) if stable else None
    return dict(e0=initial,e1=float(e[0]),eT=float(e[-1]),mean=float(e.mean()),max_e=float(e.max()),
        gain=float(initial-e[-1]),gain_vs_first=float(e[0]-e[-1]),mean_gain_vs_first=float(e[0]-e.mean()),
        first_frame=None if first is None else first+1,reexit=bool(first is not None and not np.all(hit[first:])),
        stable=stable,stable_from=enter,terminal=bool(hit[-1]),worse=bool(e[-1]>initial),
        any_damage=bool(np.any(~hit)),valid_tail=int(sum(ok[-5:])),valid_total=int(sum(ok)),
        early_lost=bool(hit[0] and not hit[-1]),late_recovery=bool(not hit[0] and hit[-1]),
        d1_cm=float(d[0]),dT_cm=float(d[-1]),max_cm=float(d.max()),mean_cm=float(d.mean()),
        first_valid=ok[0],coverage={str(i):bool(hit[i-1]) for i in (1,5,10,20) if i<=len(hit)})
