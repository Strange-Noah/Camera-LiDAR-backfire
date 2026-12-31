"""Offline-only anchor experiments. Never imported by the decision rule."""
import warnings
from geometry import *
from scipy.optimize import OptimizeWarning
import diagnostic as old

_native=old.linprog
def constrain(*args,**kw):
    kw['options']=dict(kw.get('options',{}),threads=1)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message=r'Unrecognized options detected: .*threads.*')
        return _native(*args,**kw)
if os.environ.get('SCREEN_SOLVER','one')=='one':
    old.linprog=constrain
def probes(f,Z,vec,ix):
    h=f.h(Z,ix)
    delta=np.stack([h-f.matrix(Z*R.from_rotvec(s*vec),ix).T for s in [1,-1]])
    return h,delta
def strength_q(even,odd,cal):
    a,c=[np.repeat(cal[k],13)[:,None] for k in ('s_a','s_c')]
    return np.linalg.norm(np.vstack([odd/a,even/c]),axis=0)
def fit(f,Z,ix,cal,extra):
    t=perf_counter()
    h,d=probes(f,Z,cal['vectors'],ix)
    c,a=old.columns(d)
    rec,ws=old.solve(c,a,extra)
    rec.update(m=len(ix),elapsed=perf_counter()-t)
    return rec,ws,d,h,strength_q(c,a,cal)
def mass(x,ix):
    return float(x[ix].sum()/x.sum()) if x.sum()>0 else None
def top(ids,x):
    import hashlib
    tie=[hashlib.sha256(f'0:{i}'.encode()).hexdigest() for i in ids]
    return np.lexsort((tie,-x))[:int(np.ceil(.05*len(ids)))]
def evaluate(score,errors):
    j=winner(score)
    e=None if j is None else float(errors[j])
    return dict(winner=j,error=e,excess=None if j is None else e-float(errors.min()))

def study(f,G,t,bank,full,bad,refs,cal,tick):
    # Compare actual full-point results using exactly the same H for all reference centers.
    errors=dist(G,bank)
    n=len(f.ids)
    hG=f.h(G)
    ix=np.arange(n)
    truth={}
    out=[]
    cases=list(old.centers(G,bad))+[(k,Z,True) for k,Z in refs.items()]
    for label,Z,extra in cases:
        tick()
        if Z is None:
            out.append(dict(center=label,status='no_reference'))
            continue
        start=perf_counter()
        rec,ws,d,h,q=fit(f,Z,ix,cal,extra)
        rec.update(center=label,reference_error=float(dist(Z,G)),
                   equal_G_minus_Z=float((hG-h).mean()),nearest_Z=float(min(dist(Z,bank))),
                   q_mass=mass(q,top(f.ids,q)))
        _,held=probes(f,Z,old.outside(),ix)
        rec['equal_two_sided']=float(np.mean((held.mean(axis=2)>0).all(axis=0)))
        if label=='G':
            gheld=held
            qg=q
        for name,w in ws.items():
            res=rec['variants'][name]
            if label=='G':
                truth[name]=w
            sides=d@w/n
            c,a=old.columns(d)
            low=.5*old.RAD**2*(c@w/n)-old.RAD*abs(a@w/n)
            np.testing.assert_allclose(sides.min(axis=0),low,rtol=1e-7,atol=1e-10)
            val=evaluate(w@full,errors)
            j=val['winner']
            own=top(f.ids,q*w)
            res.update(held_pairs=64,held_positive_pairs=int(((held@w)>0).all(axis=0).sum()),
                       GT_held_positive_pairs=int(((gheld@w)>0).all(axis=0).sum()),
                       min_sides=low.reshape(3,13).min(axis=1).tolist(),G_minus_Z=float(w@(hG-h)/n),
                       selected_h=j,selected_error_deg=val['error'],excess=val['excess'],
                       selected_distance_Z=None if j is None else float(dist(Z,bank[j])),
                       mass=mass(q*w,own),weighted_mass_on_q=mass(q*w,top(f.ids,q)),
                       unweighted_mass_on_wq=mass(q,own))
            tr,flag=search(f,t,ix,w)
            win=winner(np.array([a for _,a in tr]))
            P=t if win is None else tr[win][0]
            res.update(local=dict(calls=len(tr),flag=flag,fresh=win is not None,
                       e_before=float(dist(t,G)),e_after=float(dist(P,G)),
                       z_before=float(dist(t,Z)),z_after=float(dist(P,Z))))
            if name not in truth:
                continue
            wg=truth[name]
            gtop=top(f.ids,wg*qg)
            res.update(rms_to_G=float(np.mean((w-wg)**2)**.5),
                overlap=float(len(np.intersect1d(gtop,own))/len(own)),cross={})
            for k,u in [('GG',wg*qg),('ZG',w*qg),('GZ',wg*q),('ZZ',w*q)]:
                support=top(f.ids,u)
                cols=full[support]
                res['cross'][k]=dict(tie=int((u==u[support[-1]]).sum()),
                    overlap=float(len(np.intersect1d(gtop,support))/len(gtop)),
                    equal=evaluate(cols.sum(axis=0),errors),
                    wG=evaluate(wg[support]@cols,errors),wZ=evaluate(w[support]@cols,errors))
        rec['wall_s']=perf_counter()-start
        out.append(rec)
    return out

def anchor_controls(f,G,ix,cuts,refs,now,past,test,errors,cal,tick):
    rows={}
    def once(k,subset,Z):
        tick()
        if Z is None or not len(subset):
            rows[k]=dict(status='unavailable')
            return None
        rec,ws,_,_,_=fit(f,Z,ix[subset],cal,False)
        rows[k]=rec
        w=ws.get('strict')
        rec['equal']=evaluate(test[subset].sum(axis=0),errors)
        if w is not None:
            rec['selected']=evaluate(w@test[subset],errors)
        return w
    merged={}
    for label,centers in [('self',refs),('cross',refs[::-1]),('group_G',[G,G])]:
        w=np.zeros(len(ix))
        good=True
        for k,c in enumerate(cuts):
            z=once(label+str(k),c,centers[k])
            if z is None:
                good=False
            else:
                w[c]=z
        merged[label]=evaluate(w@test,errors) if good else None
    for k,Z in [('current',now),('past',past),('full_G',G)]:
        once(k,np.arange(len(ix)),Z)
    return dict(rows=rows,merged=merged)
