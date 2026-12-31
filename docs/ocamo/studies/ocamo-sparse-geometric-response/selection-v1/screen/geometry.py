"""Blind geometric kernels. No access to truth, event type or solver labels."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLAS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[key]='1'
import sys
from time import perf_counter
from plan import ROOT,BASE,PILOT,UP,insist,sha
def add_file(name,path,digest):
    path=path if path.exists() else BASE/name
    insist(sha(path.read_bytes())==digest,'source mismatch '+name)
    sys.path.insert(0,str(path.parent))
add_file('original.py',UP/'unified_iii/original.py','16e9b2f75ec883b3d597229d9209bbcc8d1ad6d831a22d94b6b7e77eea56524b')
add_file('lsclock.py',UP/'unified_iii/ls11/lsclock.py','b7f590b046dd1737d03cff271162fbe4bd619de392b25f2e58b68298c57e16f0')
add_file('check_design.py',BASE/'check_design.py','2f21b78b5914c1ba87412be77c978053b6098a7f64087de05d2cb516be624763')
add_file('inputs.py',PILOT/'inputs.py','2d6bd0fb454cbcfb9fd9e5b652f69c511b57494374a80f39db0ff99361ae7974')
add_file('diagnostic.py',PILOT/'diagnostic.py','3f9a16466d4804971f2ee18fd05c3ea574949159372f4eb957441ac47ba67f7f')
sys.path.insert(0,str(ROOT))
import cv2
cv2.setNumThreads(1)
import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation as R
from scipy.stats import rankdata
import pybobyqa
import original
from check_design import scores,generate,medoid
LIMIT=np.deg2rad(18.)
D,H=[R.from_rotvec(np.vstack(generate(s)),degrees=True) for s in (.5,0)]
B=np.vstack([np.zeros(3),np.eye(3)*np.deg2rad(.5),-np.eye(3)*np.deg2rad(.5),
             np.eye(3)*.05,-np.eye(3)*.05])
def dist(a,b):
    return np.degrees((a.inv()*b).magnitude())
def bounds(t,bank):
    r=t*bank
    valid=np.all(abs(r.as_rotvec())<=LIMIT,axis=1)
    return r[valid],np.flatnonzero(valid)
def winner(x):
    if x is None or len(x)<2 or np.ptp(x)==0:
        return None
    insist(np.isfinite(x).all(),'nonfinite score')
    return int(x.argmax())
def pick(x,ids):
    if not len(x) or not np.any(x>0):
        return None
    w=np.zeros(len(x))
    w[np.lexsort((ids,-x))[:int(np.ceil(.05*len(x)))]]=1.
    return w
def random_mask(n,seed):
    w=np.zeros(n)
    w[np.random.default_rng(np.random.SeedSequence(seed)).permutation(n)[:int(np.ceil(.05*n))]]=1.
    return w

class Frame:
    def __init__(self,xyz,T,K,edge,ids,verify=True):
        self.x=(xyz-T[:3,3])@T[:3,:3]
        self.ids=np.asarray(ids)
        self.K=K
        self.tree=KDTree(edge)
        self.calls=self.points=0
        insist(len(edge)>=10 and len(self.x)==len(self.ids)>0 and np.isfinite(self.x).all(),'bad frame')
        if verify:
            for b in (B[0],B[2],B[-1]):
                loss=original.loss(self.tree,xyz,T,K,(900,1600),b)
                np.testing.assert_allclose(-self.h(R.from_rotvec(b)).sum(),loss,rtol=2e-8,atol=1e-6)
            self.calls=self.points=0
    def uv(self,r,ix=None):
        return original.project(r.inv().apply(self.x if ix is None else self.x[ix]),self.K,1600,900)
    def h(self,r,ix=None):
        xy,v=self.uv(r,ix)
        self.calls+=1
        self.points+=int(v.sum())
        d=self.tree.query(xy[v],k=10)[0]
        h=np.zeros(len(v))
        h[v]=np.exp(-d*d/162.).sum(axis=1)
        return h
    def matrix(self,rs,ix=None):
        out=np.empty((len(self.x) if ix is None else len(ix),len(rs)))
        for j,r in enumerate(rs):
            out[:,j]=self.h(r,ix)
        return out
    def visible(self,t):
        return np.flatnonzero(self.uv(t)[1])

def peaks(r,x):
    keep=[]
    if winner(x) is not None:
        for j in np.argsort(-x,kind='stable'):
            if not keep or np.all(dist(r[int(j)],r[keep])>=1.):
                keep.append(int(j))
                if len(keep)==8:
                    break
    return keep

def split(f,t,ix):
    uv=f.uv(t,ix)[0]
    g=np.floor(uv/[400.,300.]).astype(int).sum(axis=1)%2
    return [np.flatnonzero(g==k) for k in (0,1)]
def estimate(bank,x):
    j=winner(x.sum(axis=0))
    return None if j is None else bank[j]
def previous(history):
    rs=[r.as_quat() for r in history[-5:] if r is not None]
    return None if not rs else medoid(R.from_quat(rs))
def strength(f,Z,ix):
    if Z is None:
        return None
    r=Z*R.from_rotvec(B[1:7])
    if np.any(abs(r.as_rotvec())>LIMIT):
        return None
    return (f.h(Z,ix)-f.matrix(r,ix).mean(axis=1)).clip(min=0)
def normalize(w):
    return None if w is None or not len(w) or not w.sum()>0 else w/w.mean()
def group_weights(f,ix,cuts,refs,cross):
    w=np.zeros(len(ix))
    for k,c in enumerate(cuts):
        if not len(c):
            return None
        x=normalize(strength(f,refs[k^int(cross)],ix[c]))
        if x is None:
            return None
        w[c]=x
    return w
def combine(method,rs,rows):
    usable=[s for s in rows if winner(s) is not None]
    if not usable or winner(rows[-1]) is None:
        return None
    if method=='medoid':
        y=medoid(rs[[winner(s) for s in usable]])
        return int(dist(y,rs).argmin())
    x=np.stack(usable)
    if method=='mean':
        agg=x.mean(axis=0)
    elif method=='median':
        agg=np.median(x,axis=0)
    elif method=='rank':
        agg=-rankdata(-x,method='average',axis=1).mean(axis=0)
    else:
        raise KeyError(method)
    return winner(agg)

class Stop(RuntimeError):
    pass
def search(f,t,ix,w,deadline=np.inf):
    cut=np.flatnonzero(w!=0)
    sub=ix[cut]
    weights=w[cut]
    trace=[]
    def obj(b):
        if perf_counter()>=deadline:
            raise Stop()
        insist(len(trace)<12 and np.max(abs(b))<=LIMIT+1e-12,'solver range')
        r=R.from_rotvec(b)
        val=float(f.h(r,sub)@weights)
        if perf_counter()>=deadline:
            raise Stop()
        trace.append((r,val))
        return -val
    try:
        sol=pybobyqa.solve(obj,t.as_rotvec(),bounds=(-LIMIT*np.ones(3),LIMIT*np.ones(3)),
                           rhobeg=.05,rhoend=1e-6,maxfun=12,do_logging=False)
        flag=int(sol.flag)
    except Stop:
        flag='deadline'
    if trace:
        insist(dist(trace[0][0],t)<1e-8,'start changed')
    if isinstance(flag,int) and flag<0:
        return [],flag
    return trace,flag

TIME=('mean','median','rank','medoid')
def step(f,t,method,hist,seed,deadline=np.inf):
    """Return proposed decision and proposed cache entry. Caller commits both or neither."""
    ix=f.visible(t)
    log=dict(n=len(ix),calls=0,history=0)
    def result(p=None,cache=None,reason='empty'):
        log['reason']='ok' if p is not None else reason
        return p,cache,log
    if not len(ix):
        return result()
    w=np.ones(len(ix))
    cache=None
    if method=='random':
        w=random_mask(len(ix),seed)
    elif method not in TIME and method!='all':
        bank,_=bounds(t,R.from_rotvec(B))
        if len(bank)<2:
            return result()
        x=f.matrix(bank,ix)
        if method in ('d1','d2','d3','d4'):
            w=pick(scores(x)[:,int(method[1])-1],f.ids[ix])
        elif method in ('self','cross'):
            cuts=split(f,t,ix)
            refs=[estimate(bank,x[c]) for c in cuts]
            w=group_weights(f,ix,cuts,refs,method=='cross')
        elif method in ('current_direct','past_direct','current','past'):
            cache=estimate(bank,x)
            if cache is None:
                return result()
            z=cache
            if method.startswith('past'):
                log['history']=sum(k is not None for k in hist[-5:])
                z=previous(hist) if log['history'] else cache
            if method.endswith('direct'):
                return result(z,cache)
            w=normalize(strength(f,z,ix))
        else:
            raise KeyError(method)
    if w is None:
        return result(reason='no_support')
    log['support']=int((w!=0).sum())
    tr,flag=search(f,t,ix,w,deadline)
    log.update(calls=len(tr),flag=flag)
    if len(tr)<2:
        return result(reason='search_incomplete')
    now=np.array([s for _,s in tr])
    if method in TIME:
        _,j=np.unique(np.stack([p.as_rotvec() for p,_ in tr]),axis=0,return_index=True)
        j=np.sort(j)
        rs=R.from_quat([tr[i][0].as_quat() for i in j])
        older=[]
        log['history_points']=0
        for prev in hist[-4:]:
            if prev is not None:
                pf,pi=prev
                n0=pf.points
                older.append(pf.matrix(rs,pi).mean(axis=0))
                log['history_points']+=pf.points-n0
                if perf_counter()>=deadline:
                    return result(reason='history_incomplete')
        log['history']=len(older)
        win=combine(method,rs,older+[now[j]/len(ix)])
        return result(None if win is None else rs[win],(f,ix),'indistinguishable')
    win=winner(now)
    return result(None if win is None else tr[win][0],cache,'indistinguishable')
