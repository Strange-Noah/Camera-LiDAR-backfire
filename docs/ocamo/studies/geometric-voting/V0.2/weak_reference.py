"""V0.2 mathematical reference, not a real-data solver.
Unlabelled finite image arcs and source rays. No line-pair initialization.
Use radians internally. Simple dense reference for testing an accelerated implementation.
"""
import json,itertools,platform
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import scipy
D=np.pi/180
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-15)
def exp(x):
    return Rotation.from_rotvec(x).as_matrix()
def geodesic(A,B):
    return np.linalg.norm(Rotation.from_matrix(A@B.T).as_rotvec(),axis=-1)/D
def distance(B,arcs):
    """B [n,3], arcs [k,2,3] unit vectors. Distance in radians to nearest minor arc."""
    if not len(arcs):return np.full(len(B),np.inf)
    a,b=arcs[:,0],arcs[:,1]
    n=unit(np.cross(a,b))
    inner=((B@np.cross(n,a).T)>=0)&((B@np.cross(b,n).T)>=0)
    plane=B@n.T
    best=np.where(inner,np.sqrt(np.maximum(0,1-plane**2)),np.maximum(B@a.T,B@b.T))
    return np.arccos(np.clip(best.max(1),-1,1))
def energy(U,observations,h):
    """Each slot is a distinct group, one representative point per group.
    Each frame contains (source directions, their weights, unlabelled target arcs).
    """
    s=np.zeros(len(U))
    sigma=np.hypot(.25,h/2)*D
    for a,w,e in observations:
        if not (len(a) and len(e)):continue
        for start in range(0,len(U),256):
            B=a@U[start:start+256].transpose(0,2,1)
            d=distance(B.reshape(-1,3),e).reshape(len(B),-1)
            P=np.where(d<=3*sigma,np.exp(-.5*(d/sigma)**2),0.)
            s[start:start+len(B)]+=(P@w)/max(1.,float(w.sum()))
    return s/len(observations)
def select(U,s,h,limit):
    out=[];u=U.reshape(-1,9);live=s>0
    order=np.lexsort((np.arange(len(s)),-U.trace(axis1=1,axis2=2),-s))
    for k in order:
        if not live[k]:continue
        out.append(int(k))
        if len(out)==limit:break
        live[u@u[k]>1+2*np.cos(h*D)+1e-13]=False
    return np.array(out,int)
def grid(n):
    return np.array(list(itertools.product(range(-n,n+1),repeat=3)),int)
def propose(observations,legacy_nms=False):
    """Inverse rotation Hough transform over the 18 degree ball. No ground truth input."""
    idx=grid(9);log=[]
    for level,h in enumerate([2.,2/3,2/9]):
        xyz=idx*h;r=np.linalg.norm(xyz,axis=1)
        good=r<=18+np.sqrt(3)*h/2
        idx=idx[good];xyz=xyz[good]
        x=xyz*np.minimum(1,18/np.maximum(r[good,None],1e-12))
        U=exp(x*D)
        s=energy(U,observations,h)
        ids=select(U,s,(h if legacy_nms else h/2) if level<2 else .5,48)
        log.append(dict(step=h,evaluated=len(U),kept=len(ids)))
        if not len(ids):return np.empty((0,3,3)),log
        if level!=2:
            idx=np.unique((3*idx[ids,None,:]+grid(1)[None,:,:]).reshape(-1,3),axis=0)
    return U[ids],log
def geometry_score(H,tau=2.):
    eig=np.maximum(np.linalg.eigvalsh(H),0.)
    q=np.sum(tau*eig/(tau+eig),axis=-1)
    return 3*tau*q/np.maximum(3*tau-q,1e-14)
def tangent_rows(U,a,m):
    return np.cross(a@U.T,m)
def demo():
    rng=np.random.default_rng(20261228)
    a=unit(np.column_stack([rng.uniform(-.56,.56,12),rng.uniform(-.32,.32,12),np.ones(12)]))
    n=unit(np.cross(a,rng.normal(size=a.shape)))
    tang=unit(np.cross(n,a));radius=.38*D
    arcs=a[:,None,:]*np.cos(radius)+np.array([-1.,1.])[None,:,None]*np.sin(radius)*tang[:,None,:]
    # A short arc is tangent at its centre. Pair ordering and source IDs are not provided to propose().
    out=[]
    for angle,axis in [(0.,[1,0,0]),(.5,[1,2,-1]),(5.,[2,1,3]),(5.,[-1,3,1]),(12.,[1,-1,2])]:
        truth=exp(unit(np.array(axis,float))*D*angle)
        shuffled=(arcs@truth.T)[rng.permutation(len(a))]
        Q,log=propose([(a,np.ones(len(a))*.1,shuffled)])
        legacy,_=propose([(a,np.ones(len(a))*.1,shuffled)],legacy_nms=True)
        err=geodesic(Q,truth)
        assert len(err) and err.min()<.5
        out.append(dict(old_best_deg=float(geodesic(legacy,truth).min()),initial_deg=angle,axis=axis,first_deg=float(err[0]),best_deg=float(err.min()),levels=log))
    # Independent derivative, search, empty evidence and rank/scale tests.
    U=exp(np.array([.08,-.04,.03]))
    J=tangent_rows(U,a,n);v=a@U.T
    num=np.column_stack([(((v@exp(e*1e-7).T)-(v@exp(-e*1e-7).T))*n).sum(1)/2e-7 for e in np.eye(3)])
    err=float(np.max(np.abs(J-num)));assert err<1e-7
    assert np.max(distance(a,arcs))<5e-8
    assert not len(propose([(a,np.ones(len(a)),arcs[:0])])[0])
    repeat=np.diag([100.,0.,0.]);isotropic=np.eye(3)
    assert geometry_score(repeat)<geometry_score(isotropic)
    assert np.linalg.matrix_rank(repeat)==1
    assert np.allclose(geometry_score(isotropic),3.)
    assert np.allclose(geometry_score(U@repeat@U.T),geometry_score(repeat))
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                no_line_seed=True,clean_synthetic_only=True,weak_search=out,jacobian_max_error=err,
                repeated_100=float(geometry_score(repeat)),orthogonal_3=float(geometry_score(isotropic)))
if __name__=='__main__':
    print(json.dumps(demo(),indent=2))

