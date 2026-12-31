"""Controlled examples only. No nuScenes measurements, model weights or test data."""
import json
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from replay import predict,evaluate,point_bank,accumulate,methods
from oracle import anchors

def trap():
    # Two equally common repeated structures separated by 4 degrees. 5% of all
    # features have any response. All others are uninformative at all rotations.
    candidates=np.array([[0,0,0],[4,0,0],[2,0,0],[0,1,0],[4,1,0]],float)
    directions=np.array([v for v in product((-1,0,1),repeat=3) if v>(0,0,0)],float)
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    assert len(directions)==13
    def score(U):
        gap=np.linalg.norm(U[:,None,:]-candidates[None,:2,:],axis=2)
        response=np.repeat(np.exp(-.5*(gap/.55)**2),5,axis=1)
        return np.c_[response,np.zeros((len(U),190))]
    def probes(center):
        h=np.repeat(np.radians([.01,.1,.5]),13)[:,None]
        d=np.degrees(h)*np.tile(directions,(3,1))
        s=score(center[None])
        hi,lo=score(center+d),score(center-d)
        return (2*s-hi-lo)/h**2,(hi-lo)/(2*h)
    r=anchors([probes(c) for c in candidates[:2]],score(candidates).T,[0,1])
    assert all(x['status']=='ok' and x['winner']==k for k,x in enumerate(r))
    assert abs(r[0]['gamma']-r[1]['gamma'])<1e-7 and r[0]['gamma']>0
    return r

def fixture(i):
    # Independent example traces using V0.2's stored column layout. Two scores
    # within one peak must have the same total influence as its best member.
    U=Rotation.from_euler('z',[[3],[0],[.1],[-4]],degrees=True).as_matrix()
    x=np.array([[.10,.91,.8,0],[.10,.85,.77,.03],[.84,0,0,.04],
                [.12,.82,.81,.15],[.45,.48,.40,.42]])
    m=min(i+1,5)
    e=np.array([[a%m,1,a,1,0,s,s] for vals in x.T for a,s in enumerate(vals)])
    c=dict(leader=1,rank=[1,2,0,3],peaks=[0,1,1,3],table=np.c_[x.sum(0),x.sum(0)])
    return dict(t=i,raw=[None]*m,states={'C':c},U=U,pools={'C':np.arange(4)},
                traces={'all':dict(index=np.arange(4),ptr=np.arange(5)*5,chosen=e)})
def diagnostic():
    rows=predict([fixture(i) for i in range(40)],'fixtures')
    assert all(r['candidates']==3 and r['winner']['C']==0 for r in rows)
    assert all(x['hit'] for x in evaluate(rows,np.eye(3)) if x['arm']=='C')
    # Reproducible independent blind selector vs multiple held-out response banks.
    rng=np.random.default_rng(20261231)
    q=rng.random((60,13))
    held=rng.random((60,29))
    g=np.arange(60)//2
    t=np.arange(60)%5
    a=point_bank(q,held,g,t,12)
    b=point_bank(q,2*held,g,t,12)
    assert all(np.allclose(2*a[k],b[k]) for k in a)
    _,idx=methods(q,g,t,12)
    assert all(len(v)==3 for v in idx.values())
    p=np.tile(np.eye(3),(3,2,1,1))
    assert np.allclose(accumulate(p,np.ones((3,2)))[:,0],[1,2,3])
    p[2,0]=Rotation.from_euler('x',1).as_matrix()
    try:accumulate(p,np.ones((3,2)))
    except AssertionError:pass
    else:raise RuntimeError('moving bank accepted')
    return dict(synthetic=True,trace_frames=len(rows),two_centers=trap())
if __name__=='__main__':print(json.dumps(diagnostic(),indent=2))
