import numpy as np
from types import SimpleNamespace
from scipy.optimize import linear_sum_assignment
import weak_reference as ref
import queries as q

def geometry():
    rng=np.random.default_rng(828)
    a=ref.unit(rng.normal(size=(70,3)))
    b=ref.unit(a+.001*rng.normal(size=a.shape))
    arcs=np.stack([a,b],axis=1);index=q.Index(arcs)
    test=ref.unit(rng.normal(size=(1000,3)))
    d=ref.distance(test,arcs)
    for limit in (.04,.3,1.8):
        v=index.distance(test,limit)
        assert np.array_equal(np.isfinite(v),d<=limit)
        np.testing.assert_allclose(v[d<=limit],d[d<=limit],atol=1e-10)
    slots=np.arange(8);w=np.ones(8)*.1
    u=ref.exp(np.array([.04,-.07,.016]))
    f=SimpleNamespace(slots=slots,weight=w,canny=index,a=a[:8]@u,coarse=None)
    U,log=q.weak([f]);R,_=ref.propose([(f.a,w,arcs)])
    np.testing.assert_allclose(U,R,atol=1e-10)
    H,ids,axis=q.combine(np.eye(3)[None],U[:2],U)
    assert len(ids['N'])==len(ids['C']) and len(ids['A'])==3
    assert np.array_equal(ids['C'],ids['G'])
    print('nearest, weak grid and placebo OK',len(test),len(U))

def matching():
    rng=np.random.default_rng(84)
    for n in range(1,30):
        pairs=rng.integers(n,size=(4*n,2));w=rng.uniform(.01,1,len(pairs))
        got=q.assignment(pairs,w)
        m=np.zeros((n,n))
        np.maximum.at(m,tuple(pairs.T),w)
        x,y=linear_sum_assignment(-m)
        assert abs(w[got].sum()-m[x,y].sum())<1e-10
        assert all(len(set(row))==len(got) for row in pairs[got].T)
    assert q.assignment([[0,0],[0,1],[1,0]],[1.,.25,.75]).tolist()==[1,2]
    assert q.assignment([[0,0],[0,1],[1,0]],[1.,.25,.65]).tolist()==[0]
    assert q.assignment([[0,0],[0,0]],[1.,1.]).tolist()==[0]
    print('sparse matching, alternative edges and ties OK')
if __name__=='__main__':geometry();matching()
