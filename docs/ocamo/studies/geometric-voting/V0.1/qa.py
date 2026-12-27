"""Small fixed tests executed before production of any pressure shard."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from propose import invariant_basis,rays
from engine import *
def toy():
    K=np.array([[1000.,0.,800.],[0,1000.,450.],[0.,0.,1.]])
    uv=np.array([[[120,140],[490,310]],[[650,95],[690,460]],[[160,610],[520,530]],
           [[910,710],[1200,560]],[[900,50],[1450,80]],[[1310,320],[1360,800]],
           [[690,650],[840,740]],[[380,740],[390,845]]],float)
    a=rays(uv,K)
    def make(Q=np.eye(3),dup=False,empty=False,parallel=False):
        lines=uv.copy();g=np.arange(len(a))
        if dup:lines[1]=lines[0];g[1]=g[0]
        if parallel:lines[:]=lines[0]
        if empty:lines=lines[:0];g=g[:0]
        laser=dict(ends=rays(lines,K)@Q*10,types=g%3,groups=g,E=np.empty((0,3)),Ed=np.empty((0,3)))
        pic=dict(lines=lines,size=np.array([1600,900]),types=g%2,groups=g)
        return View(0,laser,pic,K,np.eye(4),np.eye(4))
    return make
def compare(f,U,T):
    st,s,e=T
    for h in range(len(U)):
        E=e[(e[:,0]==h)&((e[:,3].astype(int)&1)>0)]
        assert st[h,:,0].clip(0).sum()==len(E)
        ix=labels(e,1,h);i,j=ix.T
        assert len(set(f.sg[i]))==len(set(f.tg[j]))==len(i)
        if not len(E):continue
        p=np.unique(f.sg,return_inverse=True)[1];q=np.unique(f.tg,return_inverse=True)[1]
        a=np.full((len(p),len(q)+len(p)),1.e5)
        for w in E:
            x,y=p[int(w[1])],q[int(w[2])]
            a[x,y]=min(a[x,y],w[9])
        l,r=linear_sum_assignment(a); v=a[l,r];v=v[v<1.e5]
        assert len(v)==len(i)==s[h,1,0] and abs(v.sum()-s[h,1,1])<1.e-8
        J,b=assignments(f,ix,U[h]);d=J.reshape(-1,3)
        assert np.allclose(d.T@d/2,mat(s[h,1]),atol=1.e-11)
def main():
    make=toy();f=make()
    for ax in np.eye(3):
        for size in (-5,-.5,.5,5):
            R=exp(ax*D*size)
            z=make(R)
            U,k,_,_=hypotheses([z])
            assert np.min(np.linalg.norm(U-R,axis=(1,2)))<1.e-9
            T=obs(z,U)
            compare(z,U,T)
            a=decide([z],U,k,[T])
            assert a['V2']['choice'] is not None and np.linalg.norm(a['V2']['choice']-R)<1e-8
            for field in ('rank','choice','count','score','leader','reason'):
                assert np.array_equal(a['V2'][field],a['V3'][field])
            C=np.array([1.,2.,3.]);R0=exp([.1,.2,.1]);t=-R0@C
            assert norm(-(R@R0).T@(R@t)-C)<1e-12
    for p in (make(empty=True),make(parallel=True)):
        U,k,_,_=hypotheses([p]);out=decide([p],U,k,[obs(p,U)])
        assert all(q['choice'] is None for q in out.values())
        prev={k:R for k in out};publish(out,prev)
        assert all(not q['moved'] and np.array_equal(R,q['output']) for q in out.values())
    p=make(dup=True);T=obs(p,np.eye(3)[None]);compare(p,np.eye(3)[None],T)
    assert T[1][0,0,0]==8 and T[1][0,1,0]==7
    H=np.array([np.eye(3),exp([0.,.06,0.])]);st,s,e=obs(f,H[:1])
    mirror=(np.repeat(st,2,0),np.repeat(s,2,0),np.vstack([e,e]));mirror[2][len(e):,0]=1
    assert tally_rule([f],H,[mirror],1,.2,{})[1]['reason']=='margin'
    J,b=assignments(f,np.array([[0,0]]),R)
    for i in range(3):
        a=assignments(f,np.array([[0,0]]),exp(np.eye(3)[i]*1e-7)@R)[1]
        assert abs((a-b)/1e-7-J[:,:,i]).max()<1e-6
    rng=np.random.default_rng(20261228)
    x,y,u,v=unit(rng.normal(size=(4,64,3)))
    l,s,t=np.linalg.svd(np.einsum('ni,nj->nij',u,x)+np.einsum('ni,nj->nij',v,y))
    l[:,:,2]*=np.linalg.det(l@t)[:,None]
    assert np.max(abs(l@t-invariant_basis(u,v)@invariant_basis(x,y).transpose(0,2,1)))<1e-10
    return dict(axes=12,svd=64,hold=True,margin=True,duplicate=True,jacobian=True,first_frame=True,independent_assignment=True)
if __name__=='__main__':print(main())
