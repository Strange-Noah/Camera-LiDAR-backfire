"""Independent randomized checks with close lines and many-to-many conflicts."""
import numpy as np
from engine import *
import qa
from propose import rays,normal
def main():
    rng=np.random.default_rng(20261228);cases=0;admissible=0;assignments=0
    for _ in range(64):
        f=qa.toy()()
        uv=np.tile(np.array([[350,420],[1040,425.]]),(8,1,1))+rng.normal(size=(8,2,2))*3
        f.a=rays(uv,f.K);f.n=normal(f.a)
        f.lines=uv+rng.normal(size=uv.shape)*2.
        f.m=normal(rays(f.lines,f.K))
        f.sg=rng.integers(0,6,8,dtype='i4');f.tg=rng.integers(0,6,8,dtype='i4')
        R=exp(rng.normal(size=(4,3))*.003)
        T=obs(f,R)
        qa.compare(f,R,T)
        v=f.lines[:,1]-f.lines[:,0];axes=unit(v)
        for h,r in enumerate(R):
            a=f.a@r.T
            # No clipping necessary for this synthetic field.
            z=project(a,f.K);u=unit(z[:,1]-z[:,0])
            ep=np.max(np.abs(np.arcsin(a@f.m.T)),axis=1)
            et=np.arccos(np.minimum(1.,abs(u@axes.T)))
            j=np.einsum('isjd,jd->isj',z[:,:,None,:]-f.lines[None,None,:,0],axes)
            overlap=(np.minimum(j.max(1),norm(v))-np.maximum(j.min(1),0))/np.minimum(np.ptp(j,axis=1),norm(v))
            ok=(ep<=.25*D)&(et<=12*D)&(overlap>=.25)
            e=T[2];voted=e[(e[:,0]==h)&((e[:,3].astype(int)&1)>0)]
            ensure(np.array_equal(np.argwhere(ok),voted[:,1:3]),'edge')
            for i in range(f.S):
                misses=np.flatnonzero(~ok[i])
                costs=ep[i]/(.25*D)+et[i]/(12*D)+1.-np.clip(overlap[i],0,1)
                excluded=misses[np.argmin(costs[misses])] if len(misses) else -1
                ensure(T[0][h,i,2]==excluded,'nearest exclusion')
            cases+=1;admissible+=int(ok.sum());assignments+=int(T[1][h,1,0])
    print(dict(candidates=cases,tests=64*cases,admissible=admissible,assigned=assignments))
if __name__=='__main__':main()
