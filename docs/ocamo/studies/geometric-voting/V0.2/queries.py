"""Exact coarse-to-fine weak proposals and sparse one-to-one matching."""
import ctypes as ct
import subprocess,tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
from weak_reference import grid,select,exp,D,unit
from cloudio import ensure

@lru_cache(maxsize=1)
def setup():
    with tempfile.TemporaryDirectory() as d:
        path=str(Path(d)/'arc.so')
        subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC','-ffp-contract=off',str(Path(__file__).with_name('arc.cpp')),'-o',path],check=True)
        lib=ct.CDLL(path)
    ptr,i,ll=ct.c_void_p,ct.c_int,ct.c_longlong
    lib.create_index.argtypes=[i,ptr];lib.create_index.restype=ptr
    lib.free_index.argtypes=[ptr];lib.free_index.restype=None
    lib.nearest.argtypes=[ptr,i,ptr,ct.c_double,ptr];lib.nearest.restype=None
    lib.local_edges.argtypes=[ptr,i,i]+[ptr]*6+[ll];lib.local_edges.restype=ll
    lib.assign_edges.argtypes=[i,ptr,ptr,ptr];lib.assign_edges.restype=i
    lib.cluster.argtypes=[i]+[ptr]*5;lib.cluster.restype=i
    return lib

def ptr(*args):
    ensure(all(x.flags.c_contiguous for x in args),'layout')
    return [x.ctypes.data for x in args]
def array(x):return np.ascontiguousarray(x,dtype=np.float64)
class Index:
    def __init__(self,arcs,tangents=None):
        self.lib=setup()
        t=np.zeros((len(arcs),3))
        if tangents is not None:t[:,:2]=tangents
        a=array(np.concatenate([arcs,t[:,None]],axis=1))
        ensure(a.shape==(len(a),3,3) and np.isfinite(a).all(),'arc')
        self.handle=self.lib.create_index(len(a),*ptr(a))
    def __del__(self):
        if getattr(self,'handle',None):self.lib.free_index(self.handle)
    def distance(self,rays,limit):
        a=array(rays).reshape(-1,3);d=np.empty(len(a))
        self.lib.nearest(self.handle,len(a),a.ctypes.data,limit,d.ctypes.data)
        return d.reshape(rays.shape[:-1])
    def edges(self,U,a,v,K):
        U,a,v,K=map(array,(U,a,v,K))
        ensure(a.shape==v.shape==(len(a),3) and U.shape==(len(U),3,3) and K.shape==(3,3),'shapes')
        vis=np.zeros((len(U),len(a)),np.uint8)
        cap=max(128,2*vis.size)
        while True:
            e=np.empty((cap,5))
            n=self.lib.local_edges(self.handle,len(U),len(a),*ptr(U,a,v,K,vis,e),cap)
            if n<=cap:break
            cap=n
        e=e[:n]
        return vis,e[np.lexsort((e[:,2],e[:,1],e[:,0]))]
def assignment(groups,quality):
    g=np.ascontiguousarray(groups,dtype=np.int32);q=array(quality)
    ensure(g.shape==(len(q),2) and q.ndim==1 and np.all((q>0)&(q<=1.)),'assignment input')
    chosen=np.zeros(len(g),dtype='u1')
    ensure(setup().assign_edges(len(g),*ptr(g,q,chosen))==0,'matching')
    return np.flatnonzero(chosen)

def level(idx,h):
    x=h*idx;r=np.linalg.norm(x,axis=1)
    ok=r<=18+np.sqrt(3)*h/2
    return idx[ok],exp(x[ok]*np.minimum(1.,18/np.maximum(r[ok,None],1e-12))*D)
@lru_cache(maxsize=1)
def first():return level(grid(9),2.)
def votes(frame,U,h):
    if not len(frame.slots):return np.zeros(len(U))
    s=np.hypot(.25,h/2)*D
    a=frame.a[frame.slots];w=frame.weight[frame.slots]
    d=frame.canny.distance(a@U.transpose(0,2,1),3*s)
    return (np.exp(-.5*(d/s)**2)@w)/max(1.,w.sum())
def weak(window):
    log=[]
    for j,h in enumerate((2.,2/3,2/9)):
        idx,U=first() if j==0 else level(idx,h)
        def part(f):
            if j:return votes(f,U,h)
            if f.coarse is None:f.coarse=votes(f,U,h)
            return f.coarse
        score=sum(map(part,window))/len(window)
        keep=select(U,score,h/2 if j<2 else .5,48)
        # Grid indices follow deterministically from the preceding retained ids.
        log.append(dict(scores=score,keep=keep.astype('i4')))
        if not len(keep):return np.empty((0,3,3)),log
        if j<2:idx=np.unique((3*idx[keep,None,:]+grid(1)[None]).reshape(-1,3),axis=0)
    return U[keep],log

def combine(line,expanded,weak_pool):
    def unique(*parts):
        by={}
        for group in parts:
            for u in group:by.setdefault(u.tobytes(),u)
        return by
    L=unique(line,expanded);W=unique(np.eye(3)[None],weak_pool)
    extra=[u for k,u in W.items() if k not in L]
    for axis in [[1,2,3],[2,-3,1],[-1,3,2]]:
        Q=exp(137.5*D*unit(np.asarray(axis,float)))
        N=unique(L.values(),[Q@u@Q.T for u in extra])
        if len(N)==len(L)+len(extra):break
    else:raise ValueError('control collision')
    P=unique(L.values(),W.values());allU=unique(P.values(),N.values())
    ids={k:h for h,k in enumerate(allU)}
    a,b,c,d=[np.array([ids[k] for k in z],dtype='i4') for z in (L,W,N,P)]
    return np.stack(list(allU.values())),dict(A=a,B=a,W=b,N=c,U=d,C=d,G=d),axis

def cluster(frame,ray,m,depth):
    ids=np.empty(len(frame),dtype='i4')
    args=[np.ascontiguousarray(frame,dtype='i4'),array(ray),array(m),array(depth),ids]
    ensure(args[1].shape==args[2].shape==(len(ids),3) and args[3].shape==(len(ids),),'cluster shape')
    n=setup().cluster(len(ids),*ptr(*args))
    ensure(n>=0,'cluster')
    return ids,n
