"""Derived from pinned V0.1 propose.View with additional source and target families. Anchor-only geometry; the hypothesis set is independent of winner history."""
import numpy as np
from scipy.spatial.transform import Rotation
from features import D,unit,norm
from cloudio import ensure
RMAX=18*D
def rv(R):
    return Rotation.from_matrix(R).as_rotvec()
def exp(v):
    return Rotation.from_rotvec(v).as_matrix()
def rays(uv,K):
    return unit(np.concatenate([uv,np.ones_like(uv[...,:1])],axis=-1)@np.linalg.inv(K).T)
def normal(a):
    return unit(np.cross(a[:,0],a[:,1]))
def project(p,K):
    x=p@K.T
    return x[...,:2]/np.maximum(1.e-9,x[...,2:])
def angle(a,b):
    return np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1))
def invariant_basis(a,b):
    u,v=unit(a+b),unit(a-b)
    return np.stack([u,v,np.cross(u,v)],axis=2)
def reserve(family,groups,normals,xy,length,t,size):
    selected=[];chosen=set()
    for typ in (0,1,2,3):
        mask=np.flatnonzero(family==typ)
        ix=mask[np.argsort(-length[mask],kind='stable')]
        cell=np.clip((xy[ix]/size*[4,3]).astype(int),[0,0],[3,2])@[1,4]
        buckets=[list(ix[cell==(k+t)%12]) for k in range(12)]
        picked=[]
        while len(picked)<6 and any(buckets):
            for b in buckets:
                if not b:continue
                i=b.pop(0)
                if groups[i] not in chosen:
                    picked.append(i);chosen.add(groups[i])
                if len(picked)==6:break
        while len(picked)<8:
            pool=[i for i in ix if groups[i] not in chosen]
            if not pool:break
            n=normals[picked]
            H=(len(picked)+1)*np.eye(3)-n.T@n
            def value(i):
                G=H-np.outer(normals[i],normals[i])
                return (np.linalg.eigvalsh(G)[0],np.linalg.det(G),length[i],-i)
            i=max(pool,key=value)
            picked.append(i);chosen.add(groups[i])
        selected+=picked
    return np.array(selected,dtype=int)
class View:
    def __init__(self,t,laser,pic,K,M,X):
        self.t=t;self.K=np.array(K,float);self.size=pic['size']
        W=X@M
        pts=laser['ends']@W[:3,:3].T+W[:3,3]
        dirs=unit(pts)
        arc=angle(dirs[:,0],dirs[:,1])
        # Conservative angular cone containing the image plus the search radius.
        corners=rays(np.array([[x,y] for x in (0,self.size[0]) for y in (0,self.size[1])]),self.K)
        cutoff=np.max(np.arccos(corners[:,2]))+RMAX+.5*D
        keep=(arc>=1.5*D)&(np.min(np.arccos(np.clip(dirs[:,:,2],-1,1)),axis=1)<=cutoff+arc)
        self.idx=np.flatnonzero(keep)
        self.a=dirs[keep]; self.n=normal(self.a)
        self.src=laser['types'][keep];self.sg=np.unique(laser['groups'][keep],return_inverse=True)[1].ravel().astype('i4')
        self.N=max(1,len(set(self.sg)));self.S=len(self.a)
        self.tgt=pic['types']; self.tg=pic['groups']
        self.lines=pic['lines'];self.m=normal(rays(self.lines,self.K))
        self.e=laser['E']@W[:3,:3].T+W[:3,3];self.ed=laser['Ed']@W[:3,:3].T
        self.auxdata=pic
        uv=project(self.a,self.K).mean(1)
        self.slots=reserve(self.src,self.sg,self.n,uv,arc[keep],t,self.size)
        self.fixed=np.full(self.S,-1,np.int32)
        pairs=[];self.allranks={}
        if self.S and len(self.lines):
            u=self.lines[:,0];v=self.lines[:,1]-u
            lineunit=unit(v);length=norm(v)
            selfUV=project(self.a,self.K)
            diff=uv[:,None,:]-u
            h=np.clip((diff*lineunit).sum(-1),0,length)
            mid=norm(diff-h[...,None]*lineunit)
            align=abs(unit(selfUV[:,1]-selfUV[:,0])@lineunit.T)
            costs=np.where(align>=np.cos(12*D),mid,np.inf)
            self.fixed=np.where(np.isfinite(costs.min(1)),costs.argmin(1),-1).astype('i4')
            d=rays(self.lines,self.K); extent=angle(d[:,0],d[:,1])
            for i in self.slots:
                dot=self.m@self.n[i]
                # Finite-segment minimum distance on the viewing sphere.
                aa=self.a[i];dp=d@aa.T
                closest=dp.max((1,2))
                for x,y,planes in [(np.broadcast_to(aa,d.shape),d,self.m),(d,np.broadcast_to(aa,d.shape),np.broadcast_to(self.n[i],self.m.shape))]:
                    for b in [x[:,0],x[:,1]]:
                        p=unit(b-planes*(b*planes).sum(-1)[:,None])
                        inside=((np.cross(y[:,0],p)*planes).sum(-1)>=-1e-12)&((np.cross(p,y[:,1])*planes).sum(-1)>=-1e-12)
                        closest=np.maximum(closest,np.where(inside,(b*p).sum(-1),-1))
                cross=unit(np.cross(self.m,self.n[i]))
                for b in [cross,-cross]:
                    c=(np.cross(aa[0],b)@self.n[i]>=0)&(np.cross(b,aa[1])@self.n[i]>=0)
                    c&=((np.cross(d[:,0],b)*self.m).sum(1)>=0)&((np.cross(b,d[:,1])*self.m).sum(1)>=0)
                    closest[c]=1
                for typ in (0,1,2):
                    ix=np.flatnonzero((abs(dot)>=np.cos(20*D))&(self.tgt==typ))
                    order=ix[np.lexsort((ix,-extent[ix],-closest[ix],-abs(dot[ix])))]
                    self.allranks[f'{i}.{typ}']=order.astype('i4')
                    seen=set()
                    for j in order:
                        if self.tg[j] in seen:continue
                        pairs.append([i,j]);seen.add(self.tg[j])
                        if len(seen)==3:break
        self.pairs=np.asarray(pairs,'i4').reshape(-1,2)
        self.bins=None
    def pack(self):
        return {k:v for k,v in vars(self).items() if k not in ('auxdata','bins')}
