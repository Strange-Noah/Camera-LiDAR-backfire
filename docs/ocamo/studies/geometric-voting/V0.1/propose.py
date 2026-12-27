"""Anchor-only geometry; the hypothesis set is independent of winner history."""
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
    for typ in (0,1,2):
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
                for typ in (0,1):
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
def pair_proposals(a,b):
    i,j=a.pairs.T;k,l=b.pairs.T
    if not len(i) or not len(k):return None
    u=a.n[i];v=a.m[j]*np.sign((a.n[i]*a.m[j]).sum(1))[:,None]
    p=b.n[k];q=b.m[l]*np.sign((b.n[k]*b.m[l]).sum(1))[:,None]
    x=u@p.T;y=v@q.T
    good=(abs(x)<=np.cos(15*D))&(abs(x-y)<.035)
    if a is b:
        good&=(a.sg[i,None]!=b.sg[k])&(a.tg[j,None]!=b.tg[l])
        good=np.triu(good,1)
    r,s=np.where(good)
    keep=abs(np.arccos(np.clip(x[r,s],-1,1))-np.arccos(np.clip(y[r,s],-1,1)))<=2*D
    r,s=r[keep],s[keep]
    if not len(r):return None
    rot=invariant_basis(v[r],q[s])@invariant_basis(u[r],p[s]).transpose(0,2,1)
    keep=rot.trace(axis1=1,axis2=2)>=1+2*np.cos(RMAX)
    if not keep.any():return None
    r,s=r[keep],s[keep]
    err=abs(np.arccos(np.clip(x[r,s],-1,1))-np.arccos(np.clip(y[r,s],-1,1)))
    refs=np.stack([np.full_like(r,a.t),r,np.full_like(r,b.t),s],1)
    source=np.stack([np.full_like(r,a.t),a.sg[i[r]],np.full_like(r,b.t),b.sg[k[s]]],1)
    return rv(rot[keep]),err,refs,source
def binned(view,others):
    allp=[p for other in others if (p:=pair_proposals(view,other)) is not None]
    if not allp:return np.zeros((0,3)),np.empty((0,13))
    v,e,refs,src=[np.concatenate(x) for x in zip(*allp)]
    box=np.rint(v/(.25*D)).astype('i4')
    key=(box+80)@np.array([161**2,161,1])
    ids=np.arange(len(key))
    ind=np.lexsort((ids,e,key))
    order=ind[np.r_[True,np.diff(key[ind])!=0]]
    uniq=np.unique(np.column_stack([key,src]),axis=0)
    bins,counts=np.unique(uniq[:,0],return_counts=True)
    assert np.array_equal(key[order],bins)
    z=np.lexsort((order,e[order],-counts))
    choose=list(z[:48]);selected=set(choose)
    octants=(v[order]>=0).astype(int)@[4,2,1]
    for oc in range(8):
        choose.extend([i for i in z[48:] if octants[i]==oc][:2])
    selected=set(choose);choose.extend([i for i in z[48:] if i not in selected][:64-len(choose)])
    rank=np.full(len(order),-1);rank[choose]=np.arange(len(choose))
    report=np.column_stack((box[order],v[order],counts,e[order],refs[order],rank))
    return v[order[choose]],report
def hypotheses(window):
    cur=window[-1]
    cur.bins,local=binned(cur,[cur])
    extra,cross=binned(cur,window[:-1])
    pool={(0,0,0):np.zeros(3)}
    def add(vectors):
        for v in vectors:pool.setdefault(tuple(np.rint(v/(.25*D)).astype(int)),v)
    add(cur.bins);count=len(pool)
    add(extra)
    for f in reversed(window[:-1]):add(f.bins)
    vs=np.array(list(pool.values()))
    return exp(vs),count,local,cross

