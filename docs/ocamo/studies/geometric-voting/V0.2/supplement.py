"""Deterministic supplementary measurements. Keep original V3 inputs intact."""
from collections import deque
import cv2,numpy as np
from features import lidar,image,breaks,tls,unit,norm,clusters,D
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from cloudio import ensure,digest,enc
from propose import View,rays,project,normal,RMAX
from expanded import View as Expanded
from queries import Index

def lidar_plus(blob):
    v=lidar(blob)
    raw=np.frombuffer(blob,'<f4').reshape(-1,5).astype(float)
    used=set(i for ix in v['refs'] for i in ix)
    p=raw[:,:3];groups=list(breaks(raw));tree=[]
    def walk(ix,typ,node):
        kind='small'
        if len(ix)>=4:
            z,a,t,r=tls(p[ix])
            if np.sqrt((r*r).mean())>max(.04,.003*np.median(norm(p[ix]))):
                kind='residual'
                if len(ix)>=8:
                    order=np.argsort(t,kind='stable')
                    k=np.clip(np.argmax(r[order]),4,len(ix)-4)
                    walk(ix[order[:k]],typ,node+'0');walk(ix[order[k:]],typ,node+'1');kind='split'
            else:kind='rings' if typ==0 and len(set(raw[ix,4]))<3 else 'pass'
        tree.append([node,kind,ix])
    for i,(typ,ix) in enumerate(groups):walk(ix,typ,str(i)+'.')
    points=[];axes=[];family=[];refs=[];parents=[];lines=[];ids=[];errors=[]
    for i in sorted(range(len(groups)),key=lambda i:(len(groups[i][1])!=3,groups[i][0],i)):
        typ,allrows=groups[i]
        ix=np.array([h for h in allrows if h not in used],int)
        if not len(ix):continue
        used.update(ix);refs.append(ix);parents.append([typ,i])
        point=p[ix[np.argmin(norm(p[ix]-np.median(p[ix],axis=0)))]]
        axis=np.zeros(3);kind=3;err=[]
        if len(ix)>=3:
            z,a,t,err=tls(p[ix])
            if t@t>4*(err@err):
                axis=a;kind=2
                if len(ix)==len(allrows)==3:
                    kind=1;point=z+a*np.median(t)
                    lines.append(z+np.outer(np.quantile(t,[.05,.95]),a));ids.append(len(points))
        points.append(point);axes.append(axis);family.append(kind);errors.append(np.array(err))
    v.update(tree=tree,weak_rows=refs,parents=np.array(parents,int).reshape(-1,2),errors=errors,
             point=np.array(points,float).reshape(-1,3),axis=np.array(axes,float).reshape(-1,3),
             family=np.array(family,np.int32),tri=np.array(lines,float).reshape(-1,2,3),tri_idx=np.asarray(ids,int))
    # Unique T source keys shared across point and line representations.
    more=np.concatenate([v['ends'],v['tri']])
    v['combined']=clusters(more,v['refs']+[refs[i] for i in ids],3,.08)
    return v

def chains(xy):
    """8-connected chains through degree-two vertices. Junction ownership is unique."""
    n=len(xy)
    if not n:return np.empty(0,'i4')
    mp=np.full((902,1602),-1,'i4');x,y=xy.astype(int).T+1
    mp[y,x]=np.arange(n)
    nbr=np.stack([mp[y+j,x+i] for j in (-1,0,1) for i in (-1,0,1) if i or j],1)
    branch=(nbr>=0).sum(1)>2
    a,b=np.where(nbr>=0);b=nbr[a,b]
    keep=(~branch[a])&(~branch[b])
    graph=coo_matrix((np.ones(keep.sum(),np.int8),(a[keep],b[keep])),shape=(n,n))
    _,lab=connected_components(graph,directed=False)
    # First ID of a path or cycle. A direct junction-junction edge is its own path.
    join=branch[a]&~branch[b]
    z=lab.copy();z[branch]=n+len(a)
    np.minimum.at(z,a[join],lab[b[join]])
    jj=np.flatnonzero(branch[a]&branch[b]&(a<b))
    for end in (a,b):np.minimum.at(z,end[jj],n+np.arange(len(jj)))
    return np.unique(z,return_inverse=True)[1].ravel().astype('i4')

def image_plus(blob):
    v=image(blob)
    gray=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_GRAYSCALE)
    u=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    l=np.empty((0,2,2)) if u is None else u.reshape(-1,2,2).astype(float)
    length=norm(l[:,1]-l[:,0])
    short=l[(length>1e-7)&(length<.02*norm(v['size']))]
    lines=np.concatenate([v['lines'],short]);groups=clusters(lines,None,3,3)
    xy=v['xy'].astype(int);d=v['normal'][:,::-1]*[-1,1]
    ok=norm(d)>1e-9;xy=xy[ok];d=d[ok]
    t=np.array([-1.,1.])[None,:,None]*d[:,None]
    bounds=np.where(t>=0,([1599,899]-xy)[:,None],xy[:,None])
    factor=np.minimum(1.,(bounds/np.maximum(abs(t),1e-14)).min(2))
    ends=xy[:,None]+factor[:,:,None]*t
    ok=norm(ends[:,1]-ends[:,0])>1e-7
    xy,d,ends=xy[ok],d[ok],ends[ok]
    chain=chains(xy);merged=chain+len(lines)
    # Only inspect pixels inside a conservative enclosing ball of each finite line.
    from scipy.spatial import cKDTree
    tree=cKDTree(xy);best=np.full(len(xy),np.inf)
    for j,(x,y) in enumerate(lines):
        mid=(x+y)/2;delta=y-x;length=norm(delta)
        if length<1e-10:continue
        u=delta/length
        ids=np.asarray(tree.query_ball_point(mid,length/2+2.00000001),int)
        if not len(ids):continue
        p=xy[ids]-x
        dist=norm(p-np.clip(p@u,0,length)[:,None]*u)
        mask=(dist<=2)&(abs(d[ids]@u)>=np.cos(12*D))&(dist<best[ids])
        best[ids[mask]]=dist[mask];merged[ids[mask]]=groups[j]
    v.update(short=short,extended_groups=groups,arcs=ends,chain=chain,merged=merged,tangent=d)
    return v

def reserve(a,groups,kind,k,t,blind):
    buckets=np.clip(np.floor(project(a,k)/[1600,900]*[4,3]),0,[3,2]).astype(int)@[1,4]
    hold=np.array([int(digest(enc([blind,t,int(g)]))[:16],16)%5==0 for g in groups],bool)
    if len(a) and hold.all():
        j=min(range(len(a)),key=lambda i:digest(enc([blind,t,int(groups[i])])))
        hold[groups==groups[j]]=False
    used=set();chosen=[]
    for typ,limit in enumerate((8,12,4),1):
        cells=[deque(np.flatnonzero((buckets==(c+t)%12)&(kind==typ)&~hold)) for c in range(12)]
        while limit and any(cells):
            for q in cells:
                if not q:continue
                i=q.popleft()
                if groups[i] not in used:chosen.append(i);used.add(groups[i]);limit-=1
                if not limit:break
    return np.array(chosen,int),hold

class Frame:
    def __init__(self,t,laser,pic,K,M,X,blind):
        self.t=t;self.K=K=np.asarray(K,float);self.coarse=None
        self.old=View(t,laser,pic,K,M,X)
        lp=dict(laser,ends=np.concatenate([laser['ends'],laser['tri']]),groups=laser['combined'],
                types=np.r_[laser['types'],np.full(len(laser['tri']),3,'i4')])
        im=dict(pic,lines=np.concatenate([pic['lines'],pic['short']]),groups=pic['extended_groups'],
                types=np.r_[pic['types'],np.full(len(pic['short']),2,'i4')])
        self.line=Expanded(t,lp,im,K,M,X)
        self.line_group=lp['groups'][self.line.idx]
        Y=X@M;R=Y[:3,:3]
        self.line_center=(lp['ends'][self.line.idx].mean(1)@R.T+Y[:3,3])
        p=laser['point']@R.T+Y[:3,3]
        corner=rays(np.array([[x,y] for x in (0,1600) for y in (0,900)]),K)
        keep=(unit(p)[:,2]>=np.cos(np.max(np.arccos(corner[:,2]))+RMAX+.5*D))&(norm(p)>1.e-12)
        g=np.arange(len(p))+len(lp['groups'])
        g[laser['tri_idx']]=lp['groups'][len(laser['ends']):]
        self.group=g[keep];self.p=p[keep];self.a=unit(self.p)
        self.v=laser['axis'][keep]@R.T;self.family=laser['family'][keep].copy()
        self.family[norm(np.cross(self.a,self.v))<1e-12]=3
        self.weight=np.array([1.,.65,.25,.10])[self.family]
        self.slots,self.hold=reserve(self.a,self.group,self.family,K,t,blind)
        self.raw=np.flatnonzero(keep)
        self.carc=rays(pic['arcs'],K)
        self.canny=Index(self.carc,pic['tangent'])
        line=im['lines']
        self.larc=rays(line,K)
        self.seg=Index(self.larc,unit(line[:,1]-line[:,0]))
        self.m=np.vstack([self.line.m,normal(self.carc)])
        self.chain=pic['chain']
        self.target=np.r_[self.line.tg,pic['merged']]
        self.beta=np.r_[np.where(self.line.tgt==2,.60,1.),np.full(len(pic['merged']),.5)]
