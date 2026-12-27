"""Geometry extraction once per original measurement. Inputs never include a reference pose."""
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from itertools import combinations
from cloudio import ensure
cv2.setNumThreads(1)
cv2.setRNGSeed(0)
cv2.ocl.setUseOpenCL(False)
D=np.pi/180
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-15)
def norm(x):
    return np.linalg.norm(x,axis=-1)
def tls(p):
    z=p.mean(0)
    w,v=np.linalg.eigh((p-z).T@(p-z))
    a=v[:,-1]
    if a[np.argmax(abs(a))]<0:a=-a
    t=(p-z)@a
    return z,a,t,norm((p-z)-np.outer(t,a))
def runs(p,ix,typ):
    if len(ix)<4:return
    z,a,t,r=tls(p[ix])
    if np.sqrt((r*r).mean())>max(.04,.003*np.median(norm(p[ix]))):
        if len(ix)>=8:
            order=np.argsort(t,kind='stable')
            k=np.clip(np.argmax(r[order]),4,len(ix)-4)
            yield from runs(p,ix[order[:k]],typ)
            yield from runs(p,ix[order[k:]],typ)
        return
    yield np.array([z+x*a for x in np.quantile(t,[.05,.95])]),ix
def breaks(raw):
    p=raw[:,:3];r=norm(p);ring=raw[:,4].astype(int)
    phi=np.arctan2(p[:,1],p[:,0])
    ix=np.lexsort((np.arange(len(p)),phi,ring))
    # Rotate within each physical ring. Never bridge a missing angular sector.
    other=np.roll(ix,-1)
    last=np.flatnonzero(ring[ix]!=ring[other])
    if len(last):
        other[last]=ix[np.r_[0,last[:-1]+1]]
    dp=abs((phi[ix]-phi[other]+np.pi)%(2*np.pi)-np.pi)
    good=(dp<=.6*D)&(r[ix]>0)&(r[other]>0)
    near=np.where(r[ix]<=r[other],ix,other)
    depth=abs(r[ix]-r[other])>np.maximum(.5,.05*r[near])
    strength=raw[:,3]
    # Circular scan, robust local scale for each ring.
    dev=np.zeros(len(p))
    for u in np.split(ix,last[:-1]+1):
        x=np.lib.stride_tricks.sliding_window_view(np.pad(strength[u],10,mode='wrap'),21)
        dev[u]=np.median(abs(x-np.median(x,axis=1)[:,None]),axis=1)
    bright=abs(strength[ix]-strength[other])>3*np.maximum(1.,1.4826*dev[ix])
    for typ,ok in [(0,good&depth),(2,good&~depth&bright)]:
        ids=near[ok] if typ==0 else ix[ok]
        sign=np.sign(r[ix[ok]]-r[other[ok]]) if typ==0 else np.sign(strength[ix[ok]]-strength[other[ok]])
        if not len(ids):continue
        m=np.c_[np.cos(phi[ids])/D,np.sin(phi[ids])/D,ring[ids],sign]
        i,j=cKDTree(m).query_pairs(1.0001,p=np.inf,output_type='ndarray').T
        a,b=ids[i],ids[j]
        gap=np.maximum(.4,.05*np.minimum(r[a],r[b]))
        ok=(abs(r[a]-r[b])<=gap)&(ring[a]!=ring[b])
        if typ==2: ok|=(ring[a]==ring[b])&(norm(p[a]-p[b])<.45)
        g=coo_matrix((np.ones(ok.sum()),(i[ok],j[ok])),shape=(len(ids),len(ids)))
        n,labels=connected_components(g,directed=False)
        order=np.argsort(labels,kind='stable')
        for v in np.split(ids[order],np.cumsum(np.bincount(labels))[:-1]):
            yield typ,np.unique(v) if len(v)>1 else v
def planes(p):
    cells,inv,count=np.unique(np.floor(p).astype(int),axis=0,return_inverse=True,return_counts=True)
    order=np.argsort(inv.ravel(),kind='stable');off=np.r_[0,count.cumsum()]
    good={}
    for i in np.flatnonzero(count>=12):
        ids=order[off[i]:off[i+1]];z=p[ids].mean(0);a=p[ids]-z
        w,b=np.linalg.eigh(a.T@a)
        if w[1]>1e-5 and w[0]<=.02*w.sum():good[tuple(cells[i])]=(ids,z,b[:,0])
    from itertools import product
    for cell,(ia,x,u) in good.items():
        for shift in product((-1,0,1),repeat=3):
            nxt=tuple(a+b for a,b in zip(cell,shift))
            if nxt<=cell or nxt not in good:continue
            ib,y,v=good[nxt]
            if abs(u@v)>np.cos(25*D):continue
            d=unit(np.cross(u,v));z=np.linalg.solve(np.stack([u,v,d]),[x@u,y@v,(x+y)@d*.5])
            support=[];lo=-np.inf;hi=np.inf
            for ids in (ia,ib):
                q=p[ids]-z;t=q@d
                ok=norm(q-np.outer(t,d))<=.20
                if ok.sum()<3:break
                lo=max(lo,t[ok].min());hi=min(hi,t[ok].max());support.extend(ids[ok])
            else:
                if hi>lo:yield z+np.outer([lo,hi],d),np.array(support)
def clusters(lines,refs,angle,dist):
    # Complete-link on an overlap graph, with deterministic member order.
    n=len(lines);groups=[]
    if not n:return np.empty(0,dtype=np.int32)
    v=lines[:,1]-lines[:,0];L=norm(v);a=unit(v)
    sets=list(map(set,refs)) if refs is not None else None
    lab=np.empty(n,dtype=np.int32); leaders=np.empty(n,dtype=int)
    def compatible(i,k):
        delta=lines[k]-lines[i,0,None,:]
        t=(delta*a[i,None]).sum(-1)
        ov=np.minimum(L[i],t.max(1))-np.maximum(0,t.min(1))
        near=norm(delta.mean(1)-a[i]*t.mean(1)[:,None])
        ok=(abs(a[i]@a[k])>=np.cos(angle*D))&(near<=dist)&(ov>=.6*np.minimum(L[i],L[k]))
        if sets is not None:
            for f,j in enumerate(i):
                if not ok[f] and 2*len(sets[k]&sets[j])>=len(sets[k]|sets[j]):ok[f]=True
        return ok
    for k in range(n):
        g=leaders[:len(groups)]
        if sets is not None:
            chosen=np.arange(len(g))
        else:
            chosen=np.flatnonzero(abs(a[g]@a[k])>=np.cos(angle*D))
        if len(chosen):chosen=chosen[compatible(g[chosen],k)]
        for j in chosen:
            z=groups[j]
            if len(z)==1 or compatible(np.asarray(z[1:]),k).all():
                lab[k]=j;z.append(k);break
        else:
            lab[k]=len(groups);leaders[len(groups)]=k;groups.append([k])
    return lab
def lidar(blob):
    raw=np.frombuffer(blob,'<f4').reshape(-1,5).astype(float)
    ensure(len(raw)>0 and np.isfinite(raw).all() and np.all(raw[:,4]==raw[:,4].astype(int)) and raw[:,4].min()>=0 and raw[:,4].max()<32,'invalid lidar')
    p=raw[:,:3];lines=[];refs=[];kind=[];orphan=[];dirs=[];origin=[]
    for typ,ix in breaks(raw):
        used=set()
        for e,rows in runs(p,ix,typ):
            if typ==0 and len(set(raw[rows,4]))<3:continue
            lines.append(e);refs.append(rows);kind.append(typ);used.update(rows)
        rest=[a for a in ix if a not in used]
        if not rest:continue
        d=np.zeros(3)
        if len(ix)>=3:
            _,axis,t,err=tls(p[ix])
            if t@t>4*(err@err):d=axis
        orphan.extend(rest);dirs.extend([d]*len(rest));origin.extend([typ]*len(rest))
    for e,ix in planes(p):
        lines.append(e);refs.append(ix);kind.append(1)
    a=np.asarray(lines,dtype=float).reshape(-1,2,3)
    return dict(ends=a,refs=refs,types=np.asarray(kind,dtype=np.int32),groups=clusters(a,refs,3,.08),
                E=p[orphan],Ed=np.asarray(dirs,dtype=float).reshape(-1,3),row=orphan,origin=origin,
                rings=np.bincount(raw[:,4].astype(int),minlength=32))
def image(blob):
    gray=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_GRAYSCALE)
    ensure(gray is not None and gray.shape==(900,1600),'image shape')
    size=np.array(gray.shape[::-1]);minlen=np.linalg.norm(size)*.02
    out=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)
    l=out[0].reshape(-1,2,2).astype(float) if out[0] is not None else np.empty((0,2,2))
    ok=norm(l[:,1]-l[:,0])>=minlen
    lines=list(l[ok]);k=len(lines);strength=list(out[1].ravel()[ok]) if len(l) else []
    blur=cv2.GaussianBlur(gray,(0,0),1)
    edge=cv2.Canny(blur,60,150,L2gradient=True)
    yy,xx=np.where(edge)
    p=np.c_[xx,yy].astype(float)
    normal=unit(np.stack([cv2.Sobel(blur,cv2.CV_64F,dx,1-dx)[yy,xx] for dx in (1,0)],axis=1))
    bucket=(np.floor((np.arctan2(normal[:,1],normal[:,0])%np.pi)/(15*D))).astype(int)%12
    H=cv2.HoughLines(edge,1,D,35)
    if H is not None:
        # Bucket the image by its distance from each distinct Hough direction.
        groups={}
        for rho,phi in H[:,0]:groups.setdefault(phi,[]).append(rho)
        for phi,vals in groups.items():
            n=np.array([np.cos(float(phi)),np.sin(float(phi))])
            # Sobel normals must agree with the supporting Hough direction.
            # Prevent high-density texture from connecting unrelated contours.
            pick=np.flatnonzero(abs(normal@n)>=np.cos(12*D))
            if not len(pick):continue
            foot=p[pick]@n;sub=np.argsort(foot,kind='stable')
            ds=foot[sub];order=pick[sub]
            for rho in vals:
                sel=order[np.searchsorted(ds,rho-2.):np.searchsorted(ds,rho+2.,side='right')]
                if len(sel)<3:continue
                z=p[sel];t=z@np.array([-n[1],n[0]])
                s=np.argsort(t,kind='stable');t=t[s];z=z[s]
                cut=np.r_[0,np.flatnonzero(np.diff(t)>8)+1,len(t)]
                for lo,hi in zip(cut[:-1],cut[1:]):
                    extent=t[hi-1]-t[lo]
                    if extent<minlen-1 or hi-lo<.55*extent:continue
                    if np.unique(np.rint(t[lo:hi])).size<.55*extent:continue
                    center,axis,tt,r=tls(z[lo:hi])
                    if np.ptp(tt)<minlen or np.mean(r*r)>2.25:continue
                    lines.append(center+np.outer([tt.min(),tt.max()],axis));strength.append(float(hi-lo))
    lines=np.array(lines,dtype=float).reshape(-1,2,2)
    return dict(lines=lines,types=(np.arange(len(lines))>=k).astype(np.int32),strength=np.asarray(strength),
      groups=clusters(lines,None,3,3),xy=p.astype('i2'),normal=normal,bucket=bucket.astype('u1'),size=size,
      counts=[len(l),len(H) if H is not None else 0])

