"""P1 descriptive audit. Fixed previously registered anchors only. No estimation, search or tuning."""
import numpy as np, cv2, time, sys, traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import multiprocessing as mp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from features import breaks,tls,clusters,D,unit,norm
from propose import normal,angle,rays,project
from loss_trace import clip
from cloudio import ensure,fetch,progress
def inspect_scan(blob,la):
    """Relabel the exact terminal decisions in the P1 D/I recursion. Keep original rows and order."""
    raw=np.frombuffer(blob,'<f4').reshape(-1,5).astype(float)
    p=raw[:,:3];c=[Counter(),Counter()]
    extra=[];refs=[];cats=[];emitted=[];original=[]
    def leaf(ix,typ):
        u=c[typ//2];x=len(ix)
        if x==1:
            u['single']+=1;return
        z,a,t,r=tls(p[ix]);rms=np.sqrt((r*r).mean());bad=rms>max(.04,.003*np.median(norm(p[ix])))
        if x>=8 and bad:
            u['splits']+=1
            order=np.argsort(t,kind='stable')
            cut=np.clip(np.argmax(r[order]),4,x-4)
            leaf(ix[order[:cut]],typ);leaf(ix[order[cut:]],typ);return
        reason='two' if x==2 else 'three' if x==3 else 'rms' if bad else 'rings' if typ==0 and len(set(raw[ix,4]))<3 else 'kept'
        u[reason]+=1;u[reason+'_rows']+=x
        e=np.array([z+pos*a for pos in np.quantile(t,[.05,.95])])
        if reason=='kept':
            emitted.append(e);original.append(ix)
        elif norm(e[1]-e[0])>1e-10:
            extra.append(e);refs.append(ix);cats.append(['two','three','rms','rings'].index(reason)+1)
        else:u['degenerate']+=1
    for typ,ix in breaks(raw):
        u=c[typ//2];u['components']+=1;u['rows']+=len(ix)
        u['size_'+str(min(4,len(ix)))]+=1
        leaf(ix,typ)
    ids=np.flatnonzero(la['types']!=1)
    ensure(len(ids)==len(emitted) and np.array_equal(la['ends'][ids],np.asarray(emitted).reshape(-1,2,3)),'P1 lidar endpoints')
    ensure(all(np.array_equal(la['refs'][i],j) for i,j in zip(ids,original)),'P1 rows')
    for x in c:
        ensure(x['single']+sum(x[s+'_rows'] for s in ['two','three','rms','rings','kept'])==x['rows'],'partition')
    full=np.concatenate([la['ends'],np.array(extra).reshape(-1,2,3)])
    group=clusters(full,list(la['refs'])+refs,3,.08)
    ensure(np.array_equal(group[:len(la['ends'])],la['groups']),'P1 groups')
    return [dict(d) for d in c],full,group,np.array([0]*len(la['ends'])+cats,dtype=int)
def inspect_image(blob,old):
    im=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_GRAYSCALE)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(im)[0]
    x=lines.reshape(-1,2,2).astype(float) if lines is not None else np.empty((0,2,2))
    length=norm(x[:,1]-x[:,0])
    keep=length>=.02*np.linalg.norm(old['size'])
    ensure(len(x)==old['counts'][0] and np.array_equal(x[keep],old['lines'][old['types']==0]),'P1 LSD')
    short=x[(~keep)&(length>1e-10)]
    L=np.concatenate([old['lines'],short])
    g=clusters(L,None,3,3)
    ensure(np.array_equal(g[:len(old['lines'])],old['groups']),'P1 targets')
    v=L[:,1]-L[:,0]
    return L,g,len(old['lines']),[len(x),int(keep.sum()),len(short),len(old['lines'])-int(keep.sum())],unit(v),norm(v)
def matches(y,K,L,m,d,ll):
    if not len(y) or not len(L):return (np.empty(0,int),np.empty(0,int))
    src=[];dst=[]
    for offset in range(0,len(y),48):
        a=y[offset:offset+48]
        i,j=np.where(np.max(abs(a@m.T),axis=1)<=np.sin(.25*D))
        x=project(a[i],K)
        align=abs((unit(x[:,1]-x[:,0])*d[j]).sum(1))
        u=((x-L[j,:1])*d[j,None,:]).sum(2)
        over=np.minimum(u.max(1),ll[j])-np.maximum(u.min(1),0)
        keep=(align>=np.cos(12*D))&(over>=.25*np.maximum(1.e-10,np.minimum(np.ptp(u,axis=1),ll[j])))
        src.extend((offset+i[keep]).tolist());dst.extend(j[keep].tolist())
    return np.array(src,int),np.array(dst,int)
def max_card(i,j):
    if not len(i):return 0
    a=csr_matrix((np.ones(len(i)),(i,j)),shape=(int(i.max())+1,int(j.max())+1))
    return int((maximum_bipartite_matching(a,perm_type='column')>=0).sum())
def anchor(scan,pic,K,M,X):
    _,ends,sg,cat=scan
    L,tg,nt,_,d,ll=pic
    W=np.asarray(X)@M
    a=unit(ends@W[:3,:3].T+W[:3,3])
    inside,z=clip(a,K);span=angle(z[:,0],z[:,1])
    ix=np.flatnonzero(inside&(span>1.e-8))
    newa=cat[ix];old=newa==0
    valid=(angle(a[ix,0],a[ix,1])>=1.5*D)&(span[ix]>=D)
    i,j=matches(z[ix],K,L,normal(rays(L,K)),d,ll)
    group=sg[ix]
    rows=[]
    # Primary inventory, append D/I rejects, append short LSD, append both,
    # count pre-angular support of original and appended primitives as an accounting cross-check.
    for mask,target in [(old&valid,nt),(valid,nt),(old&valid,len(L)),(valid,len(L)),
                        (old,nt),(np.ones(len(ix),bool),nt),(np.ones(len(ix),bool),len(L))]:
        take=mask[i]&(j<target)
        x,y=i[take],j[take]
        rows.append([int(mask.sum()),len(np.unique(group[mask])),len(np.unique(x)),len(x),max_card(group[x],tg[y])])
    cats=[]
    for code in range(5):
        f=(newa==code)
        def n(keep):return len(np.unique(i[keep]))
        cats.append([int(f.sum()),int((f&valid).sum()),n(f[i]&valid[i]&(j<nt)),n(f[i]&valid[i]),n(f[i]&(j<nt))])
    return [rows,cats]
def do_all(task):
    i,t,l,las_blob,pictures=task
    try:
        scan=inspect_scan(las_blob,l)
        out=[]
        for old,b,K,M,poses in pictures:
            pic=inspect_image(b,old)
            out.append([pic[3],[anchor(scan,pic,np.array(K),np.array(M),X) for X in poses]])
        return [i,t,scan[0],out]
    except BaseException as ex:
        lines='.'.join(str(f.lineno) for f in traceback.extract_tb(ex.__traceback__)[-4:])
        raise ValueError(f'{i}.{t} '+type(ex).__name__+' '+lines+' '+str(ex)[:15].replace('/','-')) from None
def execute(job):
    from frontjob import read,version
    ensure(job['versions']==version(),'environment')
    start=time.monotonic();rows=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool,ThreadPoolExecutor(10) as net:
        for i,scene in enumerate(job['inputs']):
            front=[read(b) for b in net.map(fetch,scene['cache'])]
            ensure(len(front)==7 and all(len(x)==40 for x in front),'tape')
            futures=[]
            for t in range(40):
                data=list(net.map(fetch,[v[t] for v in scene['raw']]))
                pictures=[(front[k][t],data[k],*scene['packets'][t][k][:2],scene['anchors'][k]) for k in range(6)]
                futures.append(pool.submit(do_all,(i,t,front[6][t],data[6],pictures)))
                if len(futures)>=6 or t==39:
                    while len(futures)>=(1 if t==39 else 6):rows.append(futures.pop(0).result())
                    if len(rows)%5==0:progress(job,'counting',n=len(rows),elapsed=time.monotonic()-start)
    ensure(len(rows)==80,'scans')
    return dict(spec=job['spec'],versions=version(),reports=rows,seconds=time.monotonic()-start)

