"""Mixed one-to-one and temporal votes, independent of the initialization label."""
import numpy as np
from queries import assignment,cluster
from engine import obs,anglemax
from propose import unit,norm,D,exp
from weak_reference import geometry_score
from cloudio import ensure

def split(e,n):
    return np.split(e[:,1:],np.searchsorted(e[:,0],np.arange(1,n)))
def measure(f,U,domain='all'):
    # Line rows have the original ten columns, including rejected competitors.
    # Point rows store [hypothesis,source,target,distance,tangent_error].
    out={}
    if domain!='weak':
        st,_,lines=obs(f.line,U)
        out.update(status=st,lines=lines)
    if domain!='lines':
        mask,arcs=f.canny.edges(U,f.a,f.v,f.K)
        out.update(visible=mask,canny=arcs)
        if domain!='weak':
            out['segments']=f.seg.edges(U,f.a,f.v,f.K)[1]
    return out
def matches(f,data,n,domain):
    # Merged graph rows: source group, target group, type (0 line), primitive,
    # target primitive, source family, quality, alpha*beta, reserved source.
    nl=len(f.line.m)
    empty=[None]*n
    lines=empty if domain=='weak' else split(data['lines'],n)
    arcs=empty if domain=='lines' else split(data['canny'],n)
    seg=split(data['segments'],n) if domain=='all' else empty
    results=[]
    for h,(line,arc,s) in enumerate(zip(lines,arcs,seg)):
        blocks=[]
        if line is not None and len(line):
            e=line[(line[:,2].astype(int)&1)!=0]
            i,j=e[:,:2].astype(int).T
            a=(f.line.src[i]==3).astype(int)
            q=np.exp(-.5*((e[:,5]/(.25*D))**2+(e[:,6]/(12*D))**2+(1-e[:,7])**2))
            blocks.append(np.column_stack([f.line_group[i],f.target[j],np.zeros(len(i)),i,j,a,q,
                                           np.where(a==1,.65,1.)*f.beta[j],np.zeros(len(i))]))
        for e,off in ((s,0),(arc,nl)):
            if e is None or not len(e):continue
            i,j=e[:,:2].astype(int).T;j=j+off
            a=f.family[i].copy()
            a[data['visible'][h,i]==1]=3
            q=np.exp(-.5*((e[:,2]/(.25*D))**2+(e[:,3]/(15*D))**2))
            target=f.chain[j-nl] if domain=='weak' else f.target[j]
            blocks.append(np.column_stack([f.group[i],target,np.ones(len(i)),i,j,a,q,
                              np.array([1.,.65,.25,.10])[a]*f.beta[j],f.hold[i]]))
        if not blocks:
            results.append(np.empty((0,9)));continue
        b=np.concatenate(blocks)
        b=b[np.lexsort((b[:,4],b[:,3],b[:,2]))]
        sel=assignment(b[:,:2],b[:,6]);b=b[sel]
        results.append(b[np.lexsort((b[:,1],b[:,0]))])
    return results

def rows(f,m):
    i,j=m[:,3:5].astype(int).T
    line=m[:,2]==0
    a=np.zeros((len(m),2,3));p=np.empty((len(m),3))
    a[line]=f.line.a[i[line]];p[line]=f.line_center[i[line]]
    a[~line,0]=f.a[i[~line]];p[~line]=f.p[i[~line]]
    return a,f.m[j],p

def linear(a,m,U):
    b=a@U.T;j=np.cross(b,m[:,None])
    return j,(b*m[:,None]).sum(2),np.sum(j*j,axis=(1,2))
def score(window,U,match,flavors):
    size=len(window);a,m,p=map(np.concatenate,zip(*(rows(f,x) for f,x in zip(window,match))))
    e=np.concatenate(match)
    frame=np.repeat(np.arange(size),[len(v) for v in match])
    J,r,s=linear(a,m,U)
    ok=s>1e-12
    J,s,a,m,p,e,frame=(v[ok] for v in (J,s,a,m,p,e,frame))
    c,count=cluster(frame,unit(p)@U.T,m,norm(p))
    H=J.transpose(0,2,1)@J/s[:,None,None]
    cl=np.array([8.,6.,4.,1.])
    idx=4*frame+e[:,5].astype(int)
    cost=float(np.mean(-2*np.log(e[:,6]))) if len(e) else np.inf
    out={}
    for mode in flavors:
        raw=e[:,6] if mode=='U' else e[:,6]*e[:,7]
        high=np.zeros(count);np.maximum.at(high,c,raw)
        mass=raw*high[c]/np.bincount(c,raw)[c]
        w=mass*np.minimum(1.,cl[idx%4]/np.bincount(idx,mass)[idx])/size
        info=np.einsum('i,ijk->jk',w,H);eig=np.maximum(0,np.linalg.eigvalsh(info))
        value=float(w.sum());geom=float(geometry_score(info))
        out[mode]=dict(cost=cost,clusters=count,total=value,geo=geom,eig=eig,n=len(w),
                    current=float(w[frame==size-1].sum()),audit=float(w[e[:,8]>0].sum()),
                    largest=float(high.max(initial=0.)),a=a,m=m,w=w,frame=frame,c=c,edges=e)
    return out

def rank(arm,poses,stats):
    geom=arm=='G';key='geo' if geom else 'total'
    values=np.array([z[key] for z in stats]);cost=np.array([z['cost'] for z in stats])
    order=np.lexsort((np.arange(len(stats)),-poses.trace(axis1=1,axis2=2),cost,-values))
    flat=poses.reshape(-1,9)
    labels=np.full(len(order),-1,'i4');leaders=[]
    for i in order:
        if labels[i]>=0:continue
        leaders.append(int(i))
        labels[(labels<0)&(flat@flat[i]>1+2*np.cos(.5*D))]=i
    top=leaders[0];next_id=leaders[1] if len(leaders)>1 else -1
    runner=values[next_id] if next_id>=0 else 0.
    gap=1.-runner/values[top] if values[top]>0 else 0.
    z=stats[top];eig=z['eig']
    reason='ok'
    if values[top]<=0 or z['clusters']<3:reason='support'
    elif eig[2]<=0 or eig[0]/eig[2]<1e-4:reason='rank'
    elif gap<.05:reason='margin'
    return dict(rank=order,peaks=labels,leader=top,runner=next_id,gap=float(gap),reason=reason,
                table=np.array([[v['total'],v['geo'],v['cost'],v['clusters'],v['n'],v['current'],v['audit'],v['largest'],*v['eig']] for v in stats]))

def polish(window,U,z,arm,domain):
    Q=U;steps=[];mode='U' if arm=='U' else 'C';metric='geo' if arm=='G' else 'total'
    def result(code,extra=None):
        return (Q if code=='ok' else U),dict(code=code,steps=np.asarray(steps),post=extra)
    for _ in range(3):
        J,r,s=linear(z['a'],z['m'],Q)
        if np.any(s<=1e-12):return result('degenerate')
        w=np.sqrt(z['w']/s)[:,None]
        d,_,rank,_=np.linalg.lstsq((J*w[:,:,None]).reshape(-1,3),(-r*w).ravel(),rcond=1e-10)
        if rank!=3:return result('rank')
        d*=min(1.,.5*D/max(1e-15,norm(d)));Q=exp(d)@Q;steps.append(Q)
        if anglemax(Q)>18+1e-12:return result('range')
        if norm(d)<1.e-12:break
    raw=[measure(f,Q[None],domain) for f in window]
    pairs=[matches(f,v,1,domain)[0] for f,v in zip(window,raw)]
    b=score(window,Q,pairs,[mode])[mode]
    code='ok'
    if b['clusters']<z['clusters']:code='support'
    elif b['cost']>z['cost']+1e-12:code='cost'
    elif b[metric]+1e-12<z[metric]:code='score'
    return result(code,dict(raw=raw,edges=b['edges'],w=b['w'],frame=b['frame'],c=b['c'],
                       stats=np.array([b['clusters'],b['cost'],b['total'],b['geo'],*b['eig']])))
