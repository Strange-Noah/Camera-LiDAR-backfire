"""Voting and exact fixed-anchor replay. The winner is never fed into proposal generation."""
import ctypes,os,subprocess,tempfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from propose import D,norm,unit,exp,rv,project,View,hypotheses,RMAX
from cloudio import ensure,digest,enc
ROOT=Path(__file__).parent.resolve()
MODES=['V0','V1','V1G','V2','V3','NN-fixed','V3-current-pool']
def setup():
    global native
    if 'native' in globals():return
    with tempfile.TemporaryDirectory() as d:
        path=str(Path(d)/'tally.so')
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared','-ffp-contract=off',str(ROOT/'tally.cpp'),'-o',path],check=True)
        native=ctypes.CDLL(path).tally
        native.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*11+[ctypes.c_longlong]
        native.restype=ctypes.c_longlong
def obs(view,R):
    setup()
    n=len(R);ns=view.S;nt=len(view.m)
    status=np.empty((n,ns,3),'i4')
    sums=np.zeros((n,3,8))
    v=view.lines[:,1]-view.lines[:,0]
    tgt=np.column_stack([view.lines[:,0],unit(v),norm(v)])
    capacity=max(32,n*min(12,ns))
    while True:
        edges=np.empty((capacity,10))
        arg=[np.ascontiguousarray(q,dtype='f8' if i<5 or i>8 else 'i4') for i,q in enumerate(
          [view.K,R,view.a,view.m,tgt,view.sg,view.tg,view.fixed,status,sums,edges])]
        sums.fill(0)
        total=native(n,ns,nt,0,*[q.ctypes.data for q in arg],capacity)
        ensure(total>=0,'native matching')
        if total<=capacity:break
        capacity=total
    return status,sums,edges[:total].copy()
def mat(stats):
    return stats[...,np.array([[2,3,4],[3,5,6],[4,6,7]])]
def labels(edges,which,h):
    return edges[(edges[:,0]==h)&((edges[:,3].astype(int)&(2<<which))!=0),1:3].astype(int)
def assignments(view,ids,R):
    i,j=ids.T
    p=view.a[i]@R.T
    m=view.m[j,None,:]
    J=np.cross(p,m)
    b=(p*m).sum(-1)
    return J,b
def matchsum(frames,rr,which):
    vals=[];res=[]
    for f in frames:
        _,stats,edges=obs(f,rr[None])
        vals.append(stats[0,which]);res.append(edges)
    return np.asarray(vals),res
def anglemax(r):
    return np.linalg.norm(rv(r))/D
def refine(frames,R,corr):
    a=[];m=[];weights=[]
    for f,p in zip(frames,corr):
        if len(p):
            i,j=p.T
            a.append(f.a[i]);m.append(f.m[j]);weights.extend([1./f.N if len(frames)>1 else 1.]*len(i))
    if not a:return None,[]
    a=np.concatenate(a);m=np.concatenate(m)[:,None,:];weight=np.sqrt(weights)[:,None]
    steps=[]
    for _ in range(3):
        v=a@R.T
        J=(np.cross(v,m)*weight[...,None]).reshape(-1,3)
        d=(-(v*m).sum(-1)*weight).ravel()
        step,_,rank,_=np.linalg.lstsq(J,d,rcond=1.e-10)
        if rank<3:return None,steps
        step=step*min(1.,.5*D/max(1.e-15,float(norm(step))))
        R=exp(step)@R
        steps.append(R)
        if norm(step)<1.e-12:break
    return R,steps
def fixed_fit(v):
    i=np.flatnonzero(v.fixed>=0)
    i=i[(v.a[i,:,2]>0).all(1)]
    if len(set(v.sg[i]))<3:return None,dict(reason='support')
    j=v.fixed[i];n=v.n[i];m=v.m[j]
    m=m*np.where((n*m).sum(-1)>=0,1.,-1.)[:,None]
    l,_,r=np.linalg.svd(m.T@n)
    R=l@np.diag([1.,1.,np.linalg.det(l@r)])@r
    z=dict(coarse=R,ids=np.column_stack([i,j]))
    if anglemax(R)>18:return None,{**z,'reason':'range'}
    Q,steps=refine([v],R,[z['ids']]);z['steps']=np.array(steps)
    if Q is None:return None,{**z,'reason':'rank'}
    pre,ep=matchsum([v],R,2)
    if anglemax(Q)>18:Q=R
    post,pairs=matchsum([v],Q,2)
    if post[0,0]<pre[0,0] or (post[0,0]==pre[0,0] and post[0,1]>pre[0,1]):Q=R;post,pairs=pre,ep
    z.update(pre=pre,post=post,edges=pairs[0])
    if len(set(v.sg[labels(pairs[0],2,0)[:,0]]))<3:return None,{**z,'reason':'support_after'}
    return Q,{**z,'reason':'ok'}
def verifier(f,R):
    # E is a tie-break only. Quantized orientation nearest Canny edge with angular tolerance.
    good=(norm(f.ed)>0)
    if not good.any():return 0.
    z=f.e[good]@R.T
    uv=project(z,f.K); valid=(z[:,2]>0)&(uv>=0).all(1)&(uv<f.size).all(1)
    if not valid.any():return 0.
    tang=unit(project((f.e[good]+f.ed[good]*.01)@R.T,f.K)-uv)[valid]
    uv=uv[valid];cells=(uv/f.size*[4,3]).astype(int)@[1,4]
    pic=f.auxdata
    if 'tree' not in pic:pic['tree']=cKDTree(pic['xy'])
    hits=np.zeros(len(uv))
    from propose import rays
    dirs=rays(uv,f.K)
    for h,idx in enumerate(pic['tree'].query_ball_point(uv,25)):
        if len(idx):
            u=rays(pic['xy'][idx],f.K)
            hits[h]=np.any((u@dirs[h]>=np.cos(.25*D))&(abs(pic['normal'][idx]@tang[h])<=np.sin(15*D)))
    return float(np.mean([hits[cells==c].mean() for c in np.unique(cells)]))
def modes(U,score,cost,frames):
    order=np.lexsort((np.arange(len(U)),-U.trace(axis1=1,axis2=2),cost,-score))
    aux={}
    if len(order)>1 and score[order[0]]>0:
        top=order[0]
        mask=(score==score[top])&(cost==cost[top])
        if mask.sum()>1:
            ids=np.flatnonzero(mask)
            for j in ids:aux[str(j)]=float(np.mean([verifier(f,U[j]) for f in frames]))
            order[:len(ids)]=sorted(order[:len(ids)],key=lambda j:-aux[str(j)])
    # Greedy nonmaximum suppression, then assign each point to the nearest earlier center.
    centers=[];peak=np.full(len(U),-1,'i4');flat=U.reshape(-1,9)
    if len(U):
        sim=flat@flat.T
        active=np.ones(len(U),bool)
        for h in order:
            if not active[h]:continue
            centers.append(int(h));active[sim[h]>1+2*np.cos(.5*D)]=False
        peak=np.array(centers,dtype='i4')[np.argmax(sim[:,centers],axis=1)]
    return order,peak,centers,aux
def summarize(window,tallies,which,gamma,k):
    S=np.stack([t[1][:k,which] for t in tallies])
    denom=np.array([max(1,f.S) if which!=1 else f.N for f in window])
    Z=(S/denom[:,None,None]).mean(0)
    cost=S[:,:,1].sum(0)/np.maximum(1,S[:,:,0].sum(0))
    H=mat(Z); eig=np.linalg.eigvalsh(H)
    q=np.maximum(0,3*eig[:,0]/(eig.sum(1)+1.e-12))
    return Z,cost,eig,Z[:,0]*(1+gamma*q),S[:,:,0].sum(0)
def tally_rule(window,U,tallies,which,gamma,cache):
    k=len(U)
    Z,cost,eig,score,num=summarize(window,tallies,which,gamma,k)
    order,peak,centers,aux=modes(U,score,cost,window)
    h=centers[0];runner=centers[1] if len(centers)>1 else -1
    gap=1.-(score[runner]/score[h] if runner>=0 and score[h]>0 else 0.)
    out=dict(rank=order,peaks=peak,leader=h,runner=runner,aux=aux,gap=float(gap),score=score,
             costs=cost,eig=eig,count=num)
    if num[h]<3:return None,{**out,'reason':'support'}
    corr=[labels(t[2],which,h) for t in tallies]
    groups=sum(len(set(f.sg[a[:,0]])) for f,a in zip(window,corr))
    out['n_groups']=groups
    if groups<3:return None,{**out,'reason':'groups'}
    if gap<.05:return None,{**out,'reason':'margin'}
    if eig[h,-1]<=0:return None,{**out,'reason':'rank'}
    idx=(len(window),which,h)
    if idx in cache:
        Q,p=cache[idx]
    else:
        R=U[h]
        Q,steps=refine(window,R,corr)
        p=dict(steps=np.array(steps))
        if Q is None:return None,{**out,**p,'reason':'rank'}
        if anglemax(Q)>18:Q=R;p['reject_refine']='range'
        post,edges=matchsum(window,Q,which)
        p.update(post=post,edges={str(i):e for i,e in enumerate(edges)})
        count=post[:,0].sum()
        if (count<num[h] or (count==num[h] and post[:,1].sum()>cost[h]*count+1.e-12)
            or sum(len(set(f.sg[labels(e,which,0)[:,0]])) for f,e in zip(window,edges))<3):
            Q=R;p['reject_refine']='support_or_cost'
        cache[idx]=Q,p
    return Q,{**out,**p,'reason':'ok'}
def decide(window,U,count,tallies):
    cache={};states={}
    for label in MODES:
        if label=='V0':r,info=fixed_fit(window[-1])
        else:
            w=label in ('V3','V3-current-pool')
            ix=0 if label=='V1' else 2 if label=='NN-fixed' else 1
            gamma=.20 if label in ('V2','V3','V3-current-pool') else 0.
            r,info=tally_rule(window if w else window[-1:],U if label=='V3' else U[:count],
                  tallies if w else tallies[-1:],ix,gamma,cache)
        states[label]=dict(**info,choice=r)
    return states
def publish(states,prev):
    for mode,z in states.items():
        r=prev[mode] if z['choice'] is None else z['choice']
        z.update(previous=prev[mode],output=r,moved=bool(norm(r.ravel()-prev[mode].ravel())>1e-12))
        prev[mode]=r
def new_state():return {k:np.eye(3) for k in MODES}

