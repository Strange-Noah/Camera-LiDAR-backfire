"""Post hoc attrition accounting for the frozen P1 tapes. No new pose, no scoring or fitting.
Inputs are already archived front-end outputs and all anonymous per-event ledgers.
"""
from bench import *
from propose import rays,normal,angle
from collections import Counter
from scipy.spatial import cKDTree
import numpy as np
from cloudio import ensure
from features import D,norm,unit
def clip(pts,K):
    # Independent clipping in homogeneous camera coordinates. pts are unit rays.
    u=pts@K.T
    x,y,z=np.moveaxis(u,-1,0)
    c=np.stack([z-1.e-9,x,y,1599*z-x,899*z-y],2)
    a,b=c[:,0],c[:,1]
    reject=((a<0)&(b<0)).any(1)
    f=np.divide(a,a-b,out=np.zeros_like(a),where=a!=b)
    l=np.max(np.where(a<0,f,0),axis=1)
    h=np.min(np.where(b<0,f,1),axis=1)
    t=np.stack([l,h],1)
    p=unit(pts[:,0,None,:]+(pts[:,1,None,:]-pts[:,0,None,:])*t[:,:,None])
    return (~reject)&(l<h),p
def mask_groups(mask,g):
    if not len(g):return np.empty((len(mask),0),bool)
    # Source ids are dense for one observation only.
    if int(g.max())+1==len(g):return mask
    out=np.zeros((int(g.max())+1,len(mask)),bool)
    np.logical_or.at(out,g,mask.T)
    return out.T
def n_unique(x):return len(np.unique(x))
def nf(v):return [int(i) for i in v]
def anchor_metrics(la,pic,X,obsrow,st,idx):
    K,M,_,_=obsrow
    K=np.array(K);W=np.array(X)@np.array(M)
    a=unit(la['ends']@W[:3,:3].T+W[:3,3])
    visible,p=clip(a,K)
    arc=angle(a[:,0],a[:,1]);span=angle(p[:,0],p[:,1])
    full=visible&(arc>=1.5*D)
    valid=full&(span>=D)
    mask=np.zeros(len(a),bool);mask[idx]=st[:,0]>=0
    ensure(np.array_equal(valid,mask),'visibility mismatch')
    order=np.flatnonzero(valid);z=p[valid];g=la['groups']
    O=la['E']@W[:3,:3].T+W[:3,3]
    xy=project(O,K)
    orphan=(O[:,2]>0)&(xy>=0).all(1)&(xy<pic['size']).all(1)
    m=[len(a),int(visible.sum()),int(full.sum()),len(order),n_unique(g[visible]),n_unique(g[full]),
       n_unique(g[valid]),len(O),int(orphan.sum()),int((orphan&(norm(la['Ed'])>0)).sum()),
       len(pic['xy']),len(pic['lines']),n_unique(pic['groups'])]
    families=[nf(np.bincount(la['types'][u],minlength=3)) for u in [slice(None),visible,full,valid]]
    # Count all intersections of the three conditions against the *same* target.
    # 1 endpoint-to-plane, 2 projected tangent, 4 longitudinal overlap.
    L=pic['lines'];v=L[:,1]-L[:,0];u=unit(v)
    j=normal(rays(L,K))
    uv=project(z,K)
    ep=np.max(abs(z@j.T),axis=1)<=np.sin(.25*D)
    et=abs(unit(uv[:,1]-uv[:,0])@u.T)>=np.cos(12*D)
    s=np.einsum('isjd,jd->isj',uv[:,:,None,:]-L[None,None,:,0],u)
    over=np.minimum(s.max(1),norm(v))-np.maximum(s.min(1),0)
    ov=over>=.25*np.maximum(1e-10,np.minimum(np.ptp(s,axis=1),norm(v)))
    bits=ep.astype('i1')+2*et+4*ov
    hits=np.stack([((bits&k)==k).any(1) for k in range(8)])
    ensure(np.array_equal((bits==7).sum(1),st[st[:,0]>=0,0]),'admission mismatch')
    families.append(nf(np.bincount(la['types'][order[hits[-1]]],minlength=3)))
    # Nine fixed equal-pixel-spacing probes per valid visible segment. These are
    # diagnostics of nearby contrast, not votes or physical correspondences.
    if len(z) and len(pic['xy']):
        if 'sphere' not in pic:pic['sphere']=cKDTree(rays(pic['xy'].astype(float),K))
        probes=uv[:,0,None]+(uv[:,1,None]-uv[:,0,None])*np.linspace(.1,.9,9)[None,:,None]
        pp=rays(probes,K).reshape(-1,3)
        near=pic['sphere'].query_ball_point(pp,2*np.sin(.125*D))
        tan=unit(uv[:,1]-uv[:,0])
        pos=np.array([bool(len(q)) for q in near]).reshape(-1,9)
        orient=np.array([bool(len(q)) and np.any(abs(pic['normal'][q]@tan[i//9])<=np.sin(12*D)) for i,q in enumerate(near)]).reshape(-1,9)
    else:pos=orient=np.zeros((len(z),9),bool)
    support=[len(z),int(pos.sum()),int(orient.sum()),int((pos.sum(1)>=5).sum()),int((orient.sum(1)>=5).sum()),
        int(((orient.sum(1)>=5)&~hits[-1]).sum())]
    return m,families,nf(hits.sum(1)),support
def path(w,k,state):
    # stage counters. Distinct sides use (observation, group id).
    for t in w:ensure(len(t['src'])>=k,'domain')
    vs=sum(t['visible'][:k] for t in w);matched=sum(t['src'][:k] for t in w)
    assigned=sum(t['assigned'][:k] for t in w)
    S=sum(t['S'] for t in w);T=sum(t['T'] for t in w)
    cap=sum(min(t['S'],t['T']) for t in w)
    pool=sum(n_unique(np.where(t['support'][:k])[1]) for t in w)
    leader=state['leader'];score=int(assigned[leader]);reason=state['reason']
    ensure(np.array_equal(state['count'],assigned),'saved count')
    viscap=sum(np.minimum(t['visible'][:k],t['T']) for t in w)
    if cap<3:failure='both' if S<3 and T<3 else 'source' if S<3 else 'target' if T<3 else 'different_frames'
    elif viscap.max()<3:failure='view'
    elif pool<3:failure='too_few_matching_sources'
    elif matched.max()<3:failure='incompatible_poses'
    elif assigned.max()<3:failure='target_conflict'
    elif score<3:failure='ranking'
    else:failure=reason
    ensure((reason=='support')==(score<3),'support flag')
    return [failure,S,T,cap,int(vs.max()),int(viscap.max()),pool,int(matched.max()),int(assigned.max()),score,
        int(assigned[0]),int(vs[0]),int(matched[0]),int(np.count_nonzero(assigned>=3)),int(state['moved'])]
def one(o):
    try:
        tic=now()
        laser,pic=[front(*v) for v in o['inputs']]
        b=fetch(o['file']);led=Ledger();results=[]
        for t,row in enumerate(frames(b)):
            if t==0:anchor=row['anchor']
            U=row['U'];k=row['k'];states=row['states']
            ensure(np.array_equal(U[0],np.eye(3)),'anchor is absent')
            led.by.pop(t-5,None)
            w=[]
            for ti,item in zip(range(max(0,t-4),t+1),row['tallies'],strict=True):
                src=results[ti][0] if ti<t else row['source']['sg']
                f=type('Observation',(),{'t':ti})()
                _,(st,sums,e)=led.access(f,U,item)
                valid=mask_groups(st[:,:,0]>=0,src);eligible=mask_groups(st[:,:,0]>0,src)
                g=sums[:,1,0].astype('i4')
                ensure(np.all(g<=eligible.sum(1)),'more assigned')
                d=dict(S=n_unique(src),T=n_unique(pic[ti]['groups']),visible=valid.sum(1),
                    support=eligible,src=eligible.sum(1),assigned=g)
                w.append(d)
            m=anchor_metrics(laser[t],pic[t],anchor['X'],anchor['packet'][t],st[0],row['source']['idx'])
            # Distinct poses generated before and after the proposal cap.
            p=row['source']['pairs']
            proposal=[k,len(U),len(row['local']),len(row['cross']),len(row['source']['slots']),len(p),
                n_unique(p[:,0]),n_unique(p[:,1]),len(src),int((st[:k,:,0]>0).max(axis=0).sum()),
                int(np.max((st[:k,:,0]>0).sum(1))),int(sums[0,1,0]),int(sums[:k,1,0].max())]
            u=path(w[-1:],k,states['V2'])
            v=path(w,len(U),states['V3'])
            j=path(w,k,states['V3-current-pool'])
            # At the recorded anchor, are already compatible source-target pairs available to propose?
            a0=[int(bool(np.any(w[-1]['assigned'][:k]>=q))) for q in (1,2,3)]
            pairs=e[(e[:,0]==0)&((e[:,3].astype(int)&1)>0),1:3].astype(int)
            slots=row['source']['slots']
            choices=set(map(tuple,p.tolist()))
            chosen=np.asarray([tuple(x) in choices for x in pairs.tolist()],bool)
            a0.extend([len(pairs),n_unique(pairs[:,0]),n_unique(pairs[np.isin(pairs[:,0],slots),0]),
                       n_unique(pairs[chosen,0]),int(np.sum(chosen))])
            ensure(a0[4]==m[2][-1],'anchor sources')
            ensure(u[8]==proposal[12],'count')
            results.append((src,[u,v,j,proposal,*m,a0]))
        ensure(len(results)==40,'length')
        return dict(i=o['i'],j=o['j'],file=digest(b),frames=[v for _,v in results],wall=now()-tic)
    except BaseException as ex:
        at='.'.join(str(f.lineno) for f in traceback.extract_tb(ex.__traceback__)[-4:])
        raise ValueError(str(o['j'])+' '+type(ex).__name__+' '+at+' '+str(ex)[:18].replace('/','-')) from None
def execute(job):
    import frontjob
    t=now();tasks=job['tasks']
    ensure(frontjob.version()==job['versions'],'versions')
    ensure(len(set((x['i'],x['j']) for x in tasks))==len(tasks)==168,'coverage')
    results=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        todo=[pool.submit(one,x) for x in tasks]
        for f in as_completed(todo):
            try:results.append(f.result())
            except BaseException:
                for fu in todo:fu.cancel()
                raise
            if len(results)%12==0 or len(results)==1:progress(job,'trace',done=len(results),elapsed=now()-t)
    return dict(spec=job['spec'],version=frontjob.version(),reports=results,wall=now()-t)

