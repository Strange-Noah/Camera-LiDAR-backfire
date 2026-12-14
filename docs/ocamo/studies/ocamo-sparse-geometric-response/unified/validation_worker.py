import numpy as np
from scipy.stats import rankdata
from scipy.spatial.transform import Rotation
from time import perf_counter as clock

def weights(s,mode,lam=.25):
    s=np.asarray(s,float)
    u=np.ones_like(s)
    if mode=='A' or len(s)<2 or not np.isfinite(s).all() or np.ptp(s)<1e-12:return u
    assert 0<=lam<1
    if mode=='C':
        a=np.maximum(s,0)
        return a/a.mean() if a.mean()>0 else u
    z=(s-s.mean())/max(1e-8,s.std())
    if mode=='F':
        a=np.exp(z-z.max())
        return a/a.mean()
    b=rankdata(s) if mode=='E' else np.tanh(z)
    b=b-b.mean()
    return u+(-1 if mode=='G' else 1)*lam*b/max(1.,abs(b).max())

def exchange(d,pool,k,seed,space,rng):
    if len(pool)<k:return None
    best=-np.inf
    for init in [seed,rng.choice(pool,k,replace=False),space]:
        ids=init.copy()
        total=d[ids].sum(0)
        for _ in range(8):
            j=total.argmin()
            drops=ids[np.argsort(d[ids,j])[:6]]
            options=np.setdiff1d(pool,ids)
            add=options[np.argsort(-d[options,j])[:12]]
            if not len(add):break
            margins=(total+d[add,None,:]-d[drops][None,:,:]).min(2)
            a,b=np.unravel_index(margins.argmax(),margins.shape)
            if margins[a,b]<=total.min()+1e-12:break
            total+=d[add[a]]-d[drops[b]]
            ids[ids==drops[b]]=add[a]
        if total.min()>best:best=total.min();winner=ids.copy()
    return winner

def balanced(order,bins,k):
    _,a=np.unique(bins[order],return_index=True)
    key=np.ones(len(order));key[a]=0
    return order[np.argsort(key,kind='stable')[:k]]

def jac(x,uv,K):
    v=(K[:2]-uv[:,:,None]*K[2])/(x@K[2])[:,None,None]
    return np.cross(v,x[:,None,:])

def local(f,theta,project,steps,mode):
    R=Rotation.from_rotvec(theta)
    stats=dict(query=0,certified=0,visible=0,check_s=0.,refresh_s=0.,verify=0,accepted=0,peak_cache=0)
    n=len(f.points)
    base=np.full((n,2),np.inf);radius=np.zeros(n);edges=np.zeros((n,10,2))
    def evaluate(R):
        x=R.inv().apply(f.points);uv,valid=project(x,f.intrinsic,*f.image_size)
        ids=np.flatnonzero(valid)
        t=clock()
        hit=np.linalg.norm(uv[ids]-base[ids],axis=1)<radius[ids] if mode!='A' else np.zeros(len(ids),bool)
        miss=ids[~hit]
        stats['check_s']+=clock()-t
        stats['certified']+=int(hit.sum());stats['visible']+=len(ids)
        t=clock()
        if len(miss):
            dist,idx=f.tree.query(uv[miss],k=11 if mode!='A' else 10)
            stats['query']+=1
            edges[miss]=f.tree.data[idx[:,:10]]
            if mode!='A':
                base[miss]=uv[miss]
                radius[miss]=np.maximum(0,(dist[:,10]-dist[:,9])/2-1e-9)
        stats['refresh_s']+=clock()-t
        res=uv[ids,None]-edges[ids]
        a=f.weights[ids,None]*np.exp(-(res**2).sum(2)/162)
        return -a.sum(),x[ids],uv[ids],res,a
    start=clock()
    state=evaluate(R)
    stats['initial']=float(state[0])
    path=[]
    for i in range(steps):
        loss,x,u,r,a=state
        if not len(x):break
        J=jac(x,u,f.intrinsic)
        H=np.einsum('nij,nik,n->jk',J,J,a.sum(1)/162)
        b=np.einsum('nij,ni->j',J,np.einsum('nm,nmi->ni',a/162,r))
        mu=max(1e-8,np.trace(H)*1e-4)
        step=-np.linalg.solve(H+mu*np.eye(3),b)
        step*=min(1.,.05/max(1e-12,np.linalg.norm(step)))
        for scale in [1.,.5,.25]:
            q=R*Rotation.from_rotvec(step*scale)
            if abs(q.as_rotvec()).max()>LIMIT:continue
            candidate=evaluate(q);stats['verify']+=1
            if candidate[0]<loss:
                R=q;state=candidate;stats['accepted']+=1;break
        else:break
        path.append([i+1,R.as_rotvec().tolist(),float(state[0]),clock()-start])
    stats.update(elapsed=clock()-start,peak_cache=base.nbytes+radius.nbytes+edges.nbytes,path=path,final=float(state[0]))
    return R.as_rotvec(),stats

"""E3-T privileged replay using the frozen optical loss and real camera arrivals."""
from dataclasses import replace
import gzip
import hashlib
import json
from math import ceil
import os
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation

from online_ablation import offline_geometry
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.search import paper_tracker
from replay import bounded_replay, subset_frame
from observation_source import exact_original_loss
from phase_ii.line_b.search import LIMIT
from sgr_pilot import order
from time import perf_counter
import pybobyqa
from truncation import ranked_conditions

TIMING=('optimizer_only','kernel_ready_end_to_end','archive_to_output_end_to_end')


def execute(track,inputs,restore,check,scales,prior,camera):
    affinity=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{affinity[0]})
    cpu=next(line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
             if line.startswith('model name'))
    camera={x['token']:x for x in camera}
    geometry=[x['states'][track['camera']] for x in prior['geometry']['records'][:40]]
    origin=camera[inputs[0]['token']]['timestamp']
    timing=tuple((camera[f['token']]['timestamp']-origin)*1e-6 for f in inputs)
    radius=np.repeat(np.deg2rad([.01,.1,.5]),13)
    sizes={}
    def loader(i):
        check()
        before=monotonic()
        unit=inputs[i]
        meta,path=restore(unit['meta'],unit['npz'])
        with gzip.open(meta,'rt') as stream:
            identity=json.load(stream)
        assert (identity['scene'],identity['camera'],identity['token'])==(track['scene'],track['camera'],unit['token'])
        with np.load(path,allow_pickle=False) as z:
            ids=z['feature_id']; oracle=z['weights'][6].astype(float)
            assert z['conditions'].tolist()==[track['condition']] and len(ids)==identity['features']
            gt_loss=z['gt_loss'].reshape(-1).astype(float)
            con=z['delta'][[1,3,5],:26].reshape(39,2,len(ids)).transpose(2,0,1).astype(float)
            points=z['xyz']; edges=z['image_edge_xy']
        odd=(con[:,:,0]-con[:,:,1])/(2*radius)
        even=con.sum(axis=2)/radius**2
        q=np.column_stack((odd/np.repeat(scales['s_a'],13),even/np.repeat(scales['s_c'],13)))
        saved=prior['truncated']['frames'][i]
        assert saved['frame']==i and saved['features']==len(ids)
        hashes={(x['selector'],x['retention']):x['subset_sha256'] for x in saved['conditions']}
        ranks=ranked_conditions(ids,q,oracle,gt_loss)
        # Only frozen privileged identities and weights enter the optimizer. GT pose is unseen.
        cam=camera[unit['token']]
        geo=geometry[i]
        assert prior['geometry']['records'][i]['sample_token']==unit['token']
        assert cam['camera']==track['camera'] and cam['timestamp']==int(geo['camera_timestamp'])
        pose=np.asarray(geo['perturbed_camera2lidar'])
        evaluator=RAEE()
        frame=evaluator.prepare_frame((points-pose[:3,3])@pose[:3,:3],cam['intrinsics'],edges,cam['size'],np.ones(len(ids)),ids)
        sizes[i]=monotonic()-before
        return frame,oracle,ranks,hashes,q,con.reshape(len(ids),-1)


    from observation_source import project
    import torch
    from torch import nn
    torch.set_num_threads(1)
    saved=torch.load(prior['checkpoint'],weights_only=True,map_location='cpu')['models']
    norm={k:np.array(v) for k,v in json.loads(prior['norms'].read_bytes()).items()}
    cache=tuple(loader(i) for i in range(40))
    truth=Rotation.from_matrix(geometry[0]['injected_Q']).inv().as_rotvec()
    rows=[]
    def features(f,theta,kind):
        xyz=Rotation.from_rotvec(theta).inv().apply(f.points)
        uv,vis=project(xyz,f.intrinsic,*f.image_size)
        if not nn_cache:nn_cache.append(f.tree.query(uv[vis],k=11))
        d,nnid=nn_cache[0]
        def z(v,m,j):
            return np.where(np.isfinite(v),(v-norm[m][0,j])/norm[m][1,j],0)
        X=np.zeros((len(xyz),5 if kind=='F1' else 7 if kind=='F2' else 8))
        X[:,2]=z(xyz[:,2],'XV',0)
        X[:,4]=z((~vis).astype(float),'XV',8)
        X[vis,3]=z(d[:,10]-d[:,9],'XV',5)
        residual=uv[vis,None]-f.tree.data[nnid[:,:10]]
        X[vis,0:2]=z(residual[:,0],'XS',slice(0,2))
        if kind!='F1':
            gu=np.einsum('nk,nki->ni',np.exp(-d[:,:10]**2/162),residual)/81
            if kind=='F2':X[vis,5:]=z(gu,'XS',slice(7,9))
            else:
                dp=(gu@f.intrinsic[:2]-(gu*uv[vis]).sum(1)[:,None]*f.intrinsic[2])/(xyz[vis]@f.intrinsic[2])[:,None]
                X[vis,5:]=z(np.cross(dp,xyz[vis]),'XJ',slice(6,9))
        return torch.from_numpy(X.astype('float32')),int(vis.sum())
    from scipy.stats import kendalltau,spearmanr
    models={}
    for label,width in [('F1',5),('F2',7),('F3',8)]:
        for kind in ('BCE','rank','MLP'):
            name=label+kind
            model=nn.Sequential(nn.Linear(width,16),nn.ReLU(),nn.Linear(16,2)) if kind=='MLP' else nn.Linear(width,2)
            model.load_state_dict({k[len(name)+1:]:v for k,v in saved.items() if k.startswith(name+'.')})
            models[name]=model.eval()
    rng=np.random.default_rng(1213)
    def compact(f,ids,a):
        pos=a>0
        ids=ids[pos];a=a[pos]
        if not len(ids):return None
        return replace(f,points=f.points[ids],norms=f.norms[ids],feature_ids=f.feature_ids[ids],weights=a)
    def error(v):
        return float(np.degrees((Rotation.from_rotvec(truth).inv()*Rotation.from_rotvec(v)).magnitude()))
    for p in [.025,.05]:
        paths={}
        for i,(f,w,ranks,_,q,d) in enumerate(cache):
            check()
            n=len(w);k=ceil(n*p);rank=ranks['T2'];top=rank[:k]
            s=w*np.linalg.norm(q,axis=1)
            row=dict(frame=i,n=n,ratio=p,arms={})
            def run(key,ids,a,cost,extra=None):
                check()
                t=clock();sub=compact(f,ids,a);dt=clock()-t
                theta=paths.get(key,np.zeros(3))
                rec=dict(size=len(ids),physical=int((a>0).sum()),build_s=cost,compact_s=dt,identity=hashlib.sha256(np.asarray(ids,'<i8').tobytes()).hexdigest(),mass=float(a.sum()),extra=extra)
                row['arms'][key]=rec
                if sub is None:
                    rec.update(status='EMPTY',error=error(theta));return
                start=clock()
                best=np.inf;winner=theta.copy();calls=0
                def objective(v):
                    nonlocal best,winner,calls
                    loss=float(exact_original_loss(sub,v));calls+=1
                    if loss<best:best=loss;winner=v.copy()
                    return loss
                sol=pybobyqa.solve(objective,theta.copy(),bounds=(np.full(3,-LIMIT),np.full(3,LIMIT)),rhobeg=.05,rhoend=1e-6,maxfun=12,do_logging=False)
                paths[key]=winner
                rec.update(status=int(sol.flag),calls=calls,solver_s=clock()-start,error=error(winner),candidate=winner.tolist(),loss=best)
            x=f.points
            t=clock()
            uv,vis=project(x,f.intrinsic,*f.image_size)
            bins=np.zeros(n,int)
            bins[vis]=1+(uv[vis,0]//64).astype(int)+100*(uv[vis,1]//64).astype(int)
            project_cost=clock()-t
            corr={}
            for lab,func in [('rho',spearmanr),('tau',kendalltau)]:
                val=float(func(s[top],w[top])[0]);corr[lab]=val if np.isfinite(val) else None
            row.update(correlation=corr,visible=int(vis.sum()),score_quantile=np.quantile(s[top],[0,.1,.5,.9,1]).tolist(),oracle_quantile=np.quantile(w[top],[0,.1,.5,.9,1]).tolist())
            nn_cache=[]
            for name in ['T2',*models]:
                t=clock()
                if name=='T2':score=s;ids=top
                else:
                    feat,_=features(f,np.zeros(3),name[:2])
                    with torch.no_grad():score=models[name](feat)[:,int(p==.05)].numpy()
                    ids=order(f.feature_ids,score)[:k]
                basecost=clock()-t
                specs=[('A',0),('B',0),('C',0),('F',0),('E',.25),('G',.25)]+[('D',l) for l in (.1,.25,.5,.9)]
                for mode,lam in specs:
                    t=clock()
                    a=w[ids]/w[ids].mean() if mode=='B' and w[ids].sum()>0 else weights(score[ids],mode,lam)
                    run(name+'_'+mode+str(lam),ids,a,basecost+clock()-t)
                if name=='F2MLP':
                    t=clock();ix=balanced(order(f.feature_ids,score)[:3*k],bins,k)
                    run(name+'_spatial',ix,np.ones(k),project_cost+basecost+clock()-t)
            t=clock()
            sensitivity=np.zeros(n)
            sensitivity[vis]=np.linalg.norm(jac(x[vis],uv[vis],f.intrinsic),axis=(1,2))
            order3=np.argsort(-sensitivity,kind='stable')
            cost=clock()-t+project_cost
            for label,pool,pcost in [('PF0',np.arange(n),0.),('PF2',np.flatnonzero(vis),project_cost),('PF3',order3[:ceil(.2*n)],cost),('PF7',rng.permutation(n)[:ceil(.2*n)],0.)]:
                t=clock()
                restricted=rank[np.isin(rank,pool)];seed=restricted[:k]
                inter=top[np.isin(top,pool)]
                detail=dict(pool=len(pool),visible=int(vis[pool].sum()),recall=len(inter)/k,prefilter_s=pcost)
                if label!='PF0':
                    run(label+'A',inter,np.ones(len(inter)),pcost,detail)
                    run(label+'B',seed,np.ones(len(seed)),pcost,detail)
                t=clock();pick=exchange(d,pool,k,seed,balanced(restricted,bins,k),rng)
                if pick is not None:
                    detail=dict(detail,margin=float(d[pick].mean(0).min()),baseline=float(d[seed].mean(0).min()))
                    run(label+('D' if label=='PF0' else 'C'),pick,np.ones(k),pcost+clock()-t,detail)
            sub=compact(f,top,np.ones(k))
            theta=paths.get('mm',np.zeros(3))
            a,raw=local(sub,theta,project,8,'A')
            b,cert=local(sub,theta,project,8,'C')
            paths['mm']=a
            row['local']=dict(reference=raw,cert=cert,error=error(a),pose_difference=float(np.linalg.norm(a-b)),exact_difference=float(abs(exact_original_loss(sub,b)-cert['final'])))
            rows.append(row)
    return dict(cases=rows,cpu_model=cpu,scope='fixed 12 calls; learned scores at initial nominal pose per frame; diagnostic privileged B; MM rolling exact check')
