"""Deterministic train/validation queue and resumable checkpoints for nine models."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import resource
import time
import numpy as np
import torch
from data import ROOT,SEED,save
from model import Predictor,terms

TORCH_SEED=SEED
MODELS=('M0','M1','M2')
MODES={'W':1.,'G':0.,'H':.5}


def load(name):
    return json.loads((ROOT/name).read_bytes())


def setup(threads=2):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def preproc():
    p=load('preprocessing.json')
    return torch.tensor(p['mean'],dtype=torch.float32),torch.tensor(p['std'],dtype=torch.float32)


def standardize(raw,pre):
    x=torch.as_tensor(raw,dtype=torch.float32)
    valid=torch.isfinite(x)
    return torch.cat((torch.where(valid,(x-pre[0])/pre[1],0.),(~valid).float()),dim=1)


def normalize():
    v=load('normalization.json')
    return tuple(torch.tensor(v[k],dtype=torch.float64) for k in ('s_a','s_c'))


def tensors(track,pre):
    p=ROOT/track['view']
    a=lambda n:np.load(p/(n+'.npy'),allow_pickle=False)
    return standardize(a('z'),pre),torch.from_numpy(a('oracle')).double(),torch.from_numpy(a('ac')),torch.from_numpy(a('counts'))


def make(arch,pre):
    torch.manual_seed(TORCH_SEED)
    return Predictor(arch,2*len(pre[0]))


def grad(loss,module,retain=True):
    g=torch.autograd.grad(loss,tuple(module.parameters()),retain_graph=retain)
    return torch.cat([w.flatten().double() for w in g])


def finite(v):
    if not bool(torch.isfinite(v).all()):raise FloatingPointError('Nonfinite tensor')


def metrics_for(m,t,sc,beta,alpha,loss_scales):
    z,y,ac,ns=t
    start=time.monotonic()
    w=m(z,ns)
    wt,frame,cum=terms(w,y,ac,ns,sc)
    comp=(frame+cum)/2
    wg=comp@beta
    obj=alpha*wt/loss_scales[0]+(1-alpha)*wg/loss_scales[1]
    finite(obj)
    totals=torch.segment_reduce(w,'sum',lengths=ns)
    effective=(totals.square()/torch.segment_reduce(w.square(),'sum',lengths=ns)/ns).mean()
    assert float((totals-ns).detach().abs().max())<1e-6 and float(w.detach().min())>=0 and float(w.detach().max())<=4
    with torch.no_grad():
        m=dict(total=float(obj),raw_weight=float(wt),normalized_weight=float(wt)/loss_scales[0],
               raw_geometry=float(wg),normalized_geometry=float(wg)/loss_scales[1],
               frame_geometry=float(frame@beta),cumulative_geometry=float(cum@beta),feature_count=len(w),
               effective_feature_fraction=float(effective),weight_sum_residual=float((totals-ns).abs().max()),
               prediction_and_loss_s=time.monotonic()-start)
        for key,values in [('loss',comp),('frame',frame),('cumulative',cum)]:
            m.update({key+'_'+name:float(v) for name,v in zip(('bias','negative','restoring'),values)})
    return obj,m


def aggregate(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}


def calibrate():
    tracks=[r for r in load('association.json')['tracks'] if r['partition']=='train']
    tracks=sorted(tracks,key=lambda r:hashlib.sha256((r['scene']+r['camera']).encode()).hexdigest())
    chosen={}
    for r in tracks:
        if len(chosen)==3:break
        chosen.setdefault(r['scene'],r)
    pre=preproc();sc=normalize()
    raw=[];vectors=[]
    for arch in MODELS:
        m=make(arch,pre)
        for r in chosen.values():
            z,y,ac,ns=tensors(r,pre)
            w=m(z,ns)
            wt,f,c=terms(w,y,ac,ns,sc)
            vecs=torch.stack([grad(k,m) for k in (f+c)/2])
            gw=grad(wt,m)
            nf=[float(grad(k,m).norm()) for k in f]
            nc=[float(grad(k,m).norm()) for k in c]
            for v in (vecs,gw,w):finite(v)
            record=dict(arch=arch,scene=r['scene'],camera=r['camera'],raw_w=float(wt.detach()),raw_frame=f.detach().tolist(),
                        raw_cumulative=c.detach().tolist(),
                        component_gradient_norm=vecs.norm(dim=1).tolist(),frame_grad=nf,cumulative_grad=nc)
            raw.append(record)
            vectors.append((vecs,gw,(f+c).detach()/2))
    v=np.array([r['component_gradient_norm'] for r in raw])
    med=np.median(v,axis=0)
    beta=[1.,1.,1.]
    for i in range(2):
        if med[i]>1e-10:
            ratio=med[2]/med[i]
            if ratio>3 or ratio<1/3:beta[i]=float(np.clip(ratio,.25,4.))
    for r,(gv,gw,geo) in zip(raw,vectors):
        g=torch.tensor(beta,dtype=torch.float64)@gv
        ng=float(g.norm());nw=float(gw.norm())
        r.update(raw_geometry=float(torch.tensor(beta,dtype=torch.float64)@geo),
                 g_W=nw,g_G=ng,weight_geo_cosine=float((gw@g)/(nw*ng)) if nw*ng>1e-16 else None)
    scales=[float(np.median([r[k] for r in raw if r[k]>1e-10])) for k in ('g_W','g_G')]
    assert np.isfinite(scales).all() and min(scales)>0
    return dict(rows=raw,component_median_gradients=med.tolist(),component_zero_counts=(v<=1e-10).sum(0).tolist(),beta=beta,
                s_W=scales[0],s_G=scales[1],rule='restoring reference; bounded 0.25–4 inverse median-norm ratio when imbalance exceeds 3x; no amplification of near-zero terms; shared nonzero median W and G gradient norm')


def write_ckpt(path,obj):
    t=path.with_suffix('.part')
    torch.save(obj,t)
    t.replace(path)


def train_one(name):
    config=load('frozen.json'); cfg_hash=hashlib.sha256((ROOT/'frozen.json').read_bytes()).hexdigest()
    arch,mode=name.split('-')
    alpha=MODES[mode]
    rows=load('association.json')['tracks']
    train=[r for r in rows if r['partition']=='train']
    valid=[r for r in rows if r['partition']=='validation']
    pre=preproc();sc=normalize()
    beta=torch.tensor(config['calibration']['beta'],dtype=torch.float64)
    scales=[config['calibration'][k] for k in ('s_W','s_G')]
    m=make(arch,pre)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    dest=ROOT/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
    latest=dest/'latest.pt'; bestfile=dest/'best.pt'
    if latest.exists():
        state=torch.load(latest,weights_only=False)
        assert state['config_sha256']==cfg_hash
        m.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        torch.random.set_rng_state(state['torch_rng'])
    else:
        state=dict(epoch=0,best=float('inf'),best_epoch=0,stale=0,history=[],seconds=0.)
        def start_check():
            t=tensors(train[0],pre)
            obj,mets=metrics_for(m,t,sc,beta,alpha,scales)
            g=grad(obj,m,False);finite(g)
            assert float(g.norm())>0 and mets['weight_sum_residual']<1e-6
            return dict(**mets,gradient_norm=float(g.norm()))
        save(dest/'startup.json',start_check())
        write_ckpt(latest,dict(**state,model=m.state_dict(),optimizer=opt.state_dict(),
                   torch_rng=torch.random.get_rng_state(),config=config,config_sha256=cfg_hash,
                   preprocessing=load('preprocessing.json')))
    while state['epoch']<config['max_epochs'] and state['stale']<config['patience']:
        num=state['epoch']+1
        start=time.monotonic()
        order=np.random.default_rng(TORCH_SEED+num).permutation(len(train))
        running=[]
        m.train()
        for j,i in enumerate(order,1):
            batch=tensors(train[i],pre)
            opt.zero_grad(set_to_none=True)
            loss,metrics=metrics_for(m,batch,sc,beta,alpha,scales)
            loss.backward()
            norm=torch.linalg.vector_norm(torch.stack([x.grad.norm() for x in m.parameters()]))
            finite(norm)
            opt.step()
            if j==1 or j%16==0:
                print(name,'epoch',num,'track',j,'loss',metrics['total'],'gradient',float(norm),flush=True)
            running.append(dict(**metrics,gradient_norm=float(norm)))
        m.eval()
        with torch.no_grad():
            vv=aggregate([metrics_for(m,tensors(r,pre),sc,beta,alpha,scales)[1] for r in valid])
        new=vv['raw_geometry']<state['best']
        if new:
            state.update(best=vv['raw_geometry'],best_epoch=num,stale=0)
        else:
            state['stale']+=1
        elapsed=time.monotonic()-start
        state['epoch']=num;state['seconds']+=elapsed
        train_metrics=aggregate(running)
        state['history'].append(dict(epoch=num,train=train_metrics,validation=vv,lr=opt.param_groups[0]['lr'],
             seconds=elapsed,feature_rows_per_second=sum(z['feature_count'] for z in running)/elapsed,
             max_rss_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        state.update(model=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.random.get_rng_state(),
                     config=config,config_sha256=cfg_hash,preprocessing=load('preprocessing.json'))
        if new:write_ckpt(bestfile,state)
        write_ckpt(latest,state)
        save(dest/'history.json',state['history'])
        print(name,'validated',num,vv['raw_geometry'],'best',state['best_epoch'],flush=True)
    assert bestfile.is_file()
    save(dest/'COMPLETE.json',dict(model=name,epochs=state['epoch'],best_epoch=state['best_epoch'],
           validation_geometry=state['best'],seconds=state['seconds'],status='PASS',
           best_sha256=hashlib.sha256(bestfile.read_bytes()).hexdigest()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    setup(args.threads)
    if args.model=='calibrate':save(ROOT/'loss-calibration.json',calibrate())
    else:train_one(args.model)
