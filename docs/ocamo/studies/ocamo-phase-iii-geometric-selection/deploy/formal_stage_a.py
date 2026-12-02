"""Stage A: frozen T1 architecture comparison with whole-track resumability."""
from pathlib import Path
from dataclasses import replace
from time import monotonic,time
import json,os,resource,sys
import numpy as np
import torch
from phase_ii.archive import Archive
from phase_ii.common import population
from phase_ii.line_a.cloud import frozen_module,load_track
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_iii.diagnostics import descriptors
from phase_iii.execution import atomic_json,digest,array_save
from phase_ii.line_a.responses import Response
from phase_iii.networks import DeepSets, ResponsePredictor, SetTransformer, weights,response_loss
from phase_iii.pilot import matrix
from phase_iii.geometry import signed_matrix,signed_metrics
from phase_iii.teacher import Domain,mirror

root,base,prior,stage_s=map(Path,sys.argv[1:5])
deadline=int(sys.argv[5])
seed=20261127
architectures=('N0','N1-medium','N2','N3')
torch.set_num_threads(1)
archive=Archive()
source=frozen_module(base,'data')
tracks={s:population(s) for s in ('train','validation')}
assert [len(x) for x in tracks.values()]==[84,24]
metadata={s:archive.camera_metadata(t) for s,t in tracks.items()}
cache=ExactTrackCache(prior/'stage-s/exact-cache','Xnew',{
    'phase_ii_module':digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
    'phase_iii_candidate':digest(stage_s)})
def leased(reserve=65):
    if time()+reserve>=deadline or (root/'BUDGET_STOP').exists():
        raise SystemExit('bounded lease, resume from persistent checkpoint')
def atomic_torch(path,x):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as stream:
        torch.save(x,stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
def read_track(split,i,held=False):
    item=tracks[split][i]
    loader=lambda:load_track(archive,item,metadata[split],source,'Xnew',held_out=held)
    if not held:
        return cache.get(item,loader)
    target=prior/'formal-heldout-cache'/f'{i:03}.npz'
    def load_base():
        return load_track(archive,item,metadata[split],source,'Xnew',held_out=False)
    names=('odd','even','counts','radii','scale_a','scale_c','gt_feature_loss')
    if target.is_file():
        core=cache.get(item,load_base)
        with np.load(target,allow_pickle=False) as data:
            np.testing.assert_array_equal(data['feature_ids'],np.concatenate(core.feature_ids))
            response=Response(*(data[k] for k in names))
        return replace(core,held_out=response)
    full=loader()
    core=cache.get(item,lambda:replace(full,held_out=None))
    np.testing.assert_array_equal(np.concatenate(core.feature_ids),np.concatenate(full.feature_ids))
    array_save(target,feature_ids=np.concatenate(full.feature_ids),
               **{k:getattr(full.held_out,k) for k in names})
    return full
# The archived Train diagnostic samples fit exactly the shared normalization for all arms.
feature_names=('X0','XS','XJ','XV')
sample=[]
for i in range(84):
    with np.load(prior/'train'/f'{i:03}.npz',allow_pickle=False) as p:
        sample.append({k:p[k] for k in feature_names})
norm={}
for k in feature_names:
    x=np.concatenate([p[k] for p in sample])
    x=np.where(np.isfinite(x),x,np.nan)
    s=np.nan_to_num(np.nanstd(x,axis=0),nan=1.)
    norm[k]=(np.nan_to_num(np.nanmean(x,axis=0)),np.where(s>1e-6,s,1.))
norm_file=root/'A_FORMAL_NORMALIZATION.json'
atomic_json(norm_file,{k:[u.tolist() for u in v] for k,v in norm.items()})
def prepared(track):
    x=descriptors({'X0':track.x0,**track.modules},'Xnew',norm).astype('float32')
    offsets=np.r_[0,np.cumsum(track.response.counts)]
    for i in range(40):
        span=slice(offsets[i],offsets[i+1])
        p,b=matrix(track.response,span)
        yield i,span,torch.from_numpy(x[span]),torch.from_numpy(p),b
def update(model, optim, arch, track, step):
    optim.zero_grad(set_to_none=True)
    losses, margins, saturations, residuals, strengths, effective_masses = [], [], [], [], [], []
    odd_errors, even_errors = [], []
    response = track.response
    signed_scale = np.tile(np.square(response.radii) * response.scale_c / 2, 2)
    for _, span, features, p, b in prepared(track):
        leased()
        output = model(features)
        if arch == 'N3':
            expected = (p.T * len(features)).to(output)
            value = response_loss(output, expected)
            odd, even = (output.detach() - expected).double().square().chunk(2, dim=1)
            odd_errors.append(float(odd.mean()))
            even_errors.append(float(even.mean()))
        else:
            projected = weights(output)
            mass = projected.detach().numpy()
            target = p @ torch.from_numpy(track.teacher[span]).to(p)
            value = (p @ projected - target).square().mean()
            responses = b @ mass
            margins.append(float(responses.min()))
            strengths.append(float(np.abs(responses * signed_scale).mean()))
            effective_masses.append(float(mass[np.any(b != 0, axis=0)].sum()))
            saturations.append(float(np.mean((mass <= 1e-9) | (mass >= 4-1e-9))))
            residuals.append(float(abs(mass.sum() - len(mass))))
            if residuals[-1] > 1e-7:
                raise ArithmeticError('W0 mass residual above tolerance')
        if not torch.isfinite(value):
            raise FloatingPointError('nonfinite Stage A objective')
        (value / 40).backward()
        losses.append(float(value.detach()))
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError('missing or nonfinite Stage A gradient')
    gradient_l2 = float(sum(g.double().square().sum() for g in gradients).sqrt())
    optim.step()
    average = lambda values: float(np.mean(values)) if values else None
    return dict(update=step, loss=average(losses), gradient_l2=gradient_l2,
        frame_mean_hard_minimum=average(margins), projection_saturated_fraction=average(saturations),
        max_mass_residual=max(residuals, default=None),
        frame_mean_abs_signed_loss=average(strengths), frame_mean_true_effective_mass=average(effective_masses),
        frame_mean_odd_prediction_mse=average(odd_errors), frame_mean_even_prediction_mse=average(even_errors))

def validation(model,arch,epoch,out):
    v=out/'validation'/f'{epoch:02}'
    for i in range(24):
        leased()
        path=v/f'{i:03}.json'
        if path.exists():continue
        track=read_track('validation',i,held=True)
        result=[]
        with torch.no_grad():
            for f,span,x,p,b in prepared(track):
                leased()
                output=model(x)
                if arch=='N3':
                    response=track.response
                    q=signed_matrix(output.double().numpy(),response.radii,response.scale_a,response.scale_c)
                    w,cert=mirror(q,Domain(np.zeros(len(x),dtype=bool)),16,step_size)
                else:
                    w=weights(output).numpy();cert=None
                _,bh=matrix(track.held_out,span)
                # Use original raw near-tie tolerance, normalized by the full feature count.
                tolerance=1e-7+1e-8*abs(track.response.gt_feature_loss[span]@w)/len(w)
                con=signed_metrics(b@w,track.response.radii,track.response.scale_c,tolerance,len(w))
                hold=signed_metrics(bh@w,track.held_out.radii,track.held_out.scale_c,tolerance,len(w))
                result.append({'frame':f,'construction':con,'held_out':hold,'solver':cert,
                               'mass_residual':float(abs(w.sum()-len(w))),
                               'true_effective_mass':float(w[np.any(b!=0,axis=0)].sum())})
        atomic_json(path,result)
def model_for(arch):
    torch.manual_seed(seed)
    if arch=='N2':return SetTransformer(194)
    if arch=='N3':return ResponsePredictor(194)
    return DeepSets(194,arch)
# Freeze N3 step size using the three accepted Stage S N3 models and original Train frames.
step_size=1.
def choose_mirror():
    comparisons={}
    pilot=population('train',pilot=True)
    for eta in (.1,1.,10.):
        result=[]
        for j,i in enumerate((1,5,9)):
            leased()
            original=prior/'stage-s'/f'{j:02}-N3'
            receipt=json.loads((original/'result.json').read_bytes())
            assert receipt['track']==i
            model=model_for('N3')
            model.load_state_dict(torch.load(original/'checkpoint.pt',weights_only=True)['model'])
            track=read_track('train',tracks['train'].index(pilot[i]))
            f=receipt['frames'][0]
            offsets=np.r_[0,np.cumsum(track.response.counts)]
            span=slice(offsets[f],offsets[f+1])
            raw={k:v[span] for k,v in {'X0':track.x0,**track.modules}.items()}
            local_norm={}
            for k,values in raw.items():
                values=np.where(np.isfinite(values),values,np.nan)
                sigma=np.nan_to_num(np.nanstd(values,axis=0),nan=1.)
                local_norm[k]=(np.nan_to_num(np.nanmean(values,axis=0)),np.where(sigma>1e-6,sigma,1.))
            x=torch.as_tensor(descriptors(raw,'Xnew',local_norm),dtype=torch.float32)
            _,b=matrix(track.response,span)
            resp=track.response
            with torch.no_grad():
                q=signed_matrix(model(x).double().numpy(),resp.radii,resp.scale_a,resp.scale_c)
            t=monotonic()
            w,cert=mirror(q,Domain(np.zeros(len(x),dtype=bool)),16,eta)
            result.append(dict(margin=float(min(b@w)),gap=cert['gap'],seconds=monotonic()-t))
        comparisons[str(eta)]=result
    selected=max(comparisons,key=lambda x:(np.mean([i['margin'] for i in comparisons[x]]),
                                           -np.mean([i['gap'] for i in comparisons[x]])))
    atomic_json(root/'A_FORMAL_N3_MIRROR.json',dict(selected=float(selected),candidates=comparisons))
    return float(selected)
if len(sys.argv)==7 and sys.argv[6]=='calibrate':
    choose_mirror()
    raise SystemExit(0)
n3=root/'A_FORMAL_N3_MIRROR.json'
step_size=json.loads(n3.read_bytes())['selected'] if n3.exists() else choose_mirror()
# Interleave one epoch per arm to obtain measured matched throughput first.
models={a:model_for(a) for a in architectures}
opt={a:torch.optim.AdamW(p.parameters(),lr=.001,weight_decay=.01) for a,p in models.items()}
for epoch in range(1,31):
    order=np.random.default_rng(seed+epoch).permutation(84)
    for arch in architectures:
        leased()
        directory=root/arch
        directory.mkdir(exist_ok=True)
        finish=directory/f'epoch-{epoch:02}.json'
        if finish.exists():continue
        checkpoint=directory/'latest.pt'
        offset=0
        if checkpoint.exists():
            s=torch.load(checkpoint,weights_only=True)
            models[arch].load_state_dict(s['model'])
            opt[arch].load_state_dict(s['optimizer'])
            if s['epoch']==epoch:offset=s['offset']
            else:assert s['epoch']==epoch-1 and s['offset']==84
        for pos in range(offset,84):
            leased()
            idx=int(order[pos]);started=monotonic()
            track=read_track('train',idx);loaded=monotonic()-started
            evidence=update(models[arch],opt[arch],arch,track,pos+1)
            evidence.update(track=idx,load_s=loaded,total_s=monotonic()-started,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            atomic_json(directory/'train'/f'{epoch:02}'/f'{pos+1:03}.json',evidence)
            atomic_torch(checkpoint,dict(model=models[arch].state_dict(),optimizer=opt[arch].state_dict(),epoch=epoch,offset=pos+1))
            atomic_json(root/'A_FORMAL_LIVE.json',dict(architecture=arch,epoch=epoch,update=pos+1,updates_total=84,**{'latest':evidence}))
        validation(models[arch],arch,epoch,directory)
        reports=list((directory/'validation'/f'{epoch:02}').glob('*.json'))
        assert len(reports)==24
        scores=[row['held_out']['correct'] for p in reports for row in json.loads(p.read_bytes())]
        target=directory/f'epoch-{epoch:02}.pt'
        atomic_torch(target,torch.load(checkpoint,weights_only=True))
        atomic_json(finish,dict(architecture=arch,epoch=epoch,frames=len(scores),held_out_correct=float(np.mean(scores)),
                               checkpoint_sha256=digest(target)))
atomic_json(root/'A_FORMAL_TRAINING_DONE.json',{'epochs':30,'architectures':architectures,'validation_trajectories':24})
