"""N2 epoch-2 recovery on the fixed Stage S pilot, with weight-space descent audit."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from phase_ii.common import population
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_iii.diagnostics import descriptors
from phase_iii.execution import RealTrack,atomic_json,digest
from phase_iii.networks import SetTransformer,weights
from phase_ii.line_a.cloud import read_protocol
from phase_iii.geometry import signed_metrics

root,prior,base,stage_s=map(Path,sys.argv[1:5]);deadline=int(sys.argv[5])
out=root/'n2-checkpoint-recovery'
out.mkdir(exist_ok=True)
torch.set_num_threads(1)
steps=100
pilot=population('train',pilot=True)
norm={k:tuple(np.asarray(i) for i in v) for k,v in json.loads((root/'A_FORMAL_NORMALIZATION.json').read_bytes()).items()}
cache=ExactTrackCache(prior/'stage-s/exact-cache','Xnew',{'phase_ii_module':digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
    'phase_iii_candidate':digest(stage_s)})
cases=json.loads((prior/'stage-s/S_DONE.json').read_bytes())['cases'][:4]
assert [len(f) for _,f in cases]==[1,1,1,5]

def budget():
    if time.time()+60>=deadline or (root/'BUDGET_STOP').is_file():raise SystemExit('lease boundary')

def missing():
    raise RuntimeError('expected complete accepted Train cache')

def selected_features(track,indices,normalization):
    raw={'X0':track.x0,**track.modules}
    offsets=np.r_[0,np.cumsum(track.response.counts)]
    if normalization is None:
        normalization={}
        for k,a in raw.items():
            sub=np.concatenate([a[offsets[i]:offsets[i+1]] for i in indices])
            sub=np.where(np.isfinite(sub),sub,np.nan)
            s=np.nan_to_num(np.nanstd(sub,axis=0),nan=1.)
            normalization[k]=(np.nan_to_num(np.nanmean(sub,axis=0)),np.where(s>1e-6,s,1.))
    return {i:torch.as_tensor(descriptors({k:a[offsets[i]:offsets[i+1]] for k,a in raw.items()},
                 'Xnew',normalization),dtype=torch.float32) for i in indices}

def loss_on(frame,x,model,beta=0,temperature=0):
    p=torch.from_numpy(frame['p'])
    teacher=torch.from_numpy(frame['teacher']).to(p)
    score=model(x)
    observed=torch.from_numpy(frame['v'])
    w=weights(score,observed,beta,temperature)
    loss=(p@(w-teacher)).square().mean()
    return loss,score,w,teacher

tolerance = read_protocol('oracle_design.json')['probe_loss_tie']
epoch = 2
labels = {'W0-hard':(0.,0.), 'W0-smooth':(0.,1.), 'Wv-hard':(.5,0.), 'Wv-smooth':(.5,1.)}
enabled_threshold = 1e-9
state_path = root/'N2'/'epoch-02.pt'
with state_path.with_suffix('.json').open() as f:
    expected_sha = json.load(f)['checkpoint_sha256']
assert digest(state_path) == expected_sha
state = torch.load(state_path,weights_only=True)
assert state['epoch']==epoch and state['offset']==84
atomic_json(out/'protocol.json', dict(epoch=epoch,checkpoint_sha256=expected_sha,steps=steps,
    cases=cases,conditions=labels,normalization_sha256=digest(root/'A_FORMAL_NORMALIZATION.json'),
    optimizer='fresh AdamW for all arms, lr=0.001, weight_decay=0.01',
    activation_threshold=enabled_threshold,teacher='original Numerical Oracle response target',
    order='one independent optimizer per original case and condition; fixed frame order per update'))

def fresh_model():
    model=SetTransformer(194)
    model.load_state_dict(state['model'])
    return model

def projected_mapping(frame,w,teacher,gw,gs):
    p=torch.from_numpy(frame['p'])
    lipschitz=float(2*np.linalg.eigvalsh(frame['p']@frame['p'].T)[-1]/len(p))
    if lipschitz==0:
        return []
    wd=w.detach()
    result=[]
    with torch.no_grad():
        baseline=float((p@(wd-teacher)).square().mean())
        for eta in (.1/lipschitz,1./lipschitz):
            point=weights(wd-eta*gw.detach())
            mapping=(wd-point)/eta
            actual=float((p@(point-teacher)).square().mean())
            residual=float(abs(point.sum()-len(point)))
            assert actual<=baseline+1e-12 and residual<1e-7
            result.append(dict(eta=eta,R_before=baseline,R_after=actual,
                eta_lipschitz=eta*lipschitz,mass_residual=residual,l2=float(mapping.norm()),
                score_gradient_l2=float(gs.norm()),weight_gradient_l2=float(gw.norm()),
                newly_active_true=int(((wd<=enabled_threshold)&(point>enabled_threshold)&
                    torch.from_numpy(np.any(frame['b']!=0,axis=0))).sum()),
                projected_weights=point.numpy().tolist(),components=mapping.numpy().tolist()))
    return result

def record(frame,w,loss,gw,gs,baseline_off,beta):
    v=w.detach().numpy()
    true=np.any(frame['b']!=0,axis=0)
    available=frame['v']
    active=v>enabled_threshold
    missing_true=true&baseline_off
    new=int((missing_true&active).sum())
    held_components=frame['bh']@v
    response=frame['held_response']
    tol=tolerance['absolute']+tolerance['relative']*abs(frame['packet']['gt_loss']@v)/len(v)
    held=signed_metrics(held_components,response.radii,response.scale_c,tol,len(v))
    floor=beta*min(len(v),4*int(available.sum()))
    observable_mass=float(v[available].sum())
    residual=float(abs(v.sum()-len(v)))
    assert observable_mass>=floor-1e-7 and residual<1e-7
    return dict(R=float(loss.detach()),true_effective_features=int(true.sum()),
        baseline_inactive_effective=int(missing_true.sum()),newly_active_true=new,
        reactivation_fraction=new/int(missing_true.sum()) if missing_true.any() else None,
        true_effective_mass=float(v[true].sum()),true_effective_mass_share=float(v[true].sum()/len(v)),
        true_weight_gradient_l2=float(gw.detach()[true].norm()),true_score_gradient_l2=float(gs.detach()[true].norm()),
        score_gradient_l2=float(gs.detach().norm()),construction_hard_minimum=float(min(frame['b']@v)),
        held_out_hard_minimum=held['hard_minimum'],held_out_strength=held['mean_abs_signed_loss'],
        held_out_correct=held['correct'],held_out_unresolved=held['unresolved'],
        observable_floor=floor,observable_mass=observable_mass,teacher_observable_mass=float(frame['teacher'][available].sum()),
        teacher_feasible=bool(frame['teacher'][available].sum()>=floor-1e-7),mass_residual=residual)

for c,(idx,indices) in enumerate(cases):
    budget()
    targets=[out/f'case-{c:02}-{a}.json' for a in labels]
    map_file=out/f'mapping-{c:02}.json'
    if all(p.exists() for p in [map_file,*targets]):
        continue
    track=cache.get(pilot[idx],missing)
    real=RealTrack('train',idx,base)
    features=selected_features(track,indices,norm)
    frames={i:real.frame(i) for i in indices}
    old=fresh_model()
    initial={}
    maps=[]
    for i,f in frames.items():
        f['held_response']=real.track.held_out
        np.testing.assert_array_equal(f['id'],track.feature_ids[i])
        loss,score,w,teacher=loss_on(f,features[i],old)
        gw,gs=torch.autograd.grad(loss,(w,score))
        initial[i]=w.detach().numpy()<=enabled_threshold
        maps.append(dict(frame=i,pilot_ordinal=idx,baseline=record(f,w,loss,gw,gs,initial[i],0.),
            baseline_weight=w.detach().numpy().tolist(),mapping=projected_mapping(f,w,teacher,gw,gs)))
    if not map_file.exists():
        atomic_json(map_file,maps)
    for label,(beta,temp) in labels.items():
        target=out/f'case-{c:02}-{label}.json'
        if target.exists():
            continue
        model=fresh_model()
        optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        trace=[]
        for update in range(steps+1):
            budget()
            optim.zero_grad(set_to_none=True)
            records=[]
            for i,f in frames.items():
                loss,score,w,_=loss_on(f,features[i],model,beta,temp)
                gw,gs=torch.autograd.grad(loss,(w,score),retain_graph=True)
                records.append(dict(frame=i,**record(f,w,loss,gw,gs,initial[i],beta)))
                (loss/len(indices)).backward()
            gradients=[p.grad for p in model.parameters() if p.grad is not None]
            assert gradients and all(torch.isfinite(x).all() for x in gradients)
            trace.append(dict(update=update,frames=records,
                       parameter_gradient_l2=float(sum(g.double().square().sum() for g in gradients).sqrt())))
            if update<steps:
                optim.step()
        atomic_json(target,dict(case=c,pilot_ordinal=idx,condition=label,updates=steps,trace=trace))
atomic_json(out/'DONE.json',dict(cases=len(cases),cells=len(list(out.glob('case-*.json'))),checkpoint_sha256=expected_sha))
