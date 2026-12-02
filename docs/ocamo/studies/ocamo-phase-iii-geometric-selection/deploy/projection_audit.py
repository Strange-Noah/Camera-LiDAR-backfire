"""Checkpoint-only gradient audit and bounded four-cell N2 projection control."""
import gzip,json,sys,time
from pathlib import Path
import numpy as np
import torch
from phase_ii.common import population
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_iii.diagnostics import descriptors
from phase_iii.execution import RealTrack,atomic_json,digest
from phase_iii.networks import DeepSets,SetTransformer,weights
from phase_iii.pilot import matrix

root,prior,base,stage_s=map(Path,sys.argv[1:5]);deadline=int(sys.argv[5])
out=root/'projection-mechanism-audit'
out.mkdir(exist_ok=True)
torch.set_num_threads(1)
seed=20261127; steps=100
arms=('N0','N1-medium','N2')
pilot=population('train',pilot=True)
norm={k:tuple(np.asarray(i) for i in v) for k,v in json.loads((root/'A_FORMAL_NORMALIZATION.json').read_bytes()).items()}
cache=ExactTrackCache(prior/'stage-s/exact-cache','Xnew',{'phase_ii_module':digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
    'phase_iii_candidate':digest(stage_s)})
cases=json.loads((prior/'stage-s/S_DONE.json').read_bytes())['cases'][:4]
assert [len(f) for _,f in cases]==[1,1,1,5]

def budget():
    if time.time()+60>=deadline or (root/'BUDGET_STOP').is_file():raise SystemExit('lease boundary')

def checkpoint(arm,epoch):
    stem=root/arm/f'epoch-{epoch:02}'
    receipt=json.loads(stem.with_suffix('.json').read_bytes())
    p=stem.with_suffix('.pt')
    assert digest(p)==receipt['checkpoint_sha256']
    model=SetTransformer(194) if arm=='N2' else DeepSets(194,arm)
    model.load_state_dict(torch.load(p,weights_only=True)['model'])
    return model,receipt['checkpoint_sha256']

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

def measure(frame,loss,score,w,teacher,gw,gs):
    value=w.detach().numpy()
    truth=np.any(frame['b']!=0,axis=0)
    low=value<=1e-9; high=value>=4-1e-9
    info={}
    for label,mask in [('all',np.ones(len(value),bool)),('true_effective',truth),('observable_effective',frame['v'])]:
        a=float(np.linalg.norm(gw[mask])); b=float(np.linalg.norm(gs[mask]))
        info[label]={'count':int(mask.sum()),'at_zero':int((mask&low).sum()),'at_four':int((mask&high).sum()),
            'interior':int((mask&(~low)&(~high)).sum()),'mass':float(value[mask].sum()),
            'weight_gradient_l2':a,'score_gradient_l2':b,'score_to_weight_gradient_ratio':b/a if a else None,
            'gradient_l2_discarded_on_bounds':float(np.linalg.norm(gw[mask&(low|high)]))}
    vectors={'score':score.detach().numpy().tolist(),'weight':value.tolist(),'weight_gradient':gw.tolist(),
             'score_gradient':gs.tolist(),'V_GT':truth.tolist(),'V_obs':frame['v'].tolist()}
    return dict(loss=float(loss.detach()),hard_minimum=float(min(frame['b']@value)),
        held_out_hard_minimum=float(min(frame['bh']@value)),held_out_strength=float(np.abs(frame['bh']@value).mean()),
        mass_residual=float(abs(value.sum()-len(value))),groups=info),vectors

def inspect(frame,x,model,beta=0,temperature=0,vectors=False):
    loss,score,w,teacher=loss_on(frame,x,model,beta,temperature)
    gw,gs=torch.autograd.grad(loss,(w,score),retain_graph=True)
    record,payload=measure(frame,loss,score,w,teacher,gw.detach().numpy(),gs.detach().numpy())
    if vectors:
        alpha=(0,.25,.5,.75,1.)
        p=torch.from_numpy(frame['p'])
        path=[]
        with torch.no_grad():
            assert abs(float(teacher.sum())-len(teacher))<1e-7
            assert float(teacher.min())>=-1e-10 and float(teacher.max())<=4+1e-10
            for a in alpha:
                z=(1-a)*w+a*teacher
                exact=float((p@(z-teacher)).square().mean()); expected=(1-a)**2*record['loss']
                assert np.isclose(exact,expected,rtol=1e-10,atol=1e-14)
                path.append({'alpha':a,'R':exact,'predicted_R':expected})
        record['oracle_segment']=path
        record['vectors']=payload
    return record,loss

def onset(epoch):
    data=[x for p in (root/'N2'/'validation'/f'{epoch:02}').glob('*.json') for x in json.loads(p.read_bytes())]
    assert len(data)==960
    rows=[json.loads(p.read_bytes()) for p in sorted((root/'N2'/'train'/f'{epoch:02}').glob('*.json'))]
    assert len(rows)==84
    return dict(epoch=epoch,flat=sum(max(map(abs,x['held_out']['signed_response']))<=1e-12 for x in data),
        zero_mass=sum(x['true_effective_mass']==0 for x in data),
        zero_updates=[x['update'] for x in rows if x['gradient_l2']==0])

epochs=[e for e in range(1,31) if all((root/a/f'epoch-{e:02}.json').is_file() for a in (*arms,'N3'))]
assert epochs
latest=epochs[-1]
history=[onset(e) for e in epochs]
trigger=any(l['flat']>=480 and l['zero_updates'] for l in history if l['epoch']>1)
atomic_json(out/'gate.json',{'threshold':'later matched epoch: at least 480/960 flat held-out frames and ≥1 exact zero-gradient update',
                           'matched':history,'trigger':trigger,'audit_epoch':latest})
models={a:checkpoint(a,latest) for a in arms}
all_rows=[]; all_vectors=[]
frames_by_case={}
for i in sorted({idx for idx,_ in cases}):
    budget()
    tr=cache.get(pilot[i],missing)
    real=RealTrack('train',i,base)
    x=selected_features(tr,range(40),norm)
    frames={j:real.frame(j) for j in range(40)}
    for j,f in frames.items():
        np.testing.assert_array_equal(f['id'],tr.feature_ids[j])
    for arm,(m,sha) in models.items():
        m.zero_grad(set_to_none=True)
        frame_rows=[]
        selected={j for idx,js in cases if idx==i for j in js}
        for j,f in frames.items():
            budget()
            row,r=inspect(f,x[j],m,vectors=j in selected)
            (r/40).backward()
            if 'vectors' in row:
                all_vectors.append({'architecture':arm,'pilot_ordinal':i,'frame':j,**row.pop('vectors')})
            frame_rows.append(dict(frame=j,**row))
        g=float(sum(p.grad.double().square().sum() for p in m.parameters() if p.grad is not None).sqrt())
        all_rows.append(dict(architecture=arm,pilot_ordinal=i,sha256=sha,track_gradient_l2=g,
          zero_score_gradient_frames=sum(r['groups']['all']['score_gradient_l2']==0 for r in frame_rows),frames=frame_rows))
    for c,(idx,js) in enumerate(cases):
        if idx==i:
            in_case=selected_features(tr,js,None)
            frames_by_case[c]=[(j,frames[j],in_case[j]) for j in js]
atomic_json(out/'checkpoint-audit.json',{'epoch':latest,'rows':all_rows})
with gzip.open(out/'pilot-feature-vectors.partial','wt') as f:
    f.write(json.dumps({'format':'feature ordinal in frame; no protected identifiers'})+'\n')
    for v in all_vectors:f.write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n')
(out/'pilot-feature-vectors.partial').replace(out/'pilot-feature-vectors.jsonl.gz')
if trigger:
    for c,frames in sorted(frames_by_case.items()):
        for label,beta,temperature in [('W0-hard',0,0),('W0-smooth',0,1),('Wv-hard',.5,0),('Wv-smooth',.5,1)]:
            budget()
            target=out/f'control-{c:02}-{label}.json'
            if target.is_file():continue
            torch.manual_seed(seed)
            model=SetTransformer(194)
            optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            curve=[]
            for update in range(steps+1):
                budget(); optim.zero_grad(set_to_none=True)
                rows=[]
                for j,f,x in frames:
                    row,r=inspect(f,x,model,beta,temperature)
                    row['frame']=j
                    floor=beta*min(len(x),4*int(f['v'].sum()))
                    row['observable_floor']=floor
                    row['teacher_observable_mass']=float(f['teacher'][f['v']].sum())
                    assert row['groups']['observable_effective']['mass']>=floor-1e-7 and row['mass_residual']<1e-7
                    (r/len(frames)).backward()
                    rows.append(row)
                curve.append(dict(update=update,frames=rows,
                    parameter_gradient_l2=float(sum(p.grad.double().square().sum() for p in model.parameters() if p.grad is not None).sqrt())))
                if update<steps:optim.step()
            atomic_json(target,dict(case=c,condition=label,beta=beta,temperature=temperature,updates=steps,seed=seed,curve=curve))
atomic_json(out/'DONE.json',{'audit_epoch':latest,'cases':len(cases),'control_count':len(list(out.glob('control-*.json'))),'trigger':trigger})
