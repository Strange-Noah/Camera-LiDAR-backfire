"""Deterministic development resource curves and scene-paired uncertainty."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from phase_ii.common import atomic_json,population

def case(root,index,spec,name,alpha,source):
    slot='original-matched' if alpha is None else f'alpha-{alpha:g}'
    path=root/source/spec.partition/f'{index:03}'/f'{name}-{slot}'/'checkpoint.json'
    if not path.exists():
        return None
    state=json.loads(path.read_bytes())['state']
    return state['output'] if state['status']=='accepted' else None

def horizon(row):
    last=row['trace'][-1]
    return last['available_time']+last['slot_allowance']

def summarize(root):
    prior=root.parent/'ocamo-formal-b-1796069780'
    grouped=defaultdict(dict)
    population_all=population('train')+population('validation')
    layouts=[(prior,'line-b-physical',('Original','Powell'),(.1,.25,.5,1.,None)),
            (root,'line-b-physical',('TimeAdaptiveSGD','CurrentRepeated','Cumulative'),(.5,)),
            (root,'line-b-search',('DIRECT','Grid','RegionBounded'),(.5,))]
    for base,source,arms,ratios in layouts:
        for index,spec in enumerate(population_all):
            for arm in arms:
                for alpha in ratios:
                    row=case(base,index,spec,arm,alpha,source)
                    if row is not None:
                        grouped[spec.partition,arm,alpha,source][index]=row
    for name in ('local','combo','ratios'):
        plan=root/f'B_FAIR_PLAN_{name}.json'
        if not plan.exists():
            continue
        for entry in json.loads(plan.read_bytes())['matrix']:
            for arm in entry['arms']:
                for index,spec in enumerate(population_all):
                    row=case(root,index,spec,arm,entry['alpha'],'line-b-fair')
                    if row is not None:
                        grouped[spec.partition,arm,entry['alpha'],'line-b-fair'][index]=row
    ticks=np.linspace(0,25,101)
    groups=[]
    for key,by_track in grouped.items():
        split,arm,alpha,source=key
        rows=list(by_track.values())
        final=np.array([r['final_so3_error'] for r in rows if r['final_so3_error'] is not None])
        maximums=np.array([horizon(r) for r in rows])
        recovery={}
        for threshold in ('0.5','1.0','2.0'):
            events=np.array([r['stable_calibration'][threshold]['output_time'] if r['stable_calibration'][threshold] else np.nan for r in rows])
            recovery[threshold]=dict(rate=float(np.mean(np.isfinite(events))),
                    conditional_median_s=float(np.nanmedian(events)) if np.isfinite(events).any() else None,
                    restricted_mean_s=float(np.mean(np.where(np.isfinite(events),np.minimum(events,maximums),maximums))),
                    observed_recovery_cdf=[float(np.mean(np.isfinite(events)&(events<=t))) for t in ticks])
        groups.append(dict(split=split,arm=arm,alpha=alpha,source=source,tracks=len(rows),
             expected=sum(t.partition==split for t in population_all),
             median_slot_ms=1000*float(np.median([f['slot_allowance'] for r in rows for f in r['trace']])),
             no_final_error=len(rows)-len(final),
             final_so3_deg=np.quantile(final,[.1,.5,.9]).tolist() if len(final) else None,recovery=recovery))
    pairs=[]
    rng=np.random.default_rng(20261201)
    for key,series in grouped.items():
        split,arm,alpha,source=key
        if source!='line-b-fair':
            continue
        scope,local,*broad=arm.split('--')
        refs=[scope+'--'+local] if broad else [scope+'--Schaul']
        if scope=='prefix' and not broad:
            refs.append('current--'+local)
        for ref in dict.fromkeys(refs):
            anchor=grouped.get((split,ref,alpha,source),{})
            if ref==arm or not anchor:
                continue
            scenes=defaultdict(list)
            for i in anchor.keys()&series.keys():
                a,b=anchor[i],series[i]
                ea,eb=(a['stable_calibration']['0.5'],b['stable_calibration']['0.5'])
                h=min(horizon(a),horizon(b))
                ca=min(h,ea['output_time']) if ea else h
                cb=min(h,eb['output_time']) if eb else h
                fa,fb=a['final_so3_error'],b['final_so3_error']
                scenes[population_all[i].scene].append([int(eb is not None)-int(ea is not None),cb-ca,
                   fb-fa if fa is not None and fb is not None else np.nan])
            if not scenes:
                continue
            obs=np.vstack(list(scenes.values()))
            mats=np.vstack([np.nansum(v,axis=0) for v in scenes.values()])
            counts=np.vstack([np.sum(np.isfinite(v),axis=0) for v in scenes.values()])
            draw=rng.integers(0,len(scenes),(2000,len(scenes)))
            numer=mats[draw].sum(axis=1); denom=counts[draw].sum(axis=1)
            boot=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>0)
            def metric(j):
                if not np.isfinite(obs[:,j]).any(): return None
                sampled=boot[:,j][np.isfinite(boot[:,j])]
                return dict(mean=float(np.nanmean(obs[:,j])),cluster_ci95=np.quantile(sampled,[.025,.975]).tolist())
            pairs.append(dict(split=split,alpha=alpha,arm=arm,reference=ref,tracks=len(obs),scenes=len(scenes),
                  recovery_rate_delta=metric(0),restricted_recovery_seconds_delta=metric(1),final_deg_delta=metric(2)))
    atomic_json(root/'B2_RESOURCE_CURVES.json',dict(scope='development only; finalize each curve from complete cells',
       recovery_time_grid_seconds=ticks.tolist(),groups=groups,scene_paired=pairs,
       note='Original is the fixed-step optimizer on privileged Oracle Loss; historical TimeAdaptiveSGD is diagnostic only'))
    return groups

def figure(root,groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths=defaultdict(list)
    for row in groups:
        if row['split']=='validation' and row['alpha'] is not None and row['tracks']==row['expected']:
            if row['source']=='line-b-fair' or row['arm'] in ('Original','Powell'):
                paths[row['arm']].append(row)
    if not paths:
        return
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    for name,rows in sorted(paths.items()):
        rows=sorted(rows,key=lambda r:r['median_slot_ms'])
        x=[r['median_slot_ms'] for r in rows]
        for ax,y in zip(axes,([r['recovery']['0.5']['rate'] for r in rows],
                              [r['recovery']['0.5']['restricted_mean_s'] for r in rows],
                              [r['final_so3_deg'][1] if r['final_so3_deg'] else np.nan for r in rows])):
            ax.plot(x,y,marker='o',label=name)
    for ax,y in zip(axes,('Stable 0.5° recovery rate','Restricted recovery time (s)','Median final SO(3) error (°)')):
        ax.set(xlabel='Median available compute time per frame (ms)',ylabel=y)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.savefig(root/'B2_RESOURCE_CURVES_VALIDATION.png',dpi=170)
    plt.close(fig)
