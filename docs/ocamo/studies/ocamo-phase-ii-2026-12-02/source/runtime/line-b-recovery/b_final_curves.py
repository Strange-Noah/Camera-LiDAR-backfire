"""Scientific curve output from accepted fixed-plan replays, preserving partial coverage."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from phase_ii.common import atomic_json,population
from fair_curves import case,horizon

def build(root,previous,stage):
    plan=json.loads((root/f'B_FINAL_PLAN_{stage}.json').read_bytes())
    selected=json.loads((root/'B2_PRETEST_FREEZE.json').read_bytes())
    tracks=population('test') if stage=='test' else population('train')+population('validation')
    matrix=plan['matrix'][:]
    if stage=='ratios' and not any(entry['alpha']==.5 for entry in matrix):
        matrix.append(dict(alpha=.5,arms=selected['methods']))
    groups=[]
    paired_rows={}
    for entry in matrix:
        alpha=entry['alpha']
        for method in entry['arms']:
            rows=defaultdict(list)
            for idx,track in enumerate(tracks):
                result=case(root,idx,track,method,alpha,'line-b-fair')
                if result is None and stage=='ratios' and alpha==.5 and not selected['alternate_hardware']:
                    result=case(previous,idx,track,method,alpha,'line-b-fair')
                rows.setdefault(track.partition,[])
                if result is not None:
                    rows[track.partition].append((track.scene,idx,result))
            for split,sample in rows.items():
                n=len(sample)
                expected=sum(t.partition==split for t in tracks)
                if not sample:
                    groups.append(dict(split=split,arm=method,alpha=alpha,tracks=0,expected=expected))
                    continue
                entries=[r for s,i,r in sample]
                paired_rows[(split,alpha,method)]={i:(scene,r) for scene,i,r in sample}
                errors=[r['final_so3_error'] for r in entries if r['final_so3_error'] is not None]
                thresholds={}
                for threshold in ('0.5','1.0','2.0'):
                    events=[r['stable_calibration'][threshold] for r in entries]
                    times=[x['output_time'] for x in events if x is not None]
                    restricted=[min(horizon(row),event['output_time']) if event else horizon(row)
                                for row,event in zip(entries,events,strict=True)]
                    thresholds[threshold]=dict(stable=len(times),fraction=len(times)/n,
                       conditional_median_seconds=float(np.median(times)) if times else None,
                       restricted_mean_seconds=float(np.mean(restricted)))
                latency=[q['output_latency']*1000 for r in entries for q in r['trace']
                         if q['fresh_output'] and q['output_latency'] is not None]
                groups.append(dict(split=split,arm=method,alpha=alpha,tracks=n,expected=expected,
                   output_latency_ms_p50_p95_p99=np.quantile(latency,[.5,.95,.99]).tolist() if latency else None,
                   fresh_observation_outputs=len(latency),
                   scenes=len(set(s for s,i,r in sample)),recovery=thresholds,
                   median_slot_ms=1000*float(np.median([t['slot_allowance'] for r in entries for t in r['trace']])),
                   final_error_median=float(np.median(errors)) if errors else None,
                   no_output=n-len(errors),
                   source='preceding CPU3G Pod for half-share replays where reused' if stage=='ratios' and alpha==.5 and not selected['alternate_hardware'] else selected['hardware'],
                   event_totals={k:sum(r[k] for r in entries) for k in ('slot_overruns','quota_boundaries','next_arrival_misses')}))
    # All primary contrasts keep fixed target support unless they explicitly compare scope.
    comparisons=[('current--Schaul','current--SchaulFixed')]
    locals=[x for x in selected['methods'] if x.startswith('current--') and '--Schaul' not in x and x.count('--')==1]
    for method in ['current--Schaul',*locals]:
        comparisons.append((method.replace('current','prefix',1),method))
    for method in locals:
        comparisons.append((method,'current--Schaul'))
        comparisons.append((method.replace('current','prefix',1),'prefix--Schaul'))
    winner=selected.get('best_combination',selected['selected']); comparisons.append((winner,'--'.join(winner.split('--')[:2])))
    paired=[]
    rng=np.random.default_rng(20261201)
    for split,alpha in sorted({(k[0],k[1]) for k in paired_rows}):
        for method,anchor in dict.fromkeys(comparisons):
            a=paired_rows.get((split,alpha,method),{})
            b=paired_rows.get((split,alpha,anchor),{})
            scenes=defaultdict(list)
            for i in sorted(a.keys()&b.keys()):
                scene,x=a[i]; ref,y=b[i]
                if scene!=ref:raise ValueError('paired scene identity')
                ex=x['stable_calibration']['0.5']; ey=y['stable_calibration']['0.5']
                h=min(horizon(x),horizon(y))
                dx=min(ex['output_time'],h) if ex else h
                dy=min(ey['output_time'],h) if ey else h
                fx=x['final_so3_error'];fy=y['final_so3_error']
                scenes[scene].append([float(bool(ex))-float(bool(ey)),dx-dy,
                                      fx-fy if fx is not None and fy is not None else np.nan])
            if not scenes:continue
            obs=np.vstack(list(scenes.values()))
            sums=np.vstack([np.nansum(m,axis=0) for m in scenes.values()])
            counts=np.vstack([np.sum(np.isfinite(m),axis=0) for m in scenes.values()])
            draw=rng.integers(0,len(scenes),(2000,len(scenes)))
            num=sums[draw].sum(axis=1); den=counts[draw].sum(axis=1)
            boot=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
            def metric(i):
                valid=boot[:,i][np.isfinite(boot[:,i])]
                return dict(mean=float(np.nanmean(obs[:,i])),ci95=np.quantile(valid,[.025,.975]).tolist()) if len(valid) else None
            paired.append(dict(split=split,alpha=alpha,method=method,reference=anchor,
                         tracks=len(obs),scenes=len(scenes),stable_rate_delta=metric(0),
                         restricted_time_delta_s=metric(1),final_so3_delta_deg=metric(2)))
    atomic_json(root/f'B2_{stage.upper()}_RESOURCE_CURVES.json',dict(groups=groups,population=selected['population_sha256'],
         stage=stage,scene_paired=paired,complete=all(r['tracks']==r['expected'] for r in groups)))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    split='test' if stage=='test' else 'validation'
    by_method=defaultdict(list)
    for r in groups:
        if r['split']==split and r['tracks']==r['expected']:
            by_method[r['arm']].append(r)
    if not by_method:return
    fig,ax=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for method,series in sorted(by_method.items()):
        series=sorted(series,key=lambda r:r['median_slot_ms'])
        x=[r['median_slot_ms'] for r in series]
        for axes,metric in zip(ax,(lambda r:r['recovery']['0.5']['fraction'],
                                    lambda r:r['recovery']['0.5']['restricted_mean_seconds'],
                                    lambda r:r['final_error_median'])):
            axes.plot(x,[metric(r) for r in series],label=method,marker='o')
    for axes,label in zip(ax,('Stable recovery rate at 0.5°','Restricted recovery time (s)','Median final SO(3) error (°)')):
        axes.set(xlabel='Median wall-clock allowance (ms)',ylabel=label)
        axes.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    fig.savefig(root/f'B2_{stage.upper()}_RESOURCE_CURVES.png',dpi=170)
    plt.close(fig)
