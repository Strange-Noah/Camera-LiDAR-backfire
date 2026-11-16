"""Render shared benchmark summaries without selecting favorable trajectories."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False)
    rows=[]
    for name in ['development-off','comparison-carla','comparison-off','comparison-on','noise-off','noise-on']:
        obj=json.loads((a.root/name/'results.json').read_text())
        rows.extend(dict(r,run=name,dataset=obj['dataset']) for r in obj['sequences'])
    checkpoints=json.loads((a.root/'checkpoints/checkpoints.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for metric in ['accuracy','balanced_accuracy']:
        axes[0].plot([r['training_frames'] for r in checkpoints['checkpoints']],
                     [r['validation'][metric] for r in checkpoints['checkpoints']],marker='o',label=metric)
    for cp in checkpoints['checkpoints']:
        name='development-'+cp['checkpoint']
        data=json.loads((a.root/name/'results.json').read_text())
        group=[dict(r,run=name,dataset='nuscenes') for r in data['sequences']]
        rows.extend(group)
        axes[1].scatter(cp['training_frames'],mean(r['recovery_ratio'] for r in group),color='C0')
    baseline=[r for r in rows if r['run']=='development-off']
    axes[1].axhline(mean(r['recovery_ratio'] for r in baseline),ls=':',color='gray',label='Preselection off')
    axes[0].set(xlabel='Unique training observations',ylabel='Fixed validation score',ylim=(0,1))
    axes[0].legend()
    axes[1].set(xlabel='Unique training observations',ylabel='Mean final / initial error')
    axes[1].legend()
    fig.tight_layout();fig.savefig(a.output/'checkpoint-scaling.png',dpi=150);plt.close(fig)
    noise=[r for r in rows if r['run'].startswith('noise-')]
    fig,ax=plt.subplots(figsize=(6,5))
    for run in ['noise-off','noise-on']:
        rr=[r for r in noise if r['run']==run]
        ax.scatter([r['initial_degrees'] for r in rr],[r['final_degrees'] for r in rr],label=run,alpha=.65)
    maximum=max(max(r['initial_degrees'],r['final_degrees']) for r in noise)
    ax.plot([0,maximum],[0,maximum],ls=':',color='gray')
    ax.set(xlabel='Initial SO(3) error (degrees)',ylabel='Final SO(3) error (degrees)')
    ax.legend();fig.tight_layout();fig.savefig(a.output/'initial-final.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    aggregates={}
    for run in ['noise-off','noise-on']:
        levels=sorted({r['sigma'] for r in noise})
        stats=[]
        for sigma in levels:
            rr=[r for r in noise if r['run']==run and r['sigma']==sigma]
            stats.append({'sigma':sigma,'n':len(rr),'mean_ratio':mean(r['recovery_ratio'] for r in rr),
                'median_ratio':median(r['recovery_ratio'] for r in rr),
                'improved':sum(r['outcome']=='IMPROVED' for r in rr),
                'no_updates':sum(r['outcome']=='NO_VALID_UPDATE' for r in rr),
                'mean_final':mean(r['final_degrees'] for r in rr),
                'residual_band_rates':{str(b):mean(r['final_degrees']<=b for r in rr) for b in (.1,.25,.5,1.)}})
        aggregates[run]=stats
        axes[0].plot(levels,[r['mean_ratio'] for r in stats],marker='o',label=run)
        axes[1].plot(levels,[r['mean_final'] for r in stats],marker='o',label=run)
        axes[2].plot(levels,[r['improved']/r['n'] for r in stats],marker='o',label=run)
    for ax,ylabel in zip(axes,['Mean final / initial','Mean final error (degrees)','Fraction improved']):
        ax.set(xlabel='Injected sigma per axis (degrees)',ylabel=ylabel);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(a.output/'noise-recovery.png',dpi=150);plt.close(fig)
    fields=['run','dataset','scene','seed','sigma','initial_degrees','final_degrees','recovery_ratio',
            'absolute_reduction_degrees','relative_reduction','outcome','accepted','updates']
    with (a.output/'trajectories.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields,extrasaction='ignore',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    summary={'noise':aggregates,'checkpoints':checkpoints,'comparison':{}}
    for run in sorted({r['run'] for r in rows if not r['run'].startswith('noise-')}):
        rr=[r for r in rows if r['run']==run]
        summary['comparison'][run]={'n':len(rr),'mean_initial':mean(r['initial_degrees'] for r in rr),
            'mean_final':mean(r['final_degrees'] for r in rr),
            'mean_ratio':mean(r['recovery_ratio'] for r in rr),'median_ratio':median(r['recovery_ratio'] for r in rr),
            'improved':sum(r['outcome']=='IMPROVED' for r in rr),
            'no_updates':sum(r['outcome']=='NO_VALID_UPDATE' for r in rr),
            'accepted':sum(r['accepted'] for r in rr),'updates':sum(r['updates'] for r in rr)}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
