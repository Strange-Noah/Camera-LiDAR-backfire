"""Render matched projection controls and effective-set gradient evidence."""
import json,sys
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d=Path(sys.argv[1])
summary=json.loads((d/'projection-summary.json').read_bytes())
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
colors={'W0-hard':'#335f91','W0-smooth':'#649eba','Wv-hard':'#a04454','Wv-smooth':'#2c796e'}
for case,ax in enumerate(axes.ravel()):
    for p in sorted(d.glob(f'control-{case:02}-*.json')):
        r=json.loads(p.read_bytes()); q=r['curve'];label=r['condition']
        ax.plot([t['update'] for t in q],[mean(f['held_out_hard_minimum'] for f in t['frames']) for t in q],
                color=colors[label],label=label,linewidth=1.45)
    ax.set(title=f"Stage S case {case+1} ({'five frames' if case==3 else 'one frame'})",
           xlabel='Matched update',ylabel='Held-out hard minimum')
    ax.grid(alpha=.2)
    ax.axhline(0,color='#737373',linestyle='--',linewidth=.75)
axes[0,0].legend(frameon=False,fontsize=8)
fig.savefig(d/'projection-control-held-out.png',dpi=165)
plt.close(fig)
g=summary['checkpoint_audit'];names=list(g)
fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
x=np.arange(len(names));width=.24
for j,(key,label) in enumerate([('all','All'),('true_effective','True effective'),('observable_effective','Observable effective')]):
    axes[0].bar(x+(j-1)*width,[g[a]['groups'][key]['at_zero']*100 for a in names],width,label=label)
axes[0].set(xticks=x,xticklabels=names,ylabel='Coordinates at zero (%)')
axes[0].legend(frameon=False,fontsize=8)
axes[1].bar(names,[g[a]['groups']['true_effective']['nonzero_weight_but_zero_score_frames'] for a in names],color='#335f91')
axes[1].set(ylabel='Frames with nonzero weight gradient\nand zero score gradient',ylim=(0,120))
for ax in axes:ax.grid(axis='y',alpha=.2)
fig.savefig(d/'effective-gradient-audit.png',dpi=165)
