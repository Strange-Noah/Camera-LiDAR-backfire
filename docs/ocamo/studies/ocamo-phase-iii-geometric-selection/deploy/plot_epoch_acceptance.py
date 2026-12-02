"""Plot matched first-epoch measurement series."""
from pathlib import Path
from collections import defaultdict
import gzip,json,sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

source,output=map(Path,sys.argv[1:3])
with gzip.open(source,'rt') as data:
    next(data)
    groups=defaultdict(list)
    for line in data:
        row=json.loads(line)
        if row['kind']=='train_epoch01':
            groups[row['architecture']].append(row['result'])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
pal={'N0':'#23776b','N1-medium':'#32619b','N2':'#bc583e','N3':'#6d5190'}
panels=[('loss','R response-imitation loss','log'),('frame_mean_hard_minimum','True hard minimum','linear'),
        ('projection_saturated_fraction','Projected coordinates at bounds','linear'),('gradient_l2','Gradient norm','symlog')]
for ax,(key,label,scale) in zip(axs.ravel(),panels):
    for name in ('N0','N1-medium','N2'):
        rows=groups[name]
        assert len(rows)==84
        x=[r['update'] for r in rows]
        y=[r[key] for r in rows]
        windows=[sum(y[max(0,i-6):i+1])/len(y[max(0,i-6):i+1]) for i in range(len(y))]
        ax.plot(x,y,color=pal[name],alpha=.14,linewidth=.8)
        ax.plot(x,windows,color=pal[name],linewidth=1.7,label=name)
    ax.set(xlabel='Matched track update',ylabel=label)
    if scale=='symlog':ax.set_yscale(scale,linthresh=1e-5)
    else:ax.set_yscale(scale)
    ax.grid(alpha=.2)
    if key=='frame_mean_hard_minimum':
        ax.axhline(0,color='#7a7a7a',linewidth=.8,linestyle='--')
axs[0,0].legend(frameon=False)
fig.savefig(output/'matched-epoch-direct-curves.png',dpi=185)
plt.close(fig)
fig,ax=plt.subplots(figsize=(7,3.7),layout='constrained')
rows=groups['N3']
ax.plot([r['update'] for r in rows],[r['loss'] for r in rows],color=pal['N3'],linewidth=1.3)
ax.set(xlabel='Matched track update',ylabel='N3 balanced prediction MSE',yscale='log')
ax.grid(alpha=.25)
fig.savefig(output/'matched-epoch-n3-prediction.png',dpi=185)
