"""Plot fixed-case average trajectories for the checkpoint recovery controls."""
import json,sys
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
panels=[('reactivation_fraction','Effective features reactivated (%)',100),
        ('true_effective_mass_share','True effective weight mass (%)',100),
        ('true_score_gradient_l2','Effective score gradient L2',1),
        ('R','Response imitation loss R',1),
        ('held_out_hard_minimum','Held-out hard minimum',1),
        ('held_out_correct','Held-out correctness (%)',100)]
fig,axs=plt.subplots(3,2,figsize=(10,9),layout='constrained')
pal={'W0-hard':'#335f91','W0-smooth':'#689ab9','Wv-hard':'#a04454','Wv-smooth':'#2c796e'}
for arm,color in pal.items():
    cases=[json.loads((root/f'case-{c:02}-{arm}.json').read_bytes())['trace'] for c in range(4)]
    for ax,(key,label,scale) in zip(axs.ravel(),panels,strict=True):
        def sample(row):
            values=[f[key] for f in row['frames'] if f[key] is not None]
            return mean(values) if values else 0.
        series=[scale*mean(sample(trace[i]) for trace in cases) for i in range(101)]
        ax.plot(range(101),series,label=arm,color=color,linewidth=1.4)
        ax.set(xlabel='Recovery updates',ylabel=label)
        ax.grid(alpha=.2)
        if key=='true_score_gradient_l2':ax.set_yscale('symlog',linthresh=1e-7)
axs[0,0].legend(frameon=False,fontsize=8)
fig.savefig(root/'recovery-curves.png',dpi=165)
