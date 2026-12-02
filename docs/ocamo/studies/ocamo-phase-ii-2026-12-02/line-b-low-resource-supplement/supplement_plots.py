"""Plot released CPU3M resource and recovery summary."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def plot(source,path):
    rows=json.loads(source.read_bytes())['groups']
    order=['alpha-0.01','alpha-0.02','original-matched','alpha-0.05','alpha-0.1','alpha-0.25','alpha-0.5','alpha-1']
    names=['1%','2%','Original P95','5%','10%','25%','50%','100%']
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for arm in sorted({x['arm'] for x in rows}):
        r={x['slot']:x for x in rows if x['arm']==arm and x['split']=='test'}
        x=[i for i,key in enumerate(order) if key in r]; v=[r[order[i]] for i in x]
        for ax,metric in zip(axes,(lambda g:g['recovery']['0.5']['count']/g['tracks'],
            lambda g:g['recovery']['0.5']['restricted_mean_s'],
            lambda g:g['final_so3_deg'][0] if g['final_so3_deg'] else float('nan')),strict=True):
            ax.plot(x,[metric(t) for t in v],'o-',label=arm.removeprefix('current--'))
    for ax,name in zip(axes,('Stable ≤0.5°','Restricted mean recovery (s)','Final median SO(3) error (°)'),strict=True):
        ax.set(xticks=range(len(order)),xticklabels=names,ylabel=name)
        ax.tick_params(axis='x',rotation=35);ax.grid(alpha=.22)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(path,dpi=160)
if __name__=='__main__':plot(*map(Path,sys.argv[1:3]))
