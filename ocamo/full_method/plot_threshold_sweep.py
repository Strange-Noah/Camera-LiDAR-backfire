"""Render fixed sweep results only; no trajectory or threshold recomputation."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);a=p.parse_args();out=a.results
    rows=[r for r in json.loads((out/'summary.json').read_text()) if r['split']=='all']
    off=json.loads((out/'off-reference.json').read_text());off_mean=sum(r['off']['final_degrees'] for r in off)/len(off)
    colors={'old_3609':'#2878b5','new_10000':'#d45a28'}
    def draw(ax,panel):
        for name,color in colors.items():
            points=[r for r in rows if r['model']==name]
            points=sorted([r for r in points if r['threshold'] is not None],key=lambda r:r['threshold']) if panel==0 else sorted(points,key=lambda r:r['acceptance_rate'])
            x=[r['threshold'] if panel==0 else 100*r['acceptance_rate'] for r in points]
            y=[100*r['acceptance_rate'] if panel==0 else r['mean_final_degrees'] if panel==1 else r['updates'] for r in points]
            ax.plot(x,y,'-o',color=color,label=name.replace('_',' '),markersize=4)
            ref=next(r for r in points if r['setting']=='reference')
            xx=ref['threshold'] if panel==0 else 100*ref['acceptance_rate']
            yy=100*ref['acceptance_rate'] if panel==0 else ref['mean_final_degrees'] if panel==1 else ref['updates']
            ax.scatter([xx],[yy],s=130,marker='*',color=color,edgecolors='black',linewidths=.6,zorder=5)
        ax.grid(alpha=.2)
        if panel==0:
            ax.set_xscale('symlog',linthresh=1)
            ax.axhline(100,color='gray',linestyle=':',linewidth=1)
            ax.set(xlabel='Raw acceptance threshold (symlog scale)',ylabel='Observed acceptance (%)',title='A · Threshold vs acceptance')
            ax.text(.02,.04,'Accept-all: −∞ (100%)\nStars: original operating points',transform=ax.transAxes,fontsize=8)
        elif panel==1:
            ax.axhline(off_mean,color='black',linestyle='--',linewidth=1,label='Preselection Off')
            ax.set(xlabel='Observed acceptance (%)',ylabel='Mean final SO(3) error (°)',title='B · Acceptance vs calibration error')
        else:
            ax.axhline(360,color='black',linestyle='--',linewidth=1,label='Off: 360 updates')
            ax.set(xlabel='Observed acceptance (%)',ylabel='Total valid optimizer updates',title='C · Acceptance vs valid updates')
        ax.legend(fontsize=8)
    fig,axes=plt.subplots(1,3,figsize=(16,4.6))
    for i,ax in enumerate(axes):draw(ax,i)
    fig.suptitle('Frozen classifiers · same 12 trajectories × 40 observations · fixed validation-derived grid')
    fig.tight_layout();fig.savefig(out/'threshold-comparison.png',dpi=170);plt.close(fig)
    for i,name in enumerate(['threshold-acceptance','acceptance-error','acceptance-updates']):
        fig,ax=plt.subplots(figsize=(6,4));draw(ax,i);fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=170);plt.close(fig)


if __name__=='__main__':main()
