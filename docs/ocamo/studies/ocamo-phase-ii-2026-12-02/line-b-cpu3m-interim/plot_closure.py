"""Render matched CPU3M Test figures from accepted receipt data."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(sys.argv[1])
rows=json.loads((base/'B2_TEST_ABCG.json').read_bytes())['stats']
labels={'current--SchaulFixed':'Fixed Schaul','current--Schaul':'Adaptive Schaul',
        'current--BOBYQA':'Current BOBYQA','current--BOBYQA--Grid':'Current BOBYQA + Grid',
        'prefix--BOBYQA':'Prefix BOBYQA','prefix--Schaul':'Prefix Schaul'}
fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for arm,label in labels.items():
    run=sorted((r for r in rows if r['arm']==arm+'/0.5'),key=lambda r:r['prefix'])
    for ax,name,desc in zip(axs.ravel(),'ABCG',('Estimate to bank optimum (°)','Bank optimum to GT (°)',
                                               'Estimate to GT (°)','Cumulative loss gap')):
        ax.plot([r['prefix'] for r in run],[r[name+'_median'] for r in run],marker='o',label=label)
        ax.set(title=f'Curve {name}',xlabel='Frame prefix',ylabel=desc,xticks=(5,10,20,40))
        ax.grid(alpha=.24)
        if name!='B':ax.set_yscale('symlog',linthresh=.001)
axs[0,0].legend(fontsize=7)
fig.savefig(base/'B2_TEST_ABCG_50.png',dpi=170)
plt.close(fig)
groups={r['method']:r for r in json.loads((base/'B12_50_PERCENT_RESULTS.json').read_bytes())['groups'] if r['split']=='test'}
names=['baseline','b1_only','budget_adaptive_original','b2_only','b1_plus_b2','bound_control','b12_integrated']
arms=['Fixed','Fixed + RAEE','Adaptive Schaul','B2','B2 + RAEE','Bound control','Integrated']
fig,axs=plt.subplots(1,3,figsize=(11,4),layout='constrained')
for i,(ax,key,title) in enumerate(zip(axs,('stable','restricted_time_s','worker_cpu_s_median'),
                   ('Stable recovery / 108','Restricted recovery (s)','Median worker CPU (s)'))):
    ax.barh(arms,[groups[n][key] for n in names],color='#295976')
    ax.invert_yaxis()
    ax.set_xlabel(title)
    ax.grid(axis='x',alpha=.23)
    if i:ax.tick_params(labelleft=False)
fig.savefig(base/'B12_TEST_50.png',dpi=170)
