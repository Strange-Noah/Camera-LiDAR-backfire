from pathlib import Path
from io import BytesIO
import json
from statistics import mean

from botocore.exceptions import ClientError
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import module_ii_final_reduce as r

root=Path(__file__).parent
i_ref=r.read(json.loads((root/'module-i-aggregate-ref.json').read_bytes()))['outputs']['FINAL_SCIENTIFIC_SUMMARY.json']
ii_ref=json.loads((root/'module-ii-aggregate-ref.json').read_bytes())
i=r.read(i_ref)
ii=r.read(ii_ref)
assert i['population']==ii['tracks']==108
palette={'S':'#41678B','Q':'#008076','T':'#C26536','GQ':'#79B7AB','GT':'#CB9A7E'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.facecolor':'white'})
outputs={}

def save(name,fig):
    stream=BytesIO()
    fig.savefig(stream,format='png',dpi=180,bbox_inches='tight')
    body=stream.getvalue()
    digest=r.sha256(body).hexdigest()
    key=f'projects/ocamo/phase-iv/formal/{r.freeze_hash}/figures/{name}_{digest[:12]}.png'
    try:
        r.client.put_object(Bucket=r.bucket,Key=key,Body=body,IfNoneMatch='*',ContentType='image/png')
    except ClientError as error:
        if error.response['Error']['Code'] not in ('412','PreconditionFailed'):
            raise
    with r.client.get_object(Bucket=r.bucket,Key=key)['Body'] as received:
        assert received.read()==body
    outputs[name]={'key':key,'sha256':digest,'bytes':len(body)}
    plt.close(fig)

models=['Original OCaMo','Uniform','Conditional v1','Numerical Oracle','N2','N3']
m=i['per_method']
y=np.arange(len(models))
color=['#89949B','#89949B','#41678B','#008076','#C26536','#826BA3']
fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for index,(ax,label) in enumerate(zip(axes,('Final online SO(3) error (°)','Stable 0.5° recovery (%)','0.5° finite-bank success (%)'))):
    for j,name in enumerate(models):
        if index==0: value=m[name]['online']['final_so3']
        elif index==1: value=m[name]['online']['stable_0.5']*100
        else:
            cell=m[name].get('fixed_bank')
            value=cell['success_0p5']/540*100 if cell else None
        if value is not None:
            ax.barh(j,value,color=color[j])
        else:
            ax.text(1,j,'Geometry reference: Uniform',va='center',fontsize=8)
    ax.set_xlabel(label)
    ax.set_yticks(y,models if index==0 else [])
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.2)
fig.suptitle('Historical Test · 108 trajectories, 540 shared banks',x=.015,ha='left')
save('module_i_online_and_finite_bank',fig)

offline=ii['offline']
names=['A_deg','B_deg','C_deg','G']
fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained',gridspec_kw={'width_ratios':[3,1]})
for arm,shift in (('Q',-.17),('T',.17)):
    rows=[v for k,v in offline['matched'].items() if k.endswith('/1.0/'+arm)]
    vals=[mean(row[name]['mean'] for row in rows) for name in names]
    axes[0].bar(np.arange(3)+shift,vals[:3],width=.32,color=palette[arm],label=arm)
    axes[1].bar(shift,vals[3],width=.32,color=palette[arm])
axes[0].set_xticks(range(3),('A: local–bank','B: bank–truth','C: local–truth'))
axes[0].set_ylabel('Rotation distance (°)')
axes[0].legend(title='Q: BOBYQA · T: Analytical Trust')
axes[1].set_xticks([0],['G: local–bank'])
axes[1].set_ylabel('Loss difference')
fig.suptitle('Matched fixed-weight search · 540 banks',x=.015,ha='left')
save('module_ii_curve_ab_c_g',fig)

fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
labels=['Both correct','Rescuable','Harmful','Far-preferred failure','Uncertain']
colors=['#708DA9','#008076','#C26536','#B6BDC2','#716895']
for pos,(ep,arm) in enumerate((ep,arm) for ep in ('0.5','1.0','2.0') for arm in 'QT'):
    rows=[v for k,v in offline['matched'].items() if k.endswith('/'+ep+'/'+arm)]
    left=0
    for c,(label,color_) in enumerate(zip(labels,colors)):
        value=sum(row['classification'][f'S{c}'] for row in rows)/540*100
        ax.barh(pos,value,left=left, color=color_,label=label if pos==0 else None)
        left+=value
ax.set_yticks(range(6),[f'{ep}° · {arm}' for ep in ('0.5','1.0','2.0') for arm in 'QT'])
ax.invert_yaxis()
ax.set_xlim(0,100)
ax.set_xlabel('Share of matched banks (%)')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,frameon=False)
ax.set_title('Finite-bank rescue, harm and objective preference',loc='left')
save('module_ii_finite_bank_attribution',fig)

intel=ii['timings_and_outcomes_by_cpu']['Intel(R) Xeon(R) CPU @ 2.20GHz']['absolute']
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for s,ax_index in [('00',0),('02',1),('05',2)]:
    arms=['S','Q','T','GQ','GT'] if s=='00' else ['S','Q','T']
    for j,arm in enumerate(arms):
        m=intel[f'II-{s}-optimizer_only-{arm}']
        offset=(j-(len(arms)-1)/2)*.12
        for ax,metric,multiplier in zip(axes,('stable_1.0','fresh_output_fraction'),(100,100)):
            ax.bar(ax_index+offset,m[metric]['mean']*multiplier,width=.11,color=palette[arm],
                   label=arm if s=='00' and ax is axes[0] else None)
for ax,label in zip(axes,('Stable 1° recovery (%)','Fresh output (%)')):
    ax.set_xticks(range(3),('23.166 ms','2% interval','5% interval'))
    ax.set_ylabel(label)
    ax.grid(axis='y',alpha=.2)
axes[0].legend(ncol=3,frameon=False,fontsize=8)
fig.suptitle('Optimizer-only · 98 Intel trajectories; both end-to-end modes had zero fresh output',x=.015,ha='left')
save('module_ii_budget_and_fresh_output',fig)

fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
frames=[0,4,9,19,39]
for key,color,label in [('far->near','#008076','Far → near'),('near->far','#C26536','Near → far')]:
    ax.plot(frames,[offline['cumulative'][f'{f:02d}/1.0'].get(key,0) for f in frames],
            color=color,label=label,marker='o')
ax.set_xticks(frames)
ax.set_xlabel('Last observation index in prefix')
ax.set_ylabel('Historical Test trajectories')
ax.set_title('1° objective preference: current → cumulative',loc='left')
ax.legend(frameon=False)
ax.grid(axis='y',alpha=.2)
save('module_ii_current_to_cumulative',fig)

index={'freeze_sha256':r.freeze_hash,'module_i_statistics':i_ref,
       'module_ii_statistics':ii_ref,'figures':outputs}
body=(json.dumps(index,sort_keys=True,indent=2)+'\n').encode()
digest=r.sha256(body).hexdigest()
key=f'projects/ocamo/phase-iv/formal/{r.freeze_hash}/figures/FIGURES_I_II_{digest[:12]}.json'
try:
    r.client.put_object(Bucket=r.bucket,Key=key,Body=body,IfNoneMatch='*')
except ClientError as error:
    if error.response['Error']['Code'] not in ('412','PreconditionFailed'):
        raise
ref={'key':key,'sha256':digest,'bytes':len(body)}
assert r.read(ref)==index
(root/'phase-iv-figures-i-ii-ref.json').write_text(json.dumps(ref)+'\n')
print(ref)
