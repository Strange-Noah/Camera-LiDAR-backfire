"""Build three descriptor ceiling figures from the final verified aggregate."""
from io import BytesIO
from pathlib import Path
import json

from botocore.exceptions import ClientError
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import module_ii_final_reduce as r

root=Path(__file__).parent
source=json.loads((root/'module-iii-aggregate-ref.json').read_bytes())
doc=r.read(source)
assert doc['tracks']==108 and doc['banks']==540 and doc['frames']==4320
fields=doc['statistics']
colors=dict(X0='#41678B',Xphysics='#008076',Xnew='#C26536')
refs={}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.facecolor':'white'})

def publish(name,body,kind):
    digest=r.sha256(body).hexdigest()
    key=f'projects/ocamo/phase-iv/formal/{r.freeze_hash}/figures/{name}_{digest[:12]}.{kind}'
    content_type='image/png' if kind=='png' else 'application/json'
    try:
        r.client.put_object(Bucket=r.bucket,Key=key,Body=body,IfNoneMatch='*',ContentType=content_type)
    except ClientError as error:
        if error.response['Error']['Code'] not in ('412','PreconditionFailed'):
            raise
    with r.client.get_object(Bucket=r.bucket,Key=key)['Body'] as stream:
        assert stream.read()==body
    return {'key':key,'sha256':digest,'bytes':len(body)}

def save(name,fig):
    file=BytesIO()
    fig.savefig(file,format='png',dpi=180,bbox_inches='tight')
    refs[name]=publish(name,file.getvalue(),'png')
    plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained')
for ax,stratum in zip(axes,('all','top_10','top_01')):
    for descriptor,color in colors.items():
        x,y=[],[]
        for k in ('8','32','128'):
            stats=fields['response_prediction'][f'{descriptor}/{k}/{stratum}']
            if stats.get('neighbor_radius_p50',{}).get('mean') is not None and stats.get('signed_conflict_rate',{}).get('mean') is not None:
                x.append(stats['neighbor_radius_p50']['mean'])
                y.append(stats['signed_conflict_rate']['mean']*100)
        ax.plot(x,y,'o-',color=color,label=descriptor)
    ax.set_title({'all':'All sampled features','top_10':'Top 10% response','top_01':'Top 1% response'}[stratum])
    ax.set_xlabel('Mean trajectory median neighbor radius')
    ax.grid(alpha=.2)
axes[0].set_ylabel('Signed conflict rate (%)')
axes[-1].legend(frameon=False)
fig.suptitle('Response conflict · Train neighbors on held-out scenes',x=.015,ha='left')
save('module_iii_descriptor_distance_conflict',fig)

geom=fields['finite_bank_certificates']
fig,axes=plt.subplots(1,3,figsize=(10.5,3.5),layout='constrained')
steps=['2','4','6','8','exact']
for ax,ep in zip(axes,('0.5','1.0','2.0')):
    free=geom[f'Free/{ep}']['FEASIBLE']['mean']*100
    ax.axhline(free,color='#8A9399',ls='--',label='Free direct solver')
    for descriptor,color in colors.items():
        conditions=[f'{descriptor}:approximate:{depth}' for depth in steps[:-1]]+[f'{descriptor}:exact']
        f=[geom[f'{cond}/{ep}']['FEASIBLE']['mean']*100 for cond in conditions]
        ax.plot(range(5),f,'o-',color=color,label=descriptor)
    ax.set_xticks(range(5),steps)
    ax.set_xlabel('Approximate grouping depth / exact')
    ax.set_title(ep+'° threshold')
    ax.set_ylim(0,105)
    ax.grid(alpha=.2)
axes[0].set_ylabel('Certified feasible banks (%)')
axes[-1].legend(frameon=False,fontsize=8)
fig.suptitle('Finite-bank geometry · 540 banks',x=.015,ha='left')
save('module_iii_geometric_feasibility',fig)

i_index=r.read(json.loads((root/'module-i-aggregate-ref.json').read_bytes()))
module_i=r.read(i_index['outputs']['FINAL_SCIENTIFIC_SUMMARY.json'])
fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
labels=['Free direct solver','Xnew exact direct solver','Xnew approximate:8 feasible','N2 measured success','Numerical Oracle measured success']
keys=('Free','Xnew:exact','Xnew:approximate:8')
percent=[geom[f'{cond}/0.5']['FEASIBLE']['mean']*100 for cond in keys]
percent += [module_i['per_method'][name]['fixed_bank']['success_0p5']/540*100
            for name in ('N2','Numerical Oracle')]
y=np.arange(len(labels))
ax.barh(y,percent,color=['#5B8FB3']*3+['#C26536','#008076'])
ax.set_yticks(y,labels)
ax.invert_yaxis()
ax.set_xlim(0,106)
for j,v in enumerate(percent):
    ax.text(v+1,j,f'{v:.1f}%',va='center')
ax.set_xlabel('Share of 540 banks (%)')
ax.set_title('0.5° finite-bank feasible witnesses and measured solutions',loc='left')
ax.grid(axis='x',alpha=.2)
save('phase_iv_three_ceiling_layers',fig)

index={'freeze_sha256':r.freeze_hash,'module_iii_statistics':source,'figures':refs}
ref=publish('FIGURES_III',(json.dumps(index,sort_keys=True,indent=2)+'\n').encode(),'json')
(root/'phase-iv-figures-iii-ref.json').write_text(json.dumps(ref)+'\n')
print(json.dumps(ref))
