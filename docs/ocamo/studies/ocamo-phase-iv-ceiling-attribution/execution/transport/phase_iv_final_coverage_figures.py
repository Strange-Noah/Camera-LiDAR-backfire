"""Publish fixed-frame A/B/C/G curves and measured CPU resource chart."""
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone
import json

from botocore.exceptions import ClientError
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from phase_iv_final_archive import checked_bytes, ref, r, root, save, uri

work=Path(__file__).parent
old=ref('final-acceptance-ref.json')
acceptance=r.read(old)
ii=r.read(acceptance['statistics']['II'])
bill=r.read(acceptance['billing_and_release'])
assert ii['matched_frames']==540 and bill['provider']['all_session_slots_released']
refs={}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.facecolor':'white'})

def chart(name,fig):
    buffer=BytesIO()
    fig.savefig(buffer,format='png',dpi=180,bbox_inches='tight')
    raw=buffer.getvalue()
    digest=r.sha256(raw).hexdigest()
    key=f'{root}/{name}_{digest[:12]}.png'
    try:
        r.client.put_object(Bucket=r.bucket,Key=key,Body=raw,IfNoneMatch='*',ContentType='image/png')
    except ClientError as error:
        if error.response['Error']['Code'] not in ('412','PreconditionFailed'):
            raise
    result={'key':key,'sha256':digest,'bytes':len(raw)}
    assert checked_bytes(result)==raw
    refs[name]=result
    plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(9.6,6.4),layout='constrained')
frames=(0,9,19,29,39)
for axis, field, title, ylabel in zip(axes.flat,('A_deg','B_deg','C_deg','G'),
        ('A · local to bank','B · bank to truth','C · local to truth','G · local minus bank'),
        ('SO(3) distance (°)','SO(3) distance (°)','SO(3) distance (°)','Loss difference')):
    for arm,name,color,style in (('Q','BOBYQA','#008076','-'),('T','Analytical Trust','#C26536','--')):
        values=[ii['offline']['matched'][f'{frame:02d}/1.0/{arm}'][field] for frame in frames]
        assert all(row['n']==108 for row in values)
        axis.plot(frames,[row['mean'] for row in values],style,marker='o',label=name,color=color)
    axis.set_xticks(frames)
    axis.set_title(title,loc='left')
    axis.set_ylabel(ylabel)
    axis.grid(alpha=.2)
for axis in axes[-1]:
    axis.set_xlabel('Fixed frame index')
axes[0,0].legend(frameon=False,fontsize=8)
fig.suptitle('Matched fixed-weight search · 108 trajectories at each frame',x=.015,ha='left')
chart('CURVES_A_B_C_G',fig)

fig,ax=plt.subplots(figsize=(8.5,3.7),layout='constrained')
modules=bill['storage_and_billing']['modules']
x=np.arange(3)
for i,(key,name,color) in enumerate((('science_seconds','Science','#41678B'),('restore_seconds','Input restore','#008076'))):
    offset=(i-.5)*.28
    coords=[]
    for j,module in enumerate(('I','II','III')):
        values=modules[module]['measurements'][key]
        if values is not None:
            coords.append((j+offset,values['p50'],values['p95'],values['n']))
    for j,p50,p95,n in coords:
        ax.vlines(j,max(p50,.1),p95,color=color,lw=2.5)
        ax.scatter([j],[p50],color=color,zorder=4,label=name if j==coords[0][0] else None)
        ax.text(j,p95*1.10,f'n={n}',ha='center',fontsize=8,color=color)
ax.set_xticks(x,('Module I','Module II','Module III'))
ax.set_ylabel('Seconds per trajectory · log scale')
ax.set_yscale('log')
ax.grid(axis='y',alpha=.2)
ax.legend(frameon=False,ncol=2)
ax.set_title('Observed CPU track time · point P50 and line to P95',loc='left')
chart('MEASURED_CPU_THROUGHPUT',fig)

index=save('FINAL_COVERAGE_FIGURES.json',{
    'freeze_sha256':r.freeze_hash,'figures':refs,'sources':[acceptance['statistics']['II'],acceptance['billing_and_release']]})
text=checked_bytes(acceptance['final_attribution']).decode()
text+='\n## 补充图表\n\n'
text+='\n'.join(f'- {name} `{uri(value)}`，SHA-256 `{value["sha256"]}`。' for name,value in refs.items())+'\n'
acceptance['final_attribution']=save('FINAL_CEILING_ATTRIBUTION.md',text)
acceptance['figures']['coverage_and_resource']=index
tools=ref('phase-iv-tools-v3-ref.json')
checked_bytes(tools)
acceptance['execution_tools']=tools
acceptance['completed_at']=datetime.now(timezone.utc).isoformat()
acceptance['supersedes']=old
accepted=save('FINAL_ACCEPTANCE.json',acceptance)
(work/'final-acceptance-ref.json').write_text(json.dumps(accepted)+'\n')

pointer=work/'active-handoff.json'
previous=pointer.read_bytes()
handoff=json.loads(previous)
old_digest=r.sha256(previous).hexdigest()
prefix=handoff['pretest_freeze']['key'].rsplit('/',1)[0]
assert checked_bytes({'key':prefix+'/FORMAL_CONTINUATION_'+old_digest[:12]+'.json',
                      'sha256':old_digest})==previous
handoff.update(final_acceptance=accepted,batch_tools_v3=tools,
               at_utc=datetime.now(timezone.utc).isoformat())
successor=(json.dumps(handoff,sort_keys=True,indent=2)+'\n').encode()
digest=r.sha256(successor).hexdigest()
key=prefix+'/FORMAL_CONTINUATION_'+digest[:12]+'.json'
r.client.put_object(Bucket=r.bucket,Key=key,Body=successor,IfNoneMatch='*')
successor_ref={'key':key,'sha256':digest,'bytes':len(successor)}
assert checked_bytes(successor_ref)==successor
temp=pointer.with_suffix('.pending')
temp.write_bytes(successor);temp.replace(pointer)
print(json.dumps({'acceptance':accepted,'manifest':successor_ref,'figures':index}))
