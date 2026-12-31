"""Explicit serial time and Pod cost scenarios. No account access or job submission."""
from pathlib import Path
import json,math

here=Path(__file__).resolve().parent
data=json.loads((here/'timing.json').read_bytes())
matrix=json.loads((here/'scale.json').read_bytes())
diag=data['diagnostic']
inc=data['inclusive_s']
price=data['compute_usd_h']+data['disk_gb']*.10/730
cold=data['worker_start_s']+sum(v['wall_s'] for k,v in data['steps'].items() if k in ('venv','pip','pip_check','freeze','compile'))
bank=data['main_bank']['mean']
lp=diag['lp']['mean']
strict=diag['strict']['mean']
relax=diag['relaxed']['mean']
center_other=(inc['diagnostic.py.audit']['total']-diag['lp']['total']-diag['qp']['total'])/diag['lp']['n']
prep=inc['inputs.py.restore']['total']/6+inc['run.py.__init__']['mean']
transfer=(inc['inputs.py.download']['total']-inc['inputs.py.restore']['total'])/6
all_cost=data['all_kernel']['mean']
sd=data['sd_kernel']['mean']
assert matrix['lp_total']==sum(matrix['lp_terms'].values())==159084
assert matrix['static_states']==20160 and matrix['timed_frames']==1098240
# Assumptions, not confidence intervals. Group ratio applies only to LP and strict QP.
scenarios={
 'lighter':dict(group_ratio=.25,feasible=.5,clock_s=prep+sd,other_factor=1.,fixed_factor=.75,extra=0.),
 'planning':dict(group_ratio=.5,feasible=1.,clock_s=matrix['seconds_per_frame_reference'],other_factor=1.,fixed_factor=1.,extra=.15),
 'heavier':dict(group_ratio=1.,feasible=1.,clock_s=.250,other_factor=207/79,fixed_factor=1.5,extra=.30)}
def shape(key):
    if key=='full':
        q=matrix['lp_terms']
        return dict(unique_frames=1440,states=matrix['static_states'],centers=q['centers'],extra=matrix['extra_qp_relax'],
             groups=q['group_GT']+q['group_cross_self'],other=q['history_and_current']+q['full_GT'],
             arms=matrix['timed_instances'],timed=matrix['timed_frames'],splits=8)
    # One original per track plus one 0.5 and one 5 degree paired start when event count is 3.
    # Center diagnostics once at frame 20 of each original. Current, past and group GT included.
    events=12*(3 if key=='screen' else 1)
    return dict(unique_frames=480,states=40*events,centers=12*(26+4),extra=12*(7+4),
        groups=events*6,other=events*3,arms=16,timed=0,splits=1)
def compute(key,s):
    n=shape(key);f=s['feasible']
    group=n['groups'];other=n['other'];centers=n['centers']
    requests=centers+group+other
    assert key!='full' or requests==matrix['lp_total']
    # 1B measures one center and 2*(39+64) probes. Other LP requests use a center and 2*39 probes.
    # Unlike half-group solves, projection is conservatively charged on the full cloud.
    proxy_other=center_other*79/207*s['other_factor']
    full_unit=lp+f*strict
    arm_frames=n['states']*n['arms']
    # Use measured compact timing for unobserved arms. Four temporal variants each revisit
    # up to 12 proposals over mean 3.75 past frames for a 40-frame stream with W=5.
    history=4*12*(0+1+2+3+36*4)/40*bank/1450
    fixed_per_state=n['arms']*prep+all_cost+(n['arms']-1)*sd+history
    parts=dict(deploy_once=cold,input_once=n['unique_frames']*transfer,
        static=n['states']*data['static']['mean'],
        centers_1B=centers*(full_unit+center_other)+n['extra']*f*relax,
        center_local_search=centers*2*all_cost,
        groups_2A=group*(s['group_ratio']*full_unit+proxy_other),
        other_F4=other*(full_unit+proxy_other),
        fixed=n['states']*fixed_per_state*s['fixed_factor'],timed=n['timed']*s['clock_s'])
    subtotal=sum(parts.values())
    parts['unmeasured_allowance']=subtotal*s['extra']
    hours=sum(parts.values())/3600
    return dict(**n,lp=requests,arm_frames=arm_frames,breakdown_hours={k:v/3600 for k,v in parts.items()},
                hours=hours,days=hours/24,usd=hours*price,subtotal_hours=subtotal/3600)
def main():
    rows={k:{label:compute(k,v)for label,v in scenarios.items()} for k in ('originals_only','screen','full')}
    d=dict(rate_usd_per_h=price,seconds=dict(deploy=cold,lp=lp,strict_qp=strict,relaxed_qp=relax,
           other_per_center=center_other,frame_setup_proxy=prep,transfer_per_frame=transfer,
           all_kernel=all_cost,compact_kernel=sd),assumptions=scenarios,estimates=rows,
           actual_run_interval_estimate_usd=(data['absent_s']-data['created_s'])*price/3600,
           t0_through_release_estimate_usd=data['closure_s']*price/3600)
    for k,v in rows.items():
        for name,r in v.items():print(k,name,r['lp'],round(r['hours'],4),round(r['usd'],4))
    (here/'estimate.json').write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
