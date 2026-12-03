"""Aggregate causal held-out evidence with paired, scene-cluster bootstrap."""
from collections import defaultdict,Counter
from pathlib import Path
from statistics import mean,median
import gzip,json,sys
import numpy as np
root=Path(sys.argv[1])
datasets={'validation':('validation-supplement.jsonl.gz',24),
          'test':('historical-test-supplement.jsonl.gz',108)}
group=defaultdict(dict)
def quantile(x):
    x=list(x)
    return np.quantile(x,[.5,.95,.99]).tolist() if x else None
def horizon(r):
    f=r['trace'][-1];return f['available_time']+f['slot_allowance']
for split,(name,n) in datasets.items():
    path=root/name
    if not path.is_file():continue
    with gzip.open(path,'rt') as f:
        next(f)
        for line in f:
            r=json.loads(line);k=(split,r['slot'],r['arm'])
            assert len(r['trace'])==40 and r['ordinal'] not in group[k]
            group[k][r['ordinal']]=r
    assert sum(len(v) for k,v in group.items() if k[0]==split)==n*20
# Attach only existing (same CPU3M, same physical cap) high-share evidence.
# Historical population indices are local to Test; Validation follows 84 Train tracks.
import hashlib
original=Path(sys.argv[2])
old_arms={'current--SchaulFixed','current--Schaul','current--BOBYQA'}
reused=[]; missing=[]
for split, filename in (('validation','ratios-cpu3m-replays.jsonl.gz'),('test','test-cpu3m-replays.jsonl.gz')):
    ref={i:r['scene'] for i,r in group[split,'original-matched','current--SchaulFixed'].items()}
    n=datasets[split][1]
    values=defaultdict(dict)
    with gzip.open(original/filename,'rt') as source:
        header=json.loads(next(source)); assert 'CPU3M' in header['hardware']
        for line in source:
            r=json.loads(line)
            if r['partition']!=split or r['method'] not in old_arms or r['slot'] not in {'alpha-0.1','alpha-0.25','alpha-0.5','alpha-1'}:continue
            j=r['track_ordinal']-(84 if split=='validation' else 0)
            assert j in ref and len(r['trace'])==40
            key=(r['slot'],r['method'])
            assert j not in values[key]
            m=r['metrics']
            values[key][j]=dict(ordinal=j,scene=ref[j],trace=r['trace'],
                stable={k:(z['output_time'] if z else None) for k,z in m['stable_calibration'].items()},
                final_so3_deg=m['final_so3_error'],prep_seconds=m['prep_seconds_outside_kernel'],
                replay_seconds=r['trace'][-1]['finish_time'],source='accepted original CPU3M',
                sha256=r['checkpoint_sha256'])
    for slot in ('alpha-0.1','alpha-0.25','alpha-0.5','alpha-1'):
        for arm in sorted(old_arms):
            rows=values[slot,arm]
            if set(rows)!=set(range(n)):
                missing.append(dict(split=split,slot=slot,arm=arm,available=len(rows),expected=n))
                continue
            group[split,slot,arm]=rows
            reused.append(dict(split=split,slot=slot,arm=arm,source=filename,receipts=[rows[i]['sha256'] for i in range(n)]))
rows=[]
for (split,slot,arm),d in sorted(group.items()):
    assert len(d)==datasets[split][1]
    tracks=list(d.values())
    frames=[x for r in tracks for x in r['trace']]
    fresh=[x for x in frames if x['fresh_output']]
    changes=[x for x in fresh if x.get('candidate_changed')]
    first=[x for x in frames if x.get('first_candidate_wall_s') is not None]
    first_change=[x for x in frames if x.get('first_changed_candidate_wall_s') is not None]
    offered=sum(x.get('candidate_attempts',0) for x in frames)
    accepted=sum(x.get('published_candidates',0) for x in frames)
    trust_decisions=Counter(x['status'] for f in frames for x in f.get('trust_decisions',[]))
    recovery={k:dict(count=sum(r['stable'][k] is not None for r in tracks),
                     restricted_mean_s=mean(min(r['stable'][k],horizon(r)) if r['stable'][k] is not None else horizon(r) for r in tracks))
              for k in ('0.5','1.0','2.0')}
    rows.append(dict(split=split,slot=slot,arm=arm,source=tracks[0].get('source','supplement'),tracks=len(tracks),frames=len(frames),fresh=len(fresh),
      changed=len(changes) if tracks[0].get('source') is None else None,
      real_geometric_improvements=(sum(x['geometric_improvement_deg']>0 for x in changes) if tracks[0].get('source') is None else None),
      candidate_attempts=offered if offered else None, published_candidates=accepted if offered else None,
      candidate_publication_fraction=accepted/offered if offered else None,
      first_changed_candidate_wall_s=quantile(x['first_changed_candidate_wall_s'] for x in first_change),
      first_changed_candidate_cpu_s=quantile(x['first_changed_candidate_cpu_s'] for x in first_change),
      prep_seconds=quantile(r['prep_seconds'] for r in tracks),
      replay_wall_seconds=quantile(r['replay_seconds'] for r in tracks),
      first_candidate_wall_s=quantile(x['first_candidate_wall_s'] for x in first),
      first_candidate_cpu_s=quantile(x['first_candidate_cpu_s'] for x in first),
      first_candidate_loss_calls=quantile(x['objectives_before_first'] for x in first),
      first_candidate_derivatives=quantile(x['derivatives_before_first'] for x in first),
      output_latency_s=quantile(x['output_latency'] for x in fresh),
      slot_overrun=sum(x['slot_overrun'] for x in frames), quota_boundaries=sum(x.get('quota_boundary',False) for x in frames),
      physical_arrival_misses=sum(x['deadline_miss'] for x in frames),
      worker_cpu_seconds=sum(x['worker_cpu_seconds'] for x in frames),
      full_optimizer_cpu_seconds=(sum(x.get('total_optimizer_cpu_s',0) for x in frames) if tracks[0].get('source') is None else None),
      full_optimizer_wall_seconds=sum(x.get('total_optimizer_wall_s',0) for x in frames),
      objective_cpu_seconds=sum(x.get('objective_cpu_s',0) for x in frames),
      derivative_cpu_seconds=sum(x.get('derivative_cpu_s',0) for x in frames),
      trust_model_solve_cpu_s=sum(x.get('trust_model_solve_cpu_s',0) for x in frames),
      loss_calls=sum(x.get('frame_evaluations',0) for x in frames), derivative_calls=sum(x.get('derivative_frames',0) for x in frames),
      trust_decisions=trust_decisions,recovery=recovery,
      final_so3_deg=quantile(r['final_so3_deg'] for r in tracks if r['final_so3_deg'] is not None),
      tracks_without_output=sum(r['final_so3_deg'] is None for r in tracks)))
rng=np.random.default_rng(20261202)
pairs=[]
for key,arm_rows in sorted(group.items()):
    split,slot,arm=key; anchor='current--SchaulFixed'
    reference=group.get((split,slot,anchor))
    if not reference or arm==anchor:continue
    matched_batch=arm_rows[0].get('source')==reference[0].get('source')
    by=defaultdict(list)
    assert arm_rows.keys()==reference.keys()
    for i,r in arm_rows.items():
        a=reference[i];assert a['scene']==r['scene']
        cr=lambda x:float(x['stable']['0.5'] is not None)
        t=lambda x:min(horizon(x),x['stable']['0.5']) if cr(x) else horizon(x)
        by[r['scene']].append([cr(r)-cr(a),t(r)-t(a),
             (r['final_so3_deg']-a['final_so3_deg']) if None not in (r['final_so3_deg'],a['final_so3_deg']) else np.nan])
    z=np.asarray([np.nanmean(q,axis=0) for q in by.values()])
    ix=rng.integers(0,len(z),size=(2000,len(z)))
    with np.errstate(invalid='ignore'):
        bs=np.nanmean(z[ix],axis=1)
    def stat(i):
        v=bs[:,i];v=v[np.isfinite(v)]
        return dict(mean=float(np.nanmean(z[:,i])),ci95=np.quantile(v,[.025,.975]).tolist()) if len(v) else None
    pairs.append(dict(split=split,slot=slot,arm=arm,reference=anchor,scenes=len(z),matched_acquisition_batch=matched_batch,
        recovery_fraction=stat(0),restricted_time_s=stat(1),final_so3_deg=stat(2)))
original_slot={r['arm']:r for r in rows if r['split']=='test' and r['slot']=='original-matched'}
deployment={}
if original_slot:
    fixed=original_slot['current--SchaulFixed']
    order=lambda r:(-r['recovery']['0.5']['count'],r['recovery']['0.5']['restricted_mean_s'])
    alternatives=[]
    for arm,r in original_slot.items():
        if arm=='current--SchaulFixed':continue
        effects=next(p for p in pairs if p['split']=='test' and p['slot']=='original-matched' and p['arm']==arm)
        alternatives.append(dict(arm=arm,stable=r['recovery']['0.5']['count'],
          restricted_mean_s=r['recovery']['0.5']['restricted_mean_s'],
          cpu_ratio_to_matched_fixed=r['full_optimizer_cpu_seconds']/fixed['full_optimizer_cpu_seconds'],
          arrival_miss_delta=r['physical_arrival_misses']-fixed['physical_arrival_misses'],
          fresh_delta=r['fresh']-fixed['fresh'],paired=effects))
    within=[r for r in original_slot.values() if r['full_optimizer_cpu_seconds']<=fixed['full_optimizer_cpu_seconds']
            and r['physical_arrival_misses']<=fixed['physical_arrival_misses']]
    deployment=dict(same_fixed_slot_highest_recovery=min(original_slot.values(),key=order)['arm'],
        no_extra_cpu_or_arrival_misses_highest_recovery=min(within,key=order)['arm'],
        alternatives=alternatives)
print(json.dumps(dict(groups=rows,paired=pairs,reused=reused,unavailable_original_groups=missing,
      deployment_tradeoffs=deployment),indent=2,allow_nan=False))
