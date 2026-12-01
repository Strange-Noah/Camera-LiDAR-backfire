"""Predeclared 50% B12 allocation, exact replay reuse, and result audit."""
from pathlib import Path
import json
from time import time
import numpy as np
from phase_ii.common import atomic_json, file_digest, population
from fair_curves import case, horizon

def read(path):
    return json.loads(path.read_bytes())

def prepare(root,previous,freeze):
    test=population('test')
    dev=population('train')+population('validation')
    winner=freeze.get('best_combination',freeze['selected'])
    local='--'.join(winner.split('--')[:2])
    bound=local+'--RegionBounded'
    # The unchanged original-style fixed control is identical to the baseline under the
    # frozen privileged objective. The independently sourced full system remains separate.
    labels={'baseline':'current--SchaulFixed','b1_only':'current--SchaulFixed@RAEE',
            'b2_only':winner,'b1_plus_b2':winner+'@RAEE',
            'bound_control':bound,'b12_integrated':bound+'@adaptive',
            'unchanged_official_style':'current--SchaulFixed',
            'budget_adaptive_original':'current--Schaul'}
    arms=list(dict.fromkeys(labels.values()))
    reuse={}
    required=set()
    manifest=read(root/'B2_PRETEST_FREEZE.json')
    assert manifest==freeze or manifest['selected']==freeze['selected']
    for i,track in enumerate([*dev,*test]):
        for arm in arms:
            id=f'{track.partition}/{i}/{arm}/alpha-0.5'
            # Same device session, exact Arm and replay implementation, same per-arm support,
            # same time slice. Evaluation context outside the timed kernel is already fixed.
            if track.partition=='test' and arm in manifest['test_methods']:
                position=i-len(dev)
                source=root/'line-b-fair'/'test'/f'{position:03}'/f'{arm}-alpha-0.5'/'checkpoint.json'
                if source.exists() and read(source)['state']['status']=='accepted':
                    reuse[id]=dict(path=str(source),sha256=file_digest(source))
                    continue
            if track.partition!='test' and manifest['alternate_hardware'] and arm in manifest['methods']:
                source=root/'line-b-fair'/track.partition/f'{i:03}'/f'{arm}-alpha-0.5'/'checkpoint.json'
                if source.exists() and read(source)['state']['status']=='accepted':
                    reuse[id]=dict(path=str(source),sha256=file_digest(source))
                    continue
            required.add(id)
    matrix=[dict(alpha=.5,arms=arms)]
    plan=dict(phase='b12',matrix=matrix,cases=sorted(required))
    p=root/'B_FINAL_PLAN_b12.json'
    if p.exists() and read(p)!=plan:
        raise ValueError('B12 immutable plan would change')
    atomic_json(p,plan)
    atomic_json(root/'B12_REUSE.json',reuse)
    atomic_json(root/'B12_SCOPE_FREEZE.json',dict(alpha=.5,population=216,labels=labels,
        reason='B1 fixed-neighbor negative timing evidence, conserve authorization for full B2 and held-out coverage',
        omitted_ratios=[.1,.25,1.],plan_sha256=file_digest(p),system_reference_sha256=freeze['original_system_reference_sha256'],
        reused_cases=len(reuse),new_cases=len(required),
        adaptive_policy='original exact fallback where no positive net speed gain was verified; region bounds still counted',
        controls='unchanged official-style update aliases the identical Oracle-loss fixed baseline; no duplicated compute; independent historical full system separate'))
    return matrix,required

def capacity(root,deadline,cases):
    plan=read(root/'B_FINAL_QUEUE_STATUS.json')
    rate=max((plan[n]['elapsed']/plan[n]['expected'] for n in ('ratios','test') if plan[n]['expected']),default=12.)
    predicted=cases*max(rate,10.)*1.1+180.
    remaining=deadline-time()
    can=remaining>=predicted and not (root/'BUDGET_STOP').exists()
    atomic_json(root/'B12_ADMISSION.json',dict(state='ADMITTED' if can else 'DEFERRED',
       cases=cases,measured_wall_seconds_per_case_with_two_workers=rate,
       required_lease_seconds=predicted,remaining_lease_seconds=remaining,
       cost_limit='same independent provider guard and cumulative authorization, no extra allocation'))
    return can

def summarize(root,freeze):
    doc=read(root/'B12_SCOPE_FREEZE.json')
    reuse=read(root/'B12_REUSE.json')
    tracks=population('train')+population('validation')+population('test')
    by={}
    for i,t in enumerate(tracks):
        for key,arm in doc['labels'].items():
            ident=f'{t.partition}/{i}/{arm}/alpha-0.5'
            if ident in reuse:
                p=Path(reuse[ident]['path'])
                if file_digest(p)!=reuse[ident]['sha256']:
                    raise ValueError('B12 reused evidence changed')
            else:
                p=root/'line-b-b12'/t.partition/f'{i:03}'/f'{arm}-alpha-0.5'/'checkpoint.json'
            rows=by.setdefault((t.partition,key),[])
            if p.exists():
                raw=read(p)['state']
                if raw['status']=='accepted':rows.append((t.scene,raw['output']))
    groups=[]
    for (split,method),rows in sorted(by.items()):
        expected=sum(t.partition==split for t in tracks)
        if not rows:
            groups.append(dict(split=split,method=method,accepted=0,expected=expected))
            continue
        stable=[r['stable_calibration']['0.5'] for s,r in rows]
        final=[r['final_so3_error'] for s,r in rows if r['final_so3_error'] is not None]
        cpu=[sum(t['worker_cpu_seconds'] for t in r['trace']) for _,r in rows]
        groups.append(dict(split=split,method=method,accepted=len(rows),expected=expected,
            scenes=len(set(s for s,_ in rows)),stable=sum(x is not None for x in stable),
            final_error_median=float(np.median(final)) if final else None,
            restricted_time_s=float(np.mean([min(horizon(r),e['output_time']) if e else horizon(r)
                                  for (_,r),e in zip(rows,stable,strict=True)])),
            worker_cpu_s_median=float(np.median(cpu)),
            raee_preparations=sum(t.get('raee_preparations',0) for _,r in rows for t in r['trace']),
            raee_fallbacks=sum(t.get('raee_fallbacks',0) for _,r in rows for t in r['trace'])))
    atomic_json(root/'B12_50_PERCENT_RESULTS.json',dict(scope=doc,groups=groups,
         complete=all(g['accepted']==g['expected'] for g in groups)))
