"""Offline panel checker. Only call on a closed set of 150 verified scenes.
No access to experimental inputs, R2, launch APIs or an inference backend.
"""
from collections import defaultdict
from layout import CAM,ARMS,task_names,sha,canonical
from design import conditions,check
from paired import compare_views
from stability import summarize
import numpy as np

def panel(rows,plan,grid,logs):
    population=check(plan,grid)
    scenes={s for s,r in plan.items() if r['cohort']=='TEST150'}
    if set(logs)!=scenes or len(set(logs.values()))!=15:raise ValueError('wrong log mapping')
    expected={}
    from layout import check_grid
    angles=check_grid(grid)
    for s in sorted(scenes):
        record=plan[s]
        for i in conditions(record['rank']):
            condition=task_names()[i]
            donor=record['donors'][i]
            for cam in CAM:
                expected[s,condition,donor,cam]=0. if i==25 else angles[condition,donor]
    values=defaultdict(dict);main=[];counts=defaultdict(int)
    for row in rows:
        key=(row['scene'],row['condition'],row['donor'],row['camera'])
        a=(row['arm'],row['crop'])
        if key not in expected or a not in ARMS or a in values[key]:raise ValueError('extra or duplicate')
        y=row['score']
        if not np.isfinite([y['e0'],y['eT'],y['dT_cm'],y['e1'],y['max_cm']]).all():raise ValueError('missing')
        if abs(y['e0']-expected[key])>1e-5:raise ValueError('incorrect injected rotation')
        values[key][a]=y
        if a==ARMS[0]:
            s,k,d,c=key
            main.append((s,logs[s],k,d,c,y['e0'],y['eT'],y['stable']))
    if set(values)!=set(expected) or any(set(g)!=set(ARMS) for g in values.values()):raise ValueError('missing pairs')
    metrics=defaultdict(list)
    for key,arms in values.items():
        s,k,d,c=key
        group='clean' if k=='clean' else ('far' if expected[key]>1. else 'near')
        counts[group]+=4
        if group=='near':continue
        for metric in (('eT','stable','dT_cm') if group=='far' else ('eT','any_damage','max_cm')):
            # A=6D current, C=3D current, B=6D initial, D=3D initial
            A,C,B,D=[float(arms[a][metric]) for a in ARMS]
            for name,x in (('6D_minus_3D',(A+B-C-D)/2),('current_minus_initial',(A+C-B-D)/2),
                       ('interaction',(A-B)-(C-D))):
                metrics[group,metric,c,name].append((s,logs[s],k,x))
    assert dict(counts)==dict(far=33600,near=2400,clean=3600)
    return dict(population=population,counts=dict(counts),views=compare_views(main,expected),
                factorial={'/'.join(key):summarize(sorted(v)) for key,v in metrics.items()})

