"""Paired stability checks. Input is the difference on one matched track pair.
Use one row per (scene, camera, condition) after eligibility and pairing.
For M135 subtract the paired front value before grouping by the non-front camera.
"""
from collections import defaultdict
import numpy as np

def summarize(rows, repetitions=10000):
    rows=list(rows)
    if not rows:raise ValueError('no pairs')
    grid=defaultdict(dict)
    logs={}
    for scene,log,condition,value in rows:
        if condition in grid[scene] or not np.isfinite(value):raise ValueError('duplicate or nonfinite')
        grid[scene][condition]=float(value)
        if log!=logs.setdefault(scene,log) or not log:raise ValueError('missing or inconsistent log')
    scenes=sorted(grid)
    def average(skip=None):
        means=[]
        for s in scenes:
            v=[x for k,x in grid[s].items() if skip is None or not k.endswith('_seed'+str(skip))]
            if not v:return None
            means.append(np.mean(v))
        return np.array(means)
    a=average()
    m=float(a.mean())
    def clusters(units):
        unique=sorted(set(units))
        if len(unique)<2:return None
        ids=np.array([unique.index(u) for u in units])
        num=np.bincount(ids,weights=a)
        denom=np.bincount(ids)
        gen=np.random.Generator(np.random.PCG64(20261227))
        means=[]
        for start in range(0,repetitions,250):
            k=gen.integers(len(unique),size=(min(250,repetitions-start),len(unique)))
            means.extend(num[k].sum(axis=1)/denom[k].sum(axis=1))
        leave=(num.sum()-num)/(denom.sum()-denom)
        return dict(bootstrap95=np.quantile(means,[.025,.975]).tolist(),
                    leave_one=[float(leave.min()),float(leave.max())],
                    largest_shift=float(np.max(np.abs(leave-m))))
    sc=clusters(scenes)
    lg=clusters([logs[s] for s in scenes])
    clean=all(set(v)=={'clean'} for v in grid.values())
    seeds=[] if clean else [average(i) for i in range(5)]
    seed_effects=[float(b.mean()) if b is not None else None for b in seeds]
    seed_complete=clean or all(any(k.endswith('_seed'+str(i)) for v in grid.values() for k in v)
                               for i in range(5))
    status='direction_consistent'
    if not sc or not lg or not seed_complete or None in seed_effects:
        status='insufficient'
    elif any(m*z<=0 for z in sc['leave_one']+lg['leave_one']+seed_effects):
        status='direction_sensitive'
    elif any(m*z<=0 for z in sc['bootstrap95']+lg['bootstrap95']):
        status='direction_uncertain'
    return dict(n=len(a),logs=len(set(logs.values())),mean=m,scene=sc,log=lg,
                seed_leave_one=seed_effects,classification=status)
