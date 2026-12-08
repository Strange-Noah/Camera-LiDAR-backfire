"""E3-T prefix aggregation on a single physical candidate grid."""
import numpy as np

PREFIXES=(1,5,10,20,40)

def prefix_views(rows,errors,prefix_preference,tolerance):
    if len(rows)!=40:
        raise ValueError('Complete 40-frame causal history required')
    full=np.stack([z['full'] for z in rows])
    raw=np.stack([z['raw'] for z in rows])
    deleted=np.stack([z['deleted'] for z in rows])
    np.testing.assert_allclose(full,raw+deleted,rtol=1e-11,atol=1e-9)
    output={}
    for mode in ('full','raw','mass_m','mass_n','projected','reoptimized'):
        usable=[k+1 for k,row in enumerate(rows) if row.get(mode) is None]
        if usable:
            # A zero-mass normalized or infeasible reoptimized row makes that
            # prefix undefined; do not substitute a resized population.
            until=min(usable)-1
        else:
            until=40
        indices=tuple(k-1 for k in PREFIXES if k<=until)
        accepted=[]
        if indices:
            series=[row[mode] for row in rows[:until]]
            accepted=prefix_preference(series,errors,thresholds=(.5,1.,2.),
                                       tolerance=lambda i,eps,kind:tolerance(i,eps,kind,mode),
                                       indices=indices)
        output[mode]={'defined_prefixes':accepted,'first_undefined_observation':min(usable,default=None)}
    full_avg=np.cumsum(full,axis=0)
    raw_avg=np.cumsum(raw,axis=0)
    deletion_avg=np.cumsum(deleted,axis=0)
    for n in PREFIXES:
        np.testing.assert_allclose(full_avg[n-1]/n,(raw_avg[n-1]+deletion_avg[n-1])/n,rtol=1e-11,atol=1e-9)
    return output
