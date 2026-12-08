"""Archive-backed E1 numerical response branch. No legal-pose or online claims."""
import gzip
import json
from math import ceil

import numpy as np
from sgr_pilot import RATIOS, concentration, order


def execute(track, inputs, restore, check, scales):
    degree = np.asarray([.01,.1,.5])
    assert np.array_equal(scales['construction_deg'], degree)
    radii = np.repeat(np.deg2rad(degree), 13)
    scale_a,scale_c=(np.repeat(scales[key],13) for key in ('s_a','s_c'))
    rows=[]
    for i,ref in enumerate(inputs):
        check()
        meta,path=restore(ref['meta'],ref['npz'])
        with gzip.open(meta,'rt') as stream:
            identity=json.load(stream)
        assert (identity['token'],identity['camera'],identity['scene'])==(ref['token'],track['camera'],track['scene'])
        with np.load(path,allow_pickle=False) as packet:
            assert packet['conditions'].tolist()==[track['condition']]
            ids=packet['feature_id']
            n=len(ids)
            assert n==identity['features'] and len(set(ids))==n
            signed=packet['delta'][[1,3,5],:26].reshape(39,2,n).transpose(2,0,1).astype(np.float64)
            raw_weight=packet['weights'][6].astype(np.float64)
        assert len(raw_weight)==n and np.isfinite(raw_weight).all() and raw_weight.min()>=-2e-7
        w=np.maximum(raw_weight,0)
        odd=(signed[:,:,0]-signed[:,:,1])/(2*radii)
        even=signed.sum(axis=2)/radii**2
        q=np.column_stack((odd/scale_a,even/scale_c))
        strength=np.linalg.norm(q,axis=1)
        local=(even-2*np.abs(odd)/radii)/scale_c
        scores={'response_norm':strength,'response_energy':strength**2,
                'restoring':np.maximum(local,0).sum(axis=1),'adverse':np.maximum(-local,0).sum(axis=1),
                'oracle_intervention':np.abs(raw_weight-1)*strength,'oracle_weighted':w*strength}
        score_tables={name:concentration(ids,values) for name,values in scores.items()}
        rank=order(ids,strength)
        net=q.sum(axis=0)
        strength_sum=strength.sum()
        diagnostics={}
        for ratio in RATIOS:
            m=ceil(ratio*n)
            omitted=rank[m:]
            e=np.linalg.norm(q[omitted].sum(axis=0))
            bound=strength[omitted].sum()
            assert e<=bound+1e-9*max(1.,bound)
            diagnostics[str(ratio)]={'retained':m,'net_error_absolute':float(e),'omitted_mass_bound':float(bound)}
        rows.append({'frame':i,'features':n,'structural_zero_count':int(np.sum(strength==0)),
                     'zero_response_semantics':'GT_CONSTRUCTION_NUMERICAL_ZERO_ONLY',
                     'source_hashes':[ref['meta']['sha256'],ref['npz']['sha256']],
                     'gt_centered_numerical_concentration':score_tables,
                     'cancellation_ratio':float(np.linalg.norm(net)/strength_sum) if strength_sum else None,
                     'net_response_fidelity':diagnostics})
    return rows
