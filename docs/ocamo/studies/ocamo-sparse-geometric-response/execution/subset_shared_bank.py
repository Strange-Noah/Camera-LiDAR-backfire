"""Re-score existing physically matched banks without repeating any solver."""
import gzip
import hashlib
import io
import json
from math import ceil
import tarfile

import numpy as np

from scipy.spatial.transform import Rotation
from sgr_pilot import order


def execute(track,inputs,restore,check,scales,prior):
    radius=np.repeat(np.deg2rad([.01,.1,.5]),13)
    out=[]
    for i in (0,9,19,29,39):
        check()
        unit=inputs[i]
        metadata,path=restore(unit['meta'],unit['npz'])
        with gzip.open(metadata,'rt') as stream:
            identity=json.load(stream)
        assert (identity['scene'],identity['camera'],identity['token'])==(track['scene'],track['camera'],unit['token'])
        with np.load(path,allow_pickle=False) as source:
            assert source['conditions'].tolist()==[track['condition']]
            ids=source['feature_id']; n=len(ids)
            con=source['delta'][[1,3,5],:26].reshape(39,2,n).transpose(2,0,1).astype(np.float64)
            archived=source['weights'][6]
        with tarfile.open(prior[f'sgr-bank-{i:02}'],'r:') as bundle:
            bank=json.load(bundle.extractfile('result.json'))
            assert bank['frame']==i
            raw=bundle.extractfile('matrix.npz').read()
            assert hashlib.sha256(raw).hexdigest()==bank['bank_matrix_sha256']
        with np.load(io.BytesIO(raw),allow_pickle=False) as saved:
            np.testing.assert_array_equal(ids,saved['feature_ids'])
            rotations=saved['rotations_rad']; loss=saved['feature_losses']
        georow=prior['geometry']['records'][i]
        assert georow['sample_token']==unit['token']
        truth=Rotation.from_matrix(georow['states'][track['camera']]['injected_Q']).inv()
        errors=np.rad2deg((truth.inv()*Rotation.from_rotvec(rotations)).magnitude())
        abs_tol=scales['probe_loss_tie']['absolute']
        rel_tol=scales['probe_loss_tie']['relative']
        anchor=int(np.argmin(errors))
        odd=(con[:,:,0]-con[:,:,1])/(2*radius)
        even=con.sum(axis=2)/radius**2
        q=np.column_stack((odd/np.repeat(scales['s_a'],13),even/np.repeat(scales['s_c'],13)))
        ranking=order(ids,np.linalg.norm(q,axis=1))
        controls=[]
        for rho in (.01,.05,.10,.20,.50):
            m=ceil(n*rho)
            raw_idx=ranking[:m]
            idx=np.sort(raw_idx)
            one=np.ones(m)
            local=loss[:,idx]
            weights={'uniform_native':one,'uniform_scaled':one*n/m}
            for mode in ('native','background','lp','qp'):
                record=next(x for x in prior[mode]['frames'][i]['frontier'] if x['fraction']==rho)
                if mode in ('lp','qp'):
                    # LP/QP preserves score rank order in its published witness.
                    source_w=np.asarray(record[mode]['weight'])
                    weights[mode]=source_w[np.argsort(raw_idx)]
                elif 'weight' in record:
                    w=np.asarray(record['weight'])
                    weights[mode]=w
                    if mode=='native': weights['native_scaled']=w*n/m
            terms={k:(local@w if k!='background' else loss.sum(axis=1)-local.sum(axis=1)+local@w)
                   for k,w in weights.items()}
            terms['archive_truncated']=local@archived[idx]
            estimates={}
            for name,v in terms.items():
                k=int(np.argmin(v))
                mass=n if name in ('uniform_scaled','native_scaled','background') else m
                tolerance=abs_tol*mass+rel_tol*abs(v[anchor])
                margins={}
                for eps in (.5,1.,2.):
                    near=errors<=eps
                    if near.any() and not near.all():
                        gap=float(v[~near].min()-v[near].min())
                        margins[str(eps)]={'gap':gap,'preference':'near' if gap>tolerance else 'far' if gap < -tolerance else 'ambiguous'}
                estimates[name]={'winner':k,'winner_so3_deg':float(errors[k]),'loss':v.tolist(),
                                 'tie_worst_so3_deg':float(errors[v<=v[k]+tolerance].max()),
                                 'near_far':margins}
            controls.append({'fraction':rho,'retained':m,'candidates':len(rotations),
                             'results':estimates,'unavailable_oracle_states':sorted({'native','background'}-weights.keys())})
        out.append({'frame':i,'bank_matrix_sha256':bank['bank_matrix_sha256'],'frontier':controls,
                    'geometry_recoverable_with_frozen_reference':True})
    return out
