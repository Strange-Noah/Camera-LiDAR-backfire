"""Solve the unchanged native two-stage F4 problem on exact T2 subsets."""
import gzip
import hashlib
import io
import json
from math import ceil
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation

from f4_candidate import solve
from truncation import bank_scores, ranked_conditions, signed_metrics, weight_domain

RATIOS=(.01,.05,.10,.20,.50)
BANK_FRAMES=(0,9,19,29,39)


def id_hash(ids,sub):
    return hashlib.sha256(json.dumps(list(map(str,ids[sub]))).encode()).hexdigest()


def execute(track,inputs,restore,check,scales,prior):
    construction_radii=np.repeat(np.deg2rad([.01,.1,.5]),13)
    held_radii=np.repeat(np.deg2rad([.005,.05,.25,1.]),16)
    ties=scales['probe_loss_tie']
    result=[]
    for i,unit in enumerate(inputs):
        check()
        meta,file=restore(unit['meta'],unit['npz'])
        with gzip.open(meta,'rt') as stream:
            row=json.load(stream)
        assert (row['scene'],row['camera'],row['token'])==(track['scene'],track['camera'],unit['token'])
        with np.load(file,allow_pickle=False) as z:
            assert z['conditions'].tolist()==[track['condition']]
            ids=z['feature_id']; n=len(ids)
            assert row['features']==n and len(set(ids))==n
            oracle=z['weights'][6].astype(float)
            gt_loss=z['gt_loss'].reshape(-1).astype(float)
            con=z['delta'][[1,3,5],:26].reshape(39,2,n).transpose(2,0,1).astype(float)
            hold=z['delta'][[0,2,4,6],26:].reshape(64,2,n).transpose(2,0,1).astype(float)
        odd=(con[:,:,0]-con[:,:,1])/(2*construction_radii)
        even=con.sum(axis=2)/construction_radii**2
        q=np.column_stack((odd/np.repeat(scales['s_a'],13),even/np.repeat(scales['s_c'],13)))
        order=ranked_conditions(ids,q,oracle,gt_loss)
        frame=prior['truncated']['frames'][i]
        assert frame['frame']==i and frame['features']==n
        cells={(c['selector'],c['retention']):c['subset_sha256'] for c in frame['conditions']}
        absolute=ties['absolute']+ties['relative']*abs(float(oracle@gt_loss))/n
        bank=None
        if i in BANK_FRAMES:
            with tarfile.open(prior[f'sgr-bank-{i:02}']) as tar:
                bank_record=json.load(tar.extractfile('result.json'))
                raw=tar.extractfile('matrix.npz').read()
            sha=hashlib.sha256(raw).hexdigest()
            identity=bank_record.get('bank_matrix_sha256') or bank_record['bank']['matrix']['sha256']
            assert sha==identity
            with np.load(io.BytesIO(raw),allow_pickle=False) as arr:
                np.testing.assert_array_equal(ids,arr['feature_ids'])
                rot,loss=arr['rotations_rad'],arr['feature_losses']
            geo=prior['geometry']['records'][i]
            assert geo['sample_token']==unit['token']
            truth=Rotation.from_matrix(geo['states'][track['camera']]['injected_Q']).inv()
            errors=np.rad2deg((truth.inv()*Rotation.from_rotvec(rot)).magnitude())
            bank=(sha,loss,errors,loss@oracle)
        frontier=[]
        for rho in RATIOS:
            check()
            sub=np.sort(order['T2'][:ceil(n*rho)])
            sha=hashlib.sha256(sub.astype('<i8').tobytes()).hexdigest()
            assert sha==cells['T2',rho]
            accepted=frame['unique_subsets'][sha]['variants']['raw']
            stable=id_hash(ids,sub)
            same_t1=sha==cells['T1',rho] and 'native' in prior
            if same_t1:
                old=next(c for c in prior['native']['frames'][i]['frontier'] if c['fraction']==rho)
                assert old['subset_id_sha256']==stable
                certificate,weight=old['certificate'],old.get('weight')
            else:
                certificate,weight=solve(odd[sub],even[sub],.01,None)
            cell={'fraction':rho,'retained':len(sub),'t2_subset_sha256':sha,'subset_id_sha256':stable,
                  'certificate':certificate,'source':'exact_t1_readback' if same_t1 else 'native_f4_solve',
                  'direct_truncation_held_out':accepted['held_out'],'direct_truncation_min_margin':accepted['min_margin']}
            if bank is not None:
                sha,loss,errors,full=bank
                cell['bank_sha256']=sha
                direct=loss[:,sub]@oracle[sub]
                k=int(np.argmin(direct))
                assert abs(errors[k]-accepted['bank']['error_deg'])<1e-10
                cell['direct_truncation_bank']=accepted['bank']
            if weight is not None:
                weight=np.asarray(weight,dtype=float)
                assert len(weight)==len(sub)
                a=odd[sub].T@weight/n
                m=even[sub].T@weight/n-2*abs(a)/construction_radii
                held=np.tensordot(weight,hold[sub],axes=1).ravel()
                cell.update({'weight':weight.tolist(),'native_weight_domain':weight_domain(weight,len(sub)),
                             'native_min_margin_common_denominator':float(m.min()),
                             'native_held_out':signed_metrics(held,n,absolute),
                             'native_held_margin_common_denominator':float(np.min(
                                 held.reshape(64,2)*2/held_radii[:,None]**2)/n)})
                if bank is not None:
                    scores=loss[:,sub]@weight
                    cell['native_bank']=bank_scores(loss[:,sub],errors,full,scores,absolute*n,raw=False)
            frontier.append(cell)
        result.append({'frame':i,'features':n,'frontier':frontier})
    return result
