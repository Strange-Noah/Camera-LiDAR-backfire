"""Matched near/far contrast of archived weights; no new physical Loss evaluation."""
import gzip
import hashlib
import io
import json
from math import ceil
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation

from truncation import ranked_conditions

CONDITIONS=(('T4',.01),('T5',.01),*(('T2',f) for f in (.05,.1,.2,.5,1.)))
FRAMES=(0,9,19,29,39)


def evaluate(matrix,errors,w,rank,local_zero,condition,n,tolerance,saved):
    full=matrix@w
    near=errors<=.5
    assert near.any() and not near.all()
    ni,fi=np.flatnonzero(near),np.flatnonzero(~near)
    def anchors(value):
        return int(ni[np.argmin(value[ni])]),int(fi[np.argmin(value[fi])])
    full_near,full_far=anchors(full)
    rows=[]
    for label,rho in condition:
        keep=np.zeros(n,dtype=bool)
        keep[rank[label][:ceil(n*rho)]]=True
        digest=hashlib.sha256(np.flatnonzero(keep).astype('<i8').tobytes()).hexdigest()
        assert digest==saved[label,rho]
        raw=matrix[:,keep]@w[keep]
        near_id,far_id=anchors(raw)
        opposition=raw[far_id]-raw[near_id]
        local_rows=[]
        for anchor,challenger in [(full_near,full_far),(near_id,far_id)]:
            delta=matrix[challenger]-matrix[anchor]
            zero=(~keep)&local_zero
            nonzero=(~keep)&~local_zero
            lost_zero=float(delta[zero]@w[zero])
            lost_nonzero=float(delta[nonzero]@w[nonzero])
            full_pair=float(full[challenger]-full[anchor])
            raw_pair=float(raw[challenger]-raw[anchor])
            np.testing.assert_allclose(full_pair,raw_pair+lost_zero+lost_nonzero,atol=1e-8,rtol=1e-10)
            local_rows.append({'near':anchor,'far':challenger,'full_gap':full_pair,'retained_gap':raw_pair,
                'deleted_zero_response_gap':lost_zero,'deleted_nonzero_response_gap':lost_nonzero})
        rows.append({'selector':label,'rho':rho,'tolerance':tolerance,'picked':int(np.argmin(raw)),
            'full_picked':int(np.argmin(full)),'winner_so3_deg':float(errors[np.argmin(raw)]),
            'retained_near_far_gap':float(opposition),'full_near_far_gap':float(full[full_far]-full[full_near]),
            'nonzero_oracle_weight_on_deleted_zero_response':int(np.count_nonzero(w[(~keep)&local_zero])),
            'oracle_mass_on_deleted_zero_response':float(w[(~keep)&local_zero].sum()),
            'full_and_retained_anchor_pairs':local_rows})
    return rows


def execute(track,inputs,restore,check,scales,prior):
    ties=scales['probe_loss_tie']; out=[]
    radius=np.repeat(np.deg2rad([.01,.1,.5]),13)
    for i in FRAMES:
        check()
        unit=inputs[i]
        meta,path=restore(unit['meta'],unit['npz'])
        with gzip.open(meta,'rt') as stream: identity=json.load(stream)
        assert (identity['scene'],identity['camera'],identity['token'])==(track['scene'],track['camera'],unit['token'])
        with np.load(path,allow_pickle=False) as z:
            ids=z['feature_id']; n=len(ids); w=z['weights'][6].astype(float); gt_loss=z['gt_loss'].reshape(-1).astype(float)
            con=z['delta'][[1,3,5],:26].reshape(39,2,n).transpose(2,0,1).astype(float)
        odd=(con[:,:,0]-con[:,:,1])/(2*radius)
        even=con.sum(axis=2)/radius**2
        q=np.column_stack((odd/np.repeat(scales['s_a'],13),even/np.repeat(scales['s_c'],13)))
        ranked=ranked_conditions(ids,q,w,gt_loss)
        saved={(x['selector'],x['retention']):x['subset_sha256'] for x in prior['truncated']['frames'][i]['conditions']}
        with tarfile.open(prior[f'sgr-bank-{i:02}']) as bundle:
            bank=json.load(bundle.extractfile('result.json')); raw=bundle.extractfile('matrix.npz').read()
        sha=hashlib.sha256(raw).hexdigest()
        assert sha==(bank.get('bank_matrix_sha256') or bank['bank']['matrix']['sha256'])
        with np.load(io.BytesIO(raw),allow_pickle=False) as arr:
            np.testing.assert_array_equal(ids,arr['feature_ids'])
            matrix=arr['feature_losses']; rot=arr['rotations_rad']
        geo=prior['geometry']['records'][i]; assert geo['sample_token']==unit['token']
        gt=Rotation.from_matrix(geo['states'][track['camera']]['injected_Q']).inv()
        tolerance=n*ties['absolute']+ties['relative']*abs(float(w@gt_loss))
        def scores(matrix,rot):
            err=np.rad2deg((gt.inv()*Rotation.from_rotvec(rot)).magnitude())
            return evaluate(matrix,err,w,ranked,np.all(con==0,axis=(1,2)),CONDITIONS,n,tolerance,saved)
        row={'frame':i,'bank_sha256':sha,'frontier':scores(matrix,rot)}
        if f'extension-{i:02}' in prior:
            with tarfile.open(prior[f'extension-{i:02}']) as bundle:
                meta=json.load(bundle.extractfile('result.json'))
                raw=bundle.extractfile('extension.npz').read()
            assert meta['original_matrix_sha256']==sha and meta['frame']==i and meta['split']=='validation'
            with np.load(io.BytesIO(raw),allow_pickle=False) as arr:
                np.testing.assert_array_equal(ids,arr['feature_ids'])
                row['archived_extension']=scores(np.vstack((matrix,arr['feature_losses'])),
                                                 np.vstack((rot,arr['candidates_rad'])))
        out.append(row)
    return out
