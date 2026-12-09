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


def evaluate(matrix, w, rank, saved, old_rows):
    rows=[]
    for old in old_rows:
        label,rho=old['selector'],old['rho']
        ix=np.sort(rank[label][:ceil(len(w)*rho)])
        digest=hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest()
        assert digest==saved[label,rho]
        previous,new=old['full_and_retained_anchor_pairs']
        pn,pf,tn,tf=(previous['near'],previous['far'],new['near'],new['far'])
        if pn==tn or pf==tf:
            continue
        old_near,old_far,new_near,new_far=matrix[np.ix_([pn,pf,tn,tf],ix)]@w[ix]
        hn=float(old_near-new_near)
        hf=float(old_far-new_far)
        residual=(hn-hf)-(new['retained_gap']-previous['retained_gap'])
        assert min(hn,hf)>=-1e-8 and abs(residual)<1e-8
        rows.append({'selector':label,'rho':rho,'h_near':hn,'h_far':hf,
                     'residual':float(residual),'retained_weight_mass':float(w[ix].sum()),
                     'full_weight_mass':float(w.sum())})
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
        old=next(x for x in prior['deletion']['frames'] if x['frame']==i)
        assert old['bank_sha256']==sha
        row={'frame':i,'bank_sha256':sha,'frontier':evaluate(matrix,w,ranked,saved,old['frontier'])}
        if f'extension-{i:02}' in prior:
            with tarfile.open(prior[f'extension-{i:02}']) as bundle:
                meta=json.load(bundle.extractfile('result.json'))
                raw=bundle.extractfile('extension.npz').read()
            assert meta['original_matrix_sha256']==sha and meta['frame']==i and meta['split']=='validation'
            with np.load(io.BytesIO(raw),allow_pickle=False) as arr:
                np.testing.assert_array_equal(ids,arr['feature_ids'])
                extended=np.vstack((matrix,arr['feature_losses']))
                row['archived_extension']=evaluate(extended,w,ranked,saved,old['archived_extension'])
        out.append(row)
    return out
