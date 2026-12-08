"""Evaluate T1/T2 prefix geometry on one physical candidate grid."""
import gzip
import hashlib
import io
import json
from math import ceil
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation

from exact import RAEE
from phase_iv_prefix import prefix_preference
from truncation import ranked_conditions, signed_metrics, variants

PREFIX=(0,4,9,19,39)
RATIOS=(.01,.05,.10,.20,.50)
THRESHOLDS=(.5,1.,2.)


def archive_bank(prior):
    with tarfile.open(prior['sgr-bank-00']) as source:
        rec=json.load(source.extractfile('result.json'))
        raw=source.extractfile('matrix.npz').read()
    expected=rec.get('bank_matrix_sha256') or rec['bank']['matrix']['sha256']
    assert hashlib.sha256(raw).hexdigest()==expected
    with np.load(io.BytesIO(raw),allow_pickle=False) as bank:
        return expected,bank['rotations_rad'],bank['feature_losses'],bank['feature_ids']


def selected_weights(frame, ids, ranking, archived, prior, i):
    n=len(ids)
    table={('full',1.,'full'):archived}
    keyed={(x['selector'],x['retention']):x['subset_sha256'] for x in frame['conditions']}
    for key,rho in keyed:
        if key not in ('T1','T2') or rho not in RATIOS: continue
        sub=np.sort(ranking[key][:ceil(n*rho)])
        digest=hashlib.sha256(sub.astype('<i8').tobytes()).hexdigest()
        assert digest==keyed[key,rho]
        for mode,w in variants(archived[sub],n):
            table[key,rho,mode]=(sub,w)
        name='t2native' if key=='T2' else 'native'
        if name in prior:
            row=next(x for x in prior[name]['frames'][i]['frontier'] if x['fraction']==rho)
            identity=hashlib.sha256(json.dumps(list(map(str,ids[sub]))).encode()).hexdigest()
            assert identity==row['subset_id_sha256']
            if 'weight' in row:
                table[key,rho,'reoptimized']=(sub,np.asarray(row['weight'],dtype=float))
    return table


def execute(track,inputs,restore,check,scales,prior,camera):
    assert len(inputs)==40
    bank_hash,rotations,accepted_frame_zero,id0=archive_bank(prior)
    camera={row['token']:row for row in camera}
    construction_rad=np.repeat(np.deg2rad([.01,.1,.5]),13)
    held_rad=np.repeat(np.deg2rad([.005,.05,.25,1.]),16)
    tol=scales['probe_loss_tie']
    targets=[('full',1.,'full'),*((s,r,m) for s in ('T1','T2') for r in RATIOS
                for m in ('raw','mass_m','mass_n','projected','reoptimized'))]
    accum={k:{'loss':[],'construction':[],'held':[]} for k in targets}
    tolerances=[]
    truth=None
    work=0
    decomposition_error=0.
    for i,unit in enumerate(inputs):
        check()
        meta,path=restore(unit['meta'],unit['npz'])
        with gzip.open(meta,'rt') as stream: identity=json.load(stream)
        assert (identity['scene'],identity['camera'],identity['token'])==(track['scene'],track['camera'],unit['token'])
        with np.load(path,allow_pickle=False) as z:
            ids=z['feature_id']; n=len(ids)
            assert identity['features']==n and z['conditions'].tolist()==[track['condition']]
            oracle=z['weights'][6].astype(float)
            gt_loss=z['gt_loss'].reshape(-1).astype(float)
            con=z['delta'][[1,3,5],:26].reshape(39,2,n).transpose(2,0,1).astype(float)
            held=z['delta'][[0,2,4,6],26:].reshape(64,2,n).transpose(2,0,1).astype(float)
            points=z['xyz']; edges=z['image_edge_xy']
        group=prior['geometry']['records'][i]
        assert group['sample_token']==unit['token']
        state=group['states'][track['camera']]
        now=Rotation.from_matrix(state['injected_Q']).inv()
        truth=now if truth is None else truth
        assert (truth.inv()*now).magnitude()<1e-9, 'Expected one physical reference throughout this track'
        tolerances.append(n*tol['absolute']+tol['relative']*abs(float(oracle@gt_loss)))
        odd=(con[:,:,0]-con[:,:,1])/(2*construction_rad)
        even=con.sum(axis=2)/construction_rad**2
        q=np.column_stack((odd/np.repeat(scales['s_a'],13),even/np.repeat(scales['s_c'],13)))
        ranking=ranked_conditions(ids,q,oracle,gt_loss)
        table=selected_weights(prior['truncated']['frames'][i],ids,ranking,oracle,prior,i)
        if i==0:
            np.testing.assert_array_equal(ids,id0)
            matrix=accepted_frame_zero
        else:
            pose=np.asarray(state['perturbed_camera2lidar'])
            info=camera[unit['token']]
            assert info['camera']==track['camera'] and info['timestamp']==int(state['camera_timestamp'])
            evaluator=RAEE()
            frame=evaluator.prepare_frame((points-pose[:3,3])@pose[:3,:3],info['intrinsics'],edges,
                                          info['size'],np.ones(n),ids)
            values=[]
            for rotation in rotations:
                check()
                values.append(evaluator.terms(frame,rotation)[1])
            matrix=np.asarray(values)
            work+=len(values)
        full=matrix@oracle
        for key,series in accum.items():
            if key not in table:
                for name in series: series[name].append(None)
                continue
            if key[0]=='full':
                sub=slice(None)
                w=oracle
                score=full
            else:
                sub,w=table[key]
                score=matrix[:,sub]@w
                if key[2]=='raw':
                    keep=np.zeros(n,dtype=bool); keep[sub]=True
                    deleted=matrix[:,~keep]@oracle[~keep]
                    np.testing.assert_allclose(full,score+deleted,rtol=1e-10,atol=1e-8)
                    decomposition_error=max(decomposition_error,float(np.max(abs(full-score-deleted))))
            series['loss'].append(score)
            series['construction'].append(np.tensordot(w,con[sub],axes=1))
            series['held'].append(np.tensordot(w,held[sub],axes=1))
    angle=np.rad2deg((truth.inv()*Rotation.from_rotvec(rotations)).magnitude())
    rows=[]
    for (s,r,m),series in accum.items():
        first_missing=next((i for i,v in enumerate(series['loss']) if v is None),40)
        indices=[i for i in PREFIX if i<first_missing]
        output=[]
        if indices:
            bounds=lambda i,_,kind:tolerances[i] if kind=='current' else float(np.mean(tolerances[:i+1]))
            score=prefix_preference(series['loss'][:first_missing],angle,thresholds=THRESHOLDS,
                                    tolerance=bounds,indices=indices)
            for bank in score:
                i=bank['frame']; end=i+1
                fixed=bounds(i,None,'cumulative')
                block={}
                for module,radii in (('construction',construction_rad),('held',held_rad)):
                    response=np.mean(series[module][:end],axis=0)
                    odd=(response[:,0]-response[:,1])/(2*radii)
                    even=response.sum(axis=1)/radii**2
                    block[module]={'odd':odd.tolist(),'even':even.tolist(),
                                   'hard_minimum':float((even-2*np.abs(odd)/radii).min()),
                                   'signed':signed_metrics(response.ravel(),1,fixed)}
                for threshold,view in bank['thresholds'].items():
                    view['preference_reversal']=view['current']['preference']!=view['cumulative']['preference']
                    for v in ('current','cumulative'):
                        view[v]['best_candidate_so3_deg']=float(angle[view[v]['argmin']])
                output.append({'observations':end,'bank':bank,'response':block})
        rows.append({'selector':s,'retention':r,'mode':m,
                     'first_undefined_observation':None if first_missing==40 else first_missing+1,
                     'prefixes':output})
    return {'common_bank_sha256':bank_hash,'candidates':len(rotations),'new_physical_evaluations':work,
            'max_decomposition_absolute_error':decomposition_error,'conditions':rows}
