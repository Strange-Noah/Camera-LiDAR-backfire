"""Phase IV independent extensions evaluated on frozen SGR subset weights."""
import gzip
import hashlib
import io
import json
from math import ceil
import tarfile
import numpy as np
from scipy.spatial.transform import Rotation

from exact import RAEE
from extension import extend
from sgr_pilot import order
from truncation import bank_scores, ranked_conditions, variants as truncation_variants


def verified_truncation_weights(ids, q, oracle, gt_loss, accepted_frame):
    """Bind each prioritized witness to the independently accepted feature set."""
    rankings = ranked_conditions(ids, q, oracle, gt_loss)
    selected = {}
    for cell in accepted_frame['conditions']:
        selector, rho = cell['selector'], cell['retention']
        if selector not in ('T1', 'T2') or rho == 1.:
            continue
        subset = np.sort(rankings[selector][:ceil(len(ids)*rho)])
        identity = hashlib.sha256(subset.astype('<i8').tobytes()).hexdigest()
        if identity != cell['subset_sha256']:
            raise ValueError('Extension subset differs from its accepted identity')
        for mode, weight in truncation_variants(oracle[subset], len(ids)):
            lifted = np.zeros(len(ids))
            lifted[subset] = weight
            selected[(rho, f'{selector}_{mode}')] = lifted
    return selected


def execute(track,inputs,restore,check,scales,prior,camera):
    radius=np.repeat(np.deg2rad([.01,.1,.5]),13)
    camera={x['token']:x for x in camera}
    out=[]
    for i in (0,9,19,29,39):
        check()
        unit=inputs[i]
        meta,path=restore(unit['meta'],unit['npz'])
        with gzip.open(meta,'rt') as src:
            identity=json.load(src)
        assert (identity['scene'],identity['camera'],identity['token'])==(track['scene'],track['camera'],unit['token'])
        with np.load(path,allow_pickle=False) as z:
            assert z['conditions'].tolist()==[track['condition']]
            ids=z['feature_id']; n=len(ids)
            points=z['xyz']; edges=z['image_edge_xy']
            oracle=z['weights'][6].astype(float)
            gt_loss=z['gt_loss'].reshape(-1).astype(float)
            con=z['delta'][[1,3,5],:26].reshape(39,2,n).transpose(2,0,1).astype(np.float64)
        with tarfile.open(prior[f'sgr-bank-{i:02}']) as bundle:
            original=json.load(bundle.extractfile('result.json'))
            raw=bundle.extractfile('matrix.npz').read()
        shared_sha=original.get('bank_matrix_sha256') or original['bank']['matrix']['sha256']
        assert hashlib.sha256(raw).hexdigest()==shared_sha
        with np.load(io.BytesIO(raw),allow_pickle=False) as bank:
            np.testing.assert_array_equal(bank['feature_ids'],ids)
            rotations=bank['rotations_rad']; losses=bank['feature_losses']
        geo=prior['geometry']['records'][i]
        assert geo['sample_token']==unit['token']
        state=geo['states'][track['camera']]
        cam=camera[unit['token']]
        assert cam['camera']==track['camera'] and cam['timestamp']==int(state['camera_timestamp'])
        pose=np.asarray(state['perturbed_camera2lidar'])
        truth=Rotation.from_matrix(state['injected_Q']).inv()
        distances=(truth.inv()*Rotation.from_rotvec(rotations)).magnitude()*180/np.pi
        # Same physical frame preparation as the frozen Phase IV archive code.
        evaluator=RAEE()
        prepared=evaluator.prepare_frame((points-pose[:3,3])@pose[:3,:3],cam['intrinsics'],edges,
                                         cam['size'],np.ones(n),ids)
        odd=(con[:,:,0]-con[:,:,1])/(2*radius)
        even=con.sum(axis=2)/radius**2
        q=np.column_stack((odd/np.repeat(scales['s_a'],13),even/np.repeat(scales['s_c'],13)))
        ranks=order(ids,np.linalg.norm(q,axis=1))
        if 'truncated' in prior:
            accepted=prior['truncated']['frames'][i]
            assert accepted['frame']==i and accepted['features']==n
            variants=verified_truncation_weights(ids,q,oracle,gt_loss,accepted)
        else:
            variants={}
            for rho in (.01,.05,.10,.20,.50):
                m=ceil(n*rho)
                ridx=ranks[:m]
                idx=np.sort(ridx)
                w=np.zeros(n); w[idx]=1.
                variants[(rho,'uniform_native')]=w
                for mode in ('lp','qp','native','background'):
                    cell=next(x for x in prior[mode]['frames'][i]['frontier'] if x['fraction']==rho)
                    local=cell[mode]['weight'] if mode in ('lp','qp') else cell.get('weight')
                    if local is None: continue
                    local=np.asarray(local)
                    if mode in ('lp','qp'): local=local[np.argsort(ridx)]
                    lifted=np.ones(n) if mode=='background' else np.zeros(n)
                    lifted[idx]=local
                    variants[(rho,mode)]=lifted
        witnesses=[]
        for (rho,mode),weights in variants.items():
            for epsilon in (.5,1.,2.):
                near=np.flatnonzero(distances<=epsilon)
                anchor=int(near[np.argmin(losses[near]@weights)])
                witnesses.append((f'{mode}:{rho}',epsilon,anchor,weights))
        def evaluate(candidate):
            check()
            return evaluator.terms(prepared,candidate)[1]
        thresholds=scales['probe_loss_tie']
        if 'truncated' in prior:
            # Freeze one physical Loss tolerance, anchored to the full Oracle
            # at the same true pose used by the accepted shared Bank scorer.
            full_tolerance=n*thresholds['absolute']+thresholds['relative']*abs(float(oracle@gt_loss))
            ties=(full_tolerance,0.)
        else:
            ties={(label,eps):(float(w.sum())*thresholds['absolute'],thresholds['relative'])
                  for label,eps,_,w in witnesses}
        report,_,_=extend(rotations,losses,truth.as_rotvec(),evaluate,witnesses,ties)
        result={'frame':i,'bank_sha256':shared_sha,'conditions':len(variants),'extensions':report}
        archive_key=f'extension-{i:02}'
        if archive_key in prior:
            with tarfile.open(prior[archive_key]) as bundle:
                meta=json.load(bundle.extractfile('result.json'))
                archived=bundle.extractfile('extension.npz').read()
            assert meta['frame']==i and meta['split']=='validation' and meta['original_matrix_sha256']==shared_sha
            with np.load(io.BytesIO(archived),allow_pickle=False) as source:
                np.testing.assert_array_equal(source['feature_ids'],ids)
                new=np.asarray(source['feature_losses'])
                rotations_ext=source['candidates_rad']
            all_losses=np.concatenate((losses,new))
            all_rotations=np.concatenate((rotations,rotations_ext))
            all_errors=(truth.inv()*Rotation.from_rotvec(all_rotations)).magnitude()*180/np.pi
            full=all_losses@oracle
            result['phase_iv_archive_extension']={
                'matrix_sha256':hashlib.sha256(archived).hexdigest(),'prior_candidates':len(rotations),
                'archive_extra_candidates':len(rotations_ext),'repeated_physical_evaluations':0,
                'conditions':[{'rho':rho,'name':mode,'scores':bank_scores(
                        all_losses,all_errors,full,all_losses@w,full_tolerance,raw=False)}
                    for (rho,mode),w in variants.items()]}
        out.append(result)
    return out
