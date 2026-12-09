"""Raw, normalized and projected SGR truncations on current Validation assets."""
import gzip,hashlib,io,json,tarfile
import numpy as np
from scipy.spatial.transform import Rotation
from truncation import RATIOS,ranked_conditions,variants,signed_metrics,margin_certificate,bank_scores,weight_domain


def frozen_t7_rankings(ids, frame, selectors):
    """Reuse a legal pose's rank prefixes under independently frozen selector names."""
    digest=hashlib.sha256(json.dumps(list(map(str,ids))).encode()).hexdigest()
    if digest!=frame['ordered_feature_identity_sha256']:
        raise ValueError('T7 frame feature identity differs from the E2 receipt')
    n=len(ids)
    target=int(np.ceil(.5*n))
    result={}
    for name in selectors:
        rank=np.asarray(frame['t7_candidate_rank_prefixes'][name])
        if (not np.issubdtype(rank.dtype,np.integer) or rank.shape!=(target,)
                or np.unique(rank).size!=target or np.any(rank<0) or np.any(rank>=n)):
            raise ValueError('T7 rank prefix is incomplete or invalid')
        # The only frozen row above 50% includes all features, so suffix order
        # has no effect on any condition.
        rest=np.ones(n,dtype=bool)
        rest[rank]=False
        result['T7-'+name]=np.r_[rank,np.flatnonzero(rest)]
    return result


def execute(track,inputs,restore,check,scales,prior):
    radii=np.repeat(np.deg2rad([.01,.1,.5]),13)
    held_radii=np.repeat(np.deg2rad([.005,.05,.25,1.]),16)
    ties=scales['probe_loss_tie']
    axis=np.asarray(scales['construction_axes'],dtype=float)
    assert axis.shape==(13,3)
    x,y,z=axis.T
    design=np.column_stack((x*x,y*y,z*z,2*x*y,2*x*z,2*y*z))
    assert np.linalg.matrix_rank(design)==6
    inverse=np.linalg.pinv(design)

    def spectra(directional):
        out=[]
        for row in np.asarray(directional).reshape(3,13):
            xx,yy,zz,xy,xz,yz=inverse@row
            eigen=np.linalg.eigvalsh([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
            fitted=design@np.asarray([xx,yy,zz,xy,xz,yz])
            out.append({'eigenvalues':eigen.tolist(),
                        'fit_residual_l2':float(np.linalg.norm(row-fitted)),
                        'relative_effective_rank':float(abs(eigen).sum()**2/(eigen@eigen)) if np.any(eigen) else 0.})
        return out

    out=[]
    for i,unit in enumerate(inputs):
        check()
        meta,path=restore(unit['meta'],unit['npz'])
        with gzip.open(meta,'rt') as src: identity=json.load(src)
        assert (identity['scene'],identity['camera'],identity['token'])==(track['scene'],track['camera'],unit['token'])
        with np.load(path,allow_pickle=False) as z:
            assert z['conditions'].tolist()==[track['condition']]
            ids=z['feature_id']; n=len(ids)
            assert n==identity['features'] and len(np.unique(ids))==n
            w=z['weights'][6].astype(float)
            gt_loss=z['gt_loss'].reshape(-1).astype(float)
            assert len(gt_loss)==n and abs(w.sum()-n)<=2e-7*n and w.min()>=-2e-7
            con=z['delta'][[1,3,5],:26].reshape(39,2,n).transpose(2,0,1).astype(float)
            held=z['delta'][[0,2,4,6],26:].reshape(64,2,n).transpose(2,0,1).astype(float)
        a=(con[:,:,0]-con[:,:,1])/(2*radii)
        c=con.sum(axis=2)/radii**2
        q=np.column_stack((a/np.repeat(scales['s_a'],13),c/np.repeat(scales['s_c'],13)))
        magnitude=np.linalg.norm(q,axis=1)
        full_q=w@q
        full_mass=float(w@magnitude)
        norm=float(np.linalg.norm(full_q))
        full_con=np.tensordot(w,con,axes=1).ravel()
        full_held=np.tensordot(w,held,axes=1).ravel()
        if 't7_selection' in prior:
            selection=prior['t7_selection']
            e2=prior['t7_e2_receipt']
            assert selection['status']=='VALIDATION_SELECTION_FROZEN'
            assert selection['historical_test_used'] is False and e2['partition']=='validation'
            labels=selection['observable_selectors']
            assert labels and len(labels)==len(set(labels))
            matched=e2['frames'][i]
            assert matched['frame']==i
            priority=frozen_t7_rankings(ids,matched,labels)
        else:
            priority=ranked_conditions(ids,q,w,gt_loss)
        bank=None
        if f'sgr-bank-{i:02}' in prior:
            with tarfile.open(prior[f'sgr-bank-{i:02}']) as bundle:
                rec=json.load(bundle.extractfile('result.json')); raw=bundle.extractfile('matrix.npz').read()
            expected=rec['bank_matrix_sha256'] if 'bank_matrix_sha256' in rec else rec['bank']['matrix']['sha256']
            assert hashlib.sha256(raw).hexdigest()==expected
            with np.load(io.BytesIO(raw),allow_pickle=False) as packet:
                np.testing.assert_array_equal(packet['feature_ids'],ids)
                loss=packet['feature_losses']; rotations=packet['rotations_rad']
            geo=prior['geometry']['records'][i]
            assert geo['sample_token']==unit['token']
            gt=Rotation.from_matrix(geo['states'][track['camera']]['injected_Q']).inv()
            err=np.rad2deg((gt.inv()*Rotation.from_rotvec(rotations)).magnitude())
            bank=(loss,err,loss@w)
        targets=[]
        dedup={}
        base_tol=ties['absolute']+ties['relative']*abs(float(w@gt_loss))/n
        geo_full=margin_certificate(w/n,w/n,a,c,radii)
        for label,rank in priority.items():
            for rho in RATIOS:
                j=int(np.ceil(rho*n))
                idx=np.sort(rank[:j])
                key=hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()
                if key not in dedup:
                    local=w[idx]
                    omitted=np.ones(n,dtype=bool); omitted[idx]=False
                    omitted_bound=float(abs(w[omitted])@magnitude[omitted])
                    error=float(np.linalg.norm(full_q-local@q[idx]))
                    assert error<=omitted_bound+1e-8*max(1.,omitted_bound)
                    block={'retained':j,'retained_weight_mass':float(local.sum()),
                           'oracle_response_mass_recall':float(local@magnitude[idx])/full_mass if full_mass>0 else None,
                           'response_mass_recall':float(magnitude[idx].sum()/magnitude.sum()) if magnitude.sum()>0 else None,
                           'weight_mass_recall':float(local.sum()/n),'omitted_response_upper_bound':omitted_bound,
                           'net_absolute_error':error,'net_relative_error':error/norm if norm>1e-12 else None,
                           'omitted_cancellation':error/omitted_bound if omitted_bound>0 else None,
                           'negative_archive_roundoff_mass':float(np.maximum(-w,0).sum()),
                           'normalization_status':'DEFINED' if local.sum()>0 else 'ZERO_MASS','variants':{}}
                    for mode,values in variants(local,n):
                        cut=np.zeros(n); cut[idx]=values
                        measured=margin_certificate(w/n,cut/n,a,c,radii)
                        cm=np.tensordot(cut,con,axes=1).ravel()
                        hm=np.tensordot(cut,held,axes=1).ravel()
                        margins=measured['margin']
                        probe_threshold=2*base_tol/radii**2
                        summary={'weight_mass':float(values.sum()),'cap_exceeded':int(np.sum(values>4+2e-7)),
                                 'zero_weights':int(np.sum(abs(values)<=2e-7)),
                                 'weight_change_l2':float(np.linalg.norm(values-local)),
                                 'construction':signed_metrics(cm,n,base_tol),'held_out':signed_metrics(hm,n,base_tol),
                                 'min_margin':float(margins.min()),'p05_margin':float(np.quantile(margins,.05)),
                                 'positive_certified':int(np.sum((measured['old_margin']>probe_threshold)&(measured['lower']>probe_threshold))) if mode=='raw' else None,
                                 'positive_retained':int(np.sum((measured['old_margin']>probe_threshold)&(margins>probe_threshold))),
                                 'odd':(a.T@cut/n).tolist(),'even':(c.T@cut/n).tolist()}
                        # Fixed tolerance is in the original per-feature loss units.
                        # Rescale the tolerance only for positive scalar multiples of raw weights.
                        summary['fixed_physical_tolerance'] = base_tol
                        if mode == 'projected':
                            summary['signed_scale_equivalent'] = {'status': 'NOT_APPLICABLE_PROJECTED'}
                        else:
                            multiplier = float(values.sum() / local.sum()) if mode != 'raw' else 1.
                            scaled_tolerance = base_tol * multiplier
                            summary['signed_scale_equivalent'] = {
                                'status': 'DEFINED', 'multiplier': multiplier,
                                'tolerance': scaled_tolerance,
                                'construction': signed_metrics(cm, n, scaled_tolerance),
                                'held_out': signed_metrics(hm, n, scaled_tolerance)}
                        summary['weight_domains'] = {
                            'full_population': weight_domain(cut, n),
                            'subset': weight_domain(values, j)}
                        average_a=(a.T@cut)/n
                        average_c=(c.T@cut)/n
                        gamma=float(average_c.min())
                        summary['finite_radius_hessian_fit']=spectra(average_c)
                        summary['full_f4_constraint_diagnostic']={
                            'mass_residual':float(abs(cut.sum()-n)),
                            'cap_excess':float(max(0.,cut.max()-4.)),
                            'gamma_upper':gamma,
                            'bias_residual_at_gamma_upper':float(max(0.,abs(average_a).max()-np.deg2rad(.01)*gamma))}
                        if bank is not None:
                            loss,errs,full=bank
                            if mode=='raw' and j==n:
                                score=full
                            elif label=='T1' and mode=='raw' and 't1_reference' in prior:
                                accepted=next(x for x in prior['t1_reference']['frames'] if x['frame']==i)
                                assert accepted['bank_matrix_sha256']==expected
                                row=next(x for x in accepted['frontier'] if x['fraction']==rho)
                                score=np.asarray(row['results']['archive_truncated']['loss'],dtype=float)
                                assert row['retained']==j and score.shape==full.shape
                                summary['raw_bank_scoring_source']='accepted archive_truncated receipt'
                            else:
                                score=loss[:,idx]@values
                            scale=float(values.sum()/local.sum()) if local.sum()>0 and mode in ('mass_m','mass_n') else 1.
                            tol=base_tol*n*scale
                            deleted=loss[:,omitted]@w[omitted] if mode=='raw' else None
                            summary['bank']=bank_scores(loss,errs,full,score,tol,raw=mode=='raw',deleted_scores=deleted)
                        block['variants'][mode]=summary
                    dedup[key]=block
                targets.append({'selector':label,'retention':rho,'subset_sha256':key})
        out.append({'frame':i,'features':n,'full_construction':signed_metrics(full_con,n,base_tol),
                    'full_held':signed_metrics(full_held,n,base_tol),'full_min_margin':float(geo_full['margin'].min()),
                    'oracle_weight_domain':weight_domain(w, n),
                    'conditions':targets,'unique_subsets':dedup,'historical_test_opened':False})
    return out
