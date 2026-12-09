"""Train-only selector controls and held-back GT scores on four legal pose streams."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from time import perf_counter
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.transform import Rotation

from descriptor_qualification import representatives,samples
from ocamo.full_method import core
from phase_ii.line_a.descriptors import conservative_certificate,physical_descriptors
from phase_ii.line_b.exact import SIGMA
from phase_iii.diagnostics import VARIANTS,descriptors
from response_neighbors import module_balanced
from physical_selectors import matched_recall,score_frame,visibility_envelopes
from selector_controls import CausalGroups,jointly_scaled_response
from train_reference import StrengthIndex
from sgr_pilot import SEEDS,concentration,order


def training(runtime,check):
    prior=runtime/'results/phase-iii/ocamo-phase-iii-a-ii-1796187406'
    normfile=runtime/'results/phase-iii/ocamo-phase-iii-a-ii-1796206092/A_FORMAL_NORMALIZATION.json'
    norms={key:tuple(np.asarray(part) for part in value) for key,value in json.loads(normfile.read_bytes()).items()}
    ref,identities,files=samples(prior,'train',track_ordinals=representatives('train',14))
    j=ref['XJ']
    assert j.shape[1]==15 and len({identity[0] for identity in identities})==14
    gn=np.linalg.norm(j[:,6:9],axis=1)
    hn=np.sqrt(np.sum(j[:,9:]**2*np.asarray([1,2,2,1,2,1]),axis=1))
    def nonzero_p95(values):
        return float(np.quantile(values[np.isfinite(values)&(values>0)],.95))
    scales=(nonzero_p95(gn),nonzero_p95(hn))
    strength=np.linalg.norm(ref['truth'],axis=1)
    workers=min(4,len(os.sched_getaffinity(0))) if hasattr(os,'sched_getaffinity') else 1
    models={}
    for name,modules in VARIANTS.items():
        check()
        widths=[2*ref[m].shape[1] for m in modules]
        z=module_balanced(descriptors(ref,name,norms),widths)
        masks=np.column_stack([~np.isfinite(ref[m]) for m in modules])
        models[name]=(StrengthIndex(z,masks,strength,identities,workers=workers),widths,modules)
    return norms,scales,files,models


def diverse_rank(ids,gradient,priority):
    """Round-robin directional strata using dominant signed observable axis."""
    axis=np.argmax(abs(gradient),axis=1)
    sign=gradient[np.arange(len(ids)),axis]>=0
    strata=2*axis+sign+1
    strata[~np.any(gradient,axis=1)]=0
    base=order(ids,priority)
    groups=[base[strata[base]==name] for name in range(7)]
    groups=[items for items in groups if len(items)]
    return np.asarray([items[j] for j in range(max(map(len,groups))) for items in groups if j<len(items)],dtype=int)


def diagnostics(truth,adverse,truth_prefixes,rank,scores=None):
    row={}
    for ratio,target in truth_prefixes.items():
        k=len(target)
        selected=rank[:k]
        overlap=len(np.intersect1d(target,selected,assume_unique=True))
        row[str(ratio)]={'recall':overlap/k,'precision':overlap/k,'jaccard':overlap/(2*k-overlap),
                         'adverse_mass_recall':float(adverse[selected].sum()/adverse.sum()) if adverse.sum() else None}
    rho=None
    if scores is not None and np.ptp(scores)>0 and np.ptp(truth)>0:
        rho=float(spearmanr(scores,truth).statistic)
    return row,rho


def pilot(track,check,commit,frames,causal,predictor,runtime,frozen_data,edge_radius,*,gated_ordinal,pose_names):
    from dataclasses import replace
    norms,scales,references,index=training(runtime,check)
    t=track.track
    observations=tuple(frames())
    assert len(observations)==40
    streams={'initial':[np.zeros(3)]*40} if 'initial' in pose_names else {}
    for name in (n for n in pose_names if n!='initial'):
        def prediction(frame,theta,i):
            return (np.ones(len(frame.point_xyz)),{}) if name=='Original OCaMo' else predictor(frame,theta,i,name)
        result=causal(iter(observations),prediction,track.gt,original_scalar=name=='Original OCaMo')
        streams[name]=[np.asarray(r['theta_before']) for r in result]
    out={}
    for name,poses in streams.items():
        history=CausalGroups(.5)
        group_results=[]
        for i,pose in enumerate(poses):
            check()
            o=track.frame(i); frame=replace(o['camera'],weights=np.ones(len(o['id'])))
            e=o['evaluator']; ids=o['id']
            part=slice(track.offsets[i],track.offsets[i+1])
            q=np.column_stack((t.response.odd[part]/t.response.scale_a,t.response.even[part]/t.response.scale_c))
            truth=np.linalg.norm(q,axis=1)
            # Evaluation targets are shared for every selector. Sorting/hashing
            # the same privileged target again per selector cannot change rank.
            truth_order=order(ids,truth)
            truth_prefixes={rho:truth_order[:int(np.ceil(rho*len(ids)))]
                            for rho in (.01,.05,.10,.20,.50,1.)}

            r=t.response.radii
            adverse=np.maximum(-(t.response.even[part]-2*abs(t.response.odd[part])/r)/t.response.scale_c,0.).sum(axis=1)
            timing={}
            started=perf_counter()
            visible,scores,gradient,hessian=score_frame(
                e,frame,pose,SIGMA,include=('loss','nearest','analytical','probe'),
                return_derivatives=True)
            scores['joint']=jointly_scaled_response(scores['gradient_norm'],scores['hessian_norm'],*scales)
            for probe,radius_indices in (('probe_0.1deg',(13,)),('probe_0.5deg',(26,)),('probe_dual',(13,26))):
                scales_q=np.concatenate([np.tile([t.response.scale_a[j],t.response.scale_c[j]],3) for j in radius_indices])
                scores[probe]=np.linalg.norm(scores[probe]/scales_q,axis=1)
            timing['physics_and_probes_s']=perf_counter()-started
            ranked={key:order(ids,value) for key,value in scores.items()}
            ranked['diversity']=diverse_rank(ids,gradient,scores['joint'])
            started=perf_counter()
            sensed=observations[i]
            points,vis,extra=sensed.observable(pose,core.camera_points,core.project,edge_radius)
            uv=extra['pre_uv']
            width,height=frame.image_size
            groups=[(int(u*16/width),int(v*12/height)) if valid else (-1,-1)
                    for (u,v),valid in zip(uv,vis)]
            scores['causal_history']=history.score(i,groups,scores['current_loss'])
            ranked['causal_history']=order(ids,scores['causal_history'])
            history.record_paid(i,groups,scores['current_loss'])
            values={'X0':frozen_data.inputs(sensed.static_x0,dynamic=extra)[0],
                    **physical_descriptors(dict(sensed.sensors,points_camera=points),conservative_certificate,b1_certificates=True)}
            coverage={}
            knn_started=perf_counter()
            for model,(reference,widths,modules) in index.items():
                x=module_balanced(descriptors(values,model,norms),widths)
                masks=np.column_stack([~np.isfinite(values[m]) for m in modules])
                predictions=reference.predict(x,masks,t.scene)
                for k,scalar in predictions.items():
                    key=f'{model}_knn{k}'
                    mask=np.isfinite(scalar)
                    coverage[key]=int(mask.sum())
                    if mask.all():
                        ranked[key]=order(ids,scalar); scores[key]=scalar
            timing['descriptor_knn_s']=perf_counter()-knn_started
            timing['causal_and_dynamic_descriptor_knn_s']=perf_counter()-started
            masks={'current_visibility':visible,**{f'visibility_{k}':m for k,m in visibility_envelopes(frame,pose).items()}}
            selected=matched_recall(ids,ranked,masks,truth,SEEDS)
            quality={}
            for key,rank in ranked.items():
                metrics,rho=diagnostics(truth,adverse,truth_prefixes,rank,scores.get(key))
                quality[key]={'retention_metrics':metrics,'spearman':rho}
            concentration_rows={}
            for key in ('current_loss','gradient_norm','hessian_norm'):
                vector=scores[key]
                concentration_rows[key]={'all':concentration(ids,vector),'visible':concentration(ids[visible],vector[visible])}
            rank=order(ids,scores['joint'])
            geometry={}
            for rho in (.01,.02,.05,.10,.20,.25,.50,1.):
                keep=rank[:int(np.ceil(rho*len(ids)))]
                g0=gradient.sum(axis=0)
                gs=gradient[keep].sum(axis=0)
                denom=float(np.linalg.norm(g0)*np.linalg.norm(gs))
                geometry[str(rho)]={'absolute_gradient_axis_mass':abs(gradient[keep]).sum(axis=0).tolist(),
                    'net_gradient_cosine':float((g0@gs)/denom) if denom else None,
                    'signed_hessian_eigenvalues':np.linalg.eigvalsh(hessian[keep].sum(axis=0)).tolist()}
            # Retain only the potentially reused T7 prefix. The integer positions
            # are meaningful only after the ordered feature identity is verified.
            keep_count=int(np.ceil(.50*len(ids)))
            identity=sha256(json.dumps(list(map(str,ids))).encode()).hexdigest()
            prefixes={key:r[:keep_count].tolist() for key,r in ranked.items()}
            group_results.append({'t7_candidate_rank_prefixes':prefixes,
                    'ordered_feature_identity_sha256':identity,'frame':i,'feature_count':len(ids),'visibility_count':int(visible.sum()),
                    'e1_observable_concentration':concentration_rows,'e1_analytic_coverage':geometry,
                    'gt_construction_response_zero_count':int(np.sum(truth==0)),
                    'visibility_domain_unobservable_counts':{k:int((~v).sum()) for k,v in masks.items()
                                                           if k.startswith('visibility_')},

                    'd2_coverage':coverage,'results':selected,'diagnostics':quality,'timing':timing})
        commit('sgr-e2-'+{'initial':'initial','Original OCaMo':'original','Conditional v1':'conditional','N2':'n2'}[name],
               {'partition':'validation','track':gated_ordinal,'pose_stream':name,'frames':group_results,
                'train_input_index':references,'train_gradient_hessian_p95':scales,
                'offline_exact_knn_workers':next(iter(index.values()))[0].workers,
                'scope':'one lawful pose stream; no selector freeze or Historical Test'})
