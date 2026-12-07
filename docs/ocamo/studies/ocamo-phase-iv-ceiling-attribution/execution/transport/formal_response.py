"""Hash-sampled and frame-level Test response diagnostics using Train references."""
from hashlib import sha256
from time import perf_counter
import numpy as np
from descriptor_qualification import samples,representatives
from phase_iii.diagnostics import VARIANTS,descriptors,feature_order,response_statistics
from response_neighbors import module_balanced,response_neighbors
from gates_science import masks

def response_diagnostic(track, archived, prior, scales, ordinal, output, check, commit):
    start=perf_counter()
    q=np.column_stack((archived.response.odd/archived.response.scale_a,
                       archived.response.even/archived.response.scale_c))
    assert q.shape==(len(archived.x0),78) and np.isfinite(q).all()
    ids=[]; hash_values=[]; pick=[]; records=[]
    for frame in range(40):
        check()
        a,b=track.offsets[frame:frame+2]
        features=archived.feature_ids[frame]
        fprint=f'test/{ordinal}/{frame}'
        order=feature_order(fprint,features)
        current=q[a:b]
        strength=np.linalg.norm(current,axis=1)
        groups=masks(current,order)
        records.append({'frame':frame,'strata':{
            name:{'count':len(idx),'nonzero':int((strength[idx]>0).sum()),
                  'min_strength':float(strength[idx].min()),
                  'member_sha256':sha256(features[idx].tobytes()).hexdigest()}
            for name,idx in groups.items()}})
        selected=order[:min(32,len(order))]
        pick.extend(a+selected)
        ids.extend((ordinal,frame,str(features[i])) for i in selected)
        hash_values.extend(sha256(f'{fprint}:{features[i]}'.encode()).hexdigest() for i in selected)
    selected=np.asarray(pick)
    truth=q[selected]
    strength=np.linalg.norm(truth,axis=1)
    assert len(ids)==len(set(ids))==len(truth)
    high=masks(truth,np.argsort(hash_values,kind='stable'))
    t,train_ids,refs=samples(prior,'train',track_ordinals=representatives('train',14))
    scene=archived.scene
    assert scene not in {x[0] for x in train_ids}
    raw={'truth':truth,'feature_identity':np.asarray(ids),'feature_hash':np.asarray(hash_values),
         'full_response_strength':np.linalg.norm(q,axis=1),'full_frame_offsets':track.offsets}
    report={}
    sampled={'X0':archived.x0[selected],**{k:v[selected] for k,v in archived.modules.items()}}
    for variant in ('X0','Xphysics','Xnew'):
        check()
        mods=VARIANTS[variant]
        widths=[2*t[m].shape[1] for m in mods]
        x=module_balanced(descriptors(t,variant,scales),widths)
        y=module_balanced(descriptors(sampled,variant,scales),widths)
        result=response_neighbors(x,t['truth'],y, train_identity=train_ids,
            query_identity=[(scene,'test',*ref) for ref in ids],
            train_missing=np.column_stack([~np.isfinite(t[m]) for m in mods]),
            query_missing=np.column_stack([~np.isfinite(sampled[m]) for m in mods]))
        report[variant]={}
        for k,r in result.items():
            for name,v in r.items():raw[f'{variant}_{k}_{name}']=v
            report[variant][str(k)]={}
            for name,rank in high.items():
                keep=rank[r['covered'][rank]]
                stats=None
                if len(keep):
                    actual=truth[keep]; predicted=r['mean'][keep]
                    stats=dict(response_statistics(predicted,actual,1e-8),
                        normalized_rmse=float(np.sqrt(np.mean((predicted-actual)**2))),
                        conditional_variance_proxy=float(r['conditional_variance_proxy'][keep].mean()),
                        signed_conflict_rate=float(r['signed_conflict_rate'][keep].mean()),
                        neighbor_radius_p50_p95=np.quantile(r['neighbor_radius'][keep],[.50,.95]).tolist(),
                        nearest_distance_p50_p95=np.quantile(r['nearest_distance'][keep],[.50,.95]).tolist())
                report[variant][str(k)][name]={'population':len(rank),'covered':len(keep),
                    'coverage':len(keep)/len(rank),'nonzero_fraction':float((strength[rank]>0).mean()),
                    'coordinate_sign_denominator':int(np.count_nonzero(truth[keep])),
                    'weighted_error_denominator':float(strength[keep].sum()),'metrics':stats}
    f=output/'response-predictions.npz'
    np.savez_compressed(f,**raw)
    commit('III-response-test',{'split':'historical_test','trajectory':ordinal,'population':len(ids),
          'train_rows':len(train_ids),'train_inputs':refs,'full_frame_summary':records,
          'per_track_stratified_neighbors':report,'raw_predictions_available_for_scene_aggregation':True,
          'wall_seconds':perf_counter()-start},{'predictions.npz':f})
