"""Development-only subset physics timing and matched finite bank checks."""
from time import perf_counter, process_time
import json
import numpy as np
from sgr_pilot import order, SEEDS

def pilot(track,check,commit,fetch,optional):
    from phase_ii.line_a.responses import project
    from phase_iii.geometry import rotation_error
    from ceilings import grouped_margin,grouped_response_approximation,geometric_ceiling
    from scipy.spatial import cKDTree
    frames=[]
    for f in (0,9,19,29,39):
        check()
        obj=track.frame(f)
        e,c=obj['evaluator'],obj['camera']
        ids=obj['id'];n=len(ids)
        start=perf_counter()
        visible,loss,_,_=e.terms(c,np.zeros(3))
        ranking=order(ids,np.abs(loss))
        select_seconds=perf_counter()-start
        task=f'I-bank-{f:02}'
        with np.load(fetch(task,'matrix.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(ids,z['feature_ids'])
            matrix=np.asarray(z['feature_losses'],dtype=np.float64)
            rotations=z['rotations_rad']
        errs=np.rad2deg(rotation_error(track.gt,rotations))
        # Seven deterministic frozen-bank candidates, sampled uniformly across archive order.
        indices=np.linspace(0,len(errs)-1,7,dtype=int)
        def measure(frame):
            timings=[]
            for _ in range(3):
                check()
                start=perf_counter();cpu=process_time()
                result=np.array([e.terms(frame,rotations[int(i)])[1] for i in indices])
                timings.append({'wall_s':perf_counter()-start,'cpu_s':process_time()-cpu})
            return result,timings
        full,full_times=measure(c)
        np.testing.assert_allclose(full,matrix[indices],atol=1e-9,rtol=5e-8)
        rows=[]
        for frac in (.05,.1,.2,.5):
            check()
            m=int(np.ceil(n*frac))
            sel=ranking[:m]
            start=perf_counter()
            subset=e.prepare_frame(c.points[sel],c.intrinsic,c.tree.data,
                                   track.geometry[f][2],np.ones(m),ids[sel])
            setup=perf_counter()-start
            values,timing=measure(subset)
            np.testing.assert_allclose(values,matrix[indices][:,sel],atol=1e-9,rtol=5e-8)
            raw=obj['teacher'][sel]
            # Nonnegative tolerance adjustment applies only to a new truncation control.
            raw=np.maximum(raw,0)
            matched=raw*m/raw.sum() if raw.sum()>0 else None
            constrained=bool(matched is not None and matched.max()<=4+1e-7)
            control={'archive_truncation_status':'ZERO_MASS' if matched is None else 'FEASIBLE' if constrained else 'CAP_EXCEEDED'}
            small=matrix[:,sel]
            lp=grouped_margin(obj['b'][:,sel],np.ones(m),seconds=2.)
            fit=grouped_response_approximation(obj['p'][:,sel],np.ones(m),
                 obj['p']@obj['teacher'],max_steps=20,tolerance=1e-7,check=check)
            weight=fit.pop('weight')
            scores=small@weight
            bg=matrix.sum(axis=1)-small.sum(axis=1)+scores
            assert abs(weight.sum()-m)<=m*1e-7
            if matched is not None:
                control.update(truncated_best_deg=float(errs[np.argmin(small@matched)]),
                   capped_projected_best_deg=float(errs[np.argmin(small@project(matched,[m]))]))
            cert=geometric_ceiling(small,errs<=.5,np.arange(m),[int(errs.argmin())],
                   tolerance=track.tolerance['absolute']*m,seconds=1,check=check)
            cert_weights=cert.pop('weight')
            np.testing.assert_allclose(np.min((small[errs>.5]-small[cert['near_candidate']])@cert_weights),
                                       cert['lower'],rtol=1e-6,atol=1e-6)
            rows.append({'fraction':frac,'selected':m,'full_size':n,'subset_uniform_best_deg':float(errs[np.argmin(small.sum(axis=1))]),
                         'native_qp_best_deg':float(errs[np.argmin(scores)]),'background_best_deg':float(errs[np.argmin(bg)]),
                         'lp_bound':[lp.lower,lp.upper],'qp':fit,'global_witness':cert,
                         'direct_subset_seven_calls':timing,'subset_setup_s':setup,'archive_control':control})
        frames.append({'frame':f,'full_7_calls':full_times,'current_loss_selection_s':select_seconds,'rows':rows})
    commit('sgr-subset-dev',{'partition':'validation','track':0,'frames':frames,
          'scope':'Additional independent E3/E4 controls. Fixed archive candidate timing, excluding neural descriptors and online clocks.'})
