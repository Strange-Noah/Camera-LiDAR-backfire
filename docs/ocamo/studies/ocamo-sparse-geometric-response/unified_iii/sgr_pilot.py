"""Bounded SGR Stage 0 Validation parity and primitive timing."""
import hashlib
import json
from math import ceil
from time import perf_counter

import numpy as np

RATIOS=(.01,.02,.05,.10,.20,.25,.50,1.)
TARGETS=(.50,.80,.90,.95,.99)
SEEDS=(20261130,20261131,20261132,20261133,20261134)

def order(ids,score,seed=0):
    if len(ids)!=len(score) or not np.isfinite(score).all():
        raise ValueError("Invalid feature scores")
    tie=[hashlib.sha256(f'{seed}:{i}'.encode()).hexdigest() for i in ids]
    if len(set(tie))!=len(ids):
        raise ValueError("Duplicate feature identities")
    return np.lexsort((tie,-score))

def concentration(ids,score):
    score=np.asarray(score,dtype=np.float64)
    if np.any(score<0):
        raise ValueError("Expected a nonnegative score")
    if not len(score):
        return {'status':'EMPTY'}
    ranks=order(ids,score)
    mass=np.cumsum(score[ranks])
    total=mass[-1]
    if total==0:
        return {'status':'ZERO_MASS'}
    return {'status':'DEFINED','effective_fraction':float(total**2/(score@score)/len(score)),
            'mass':{str(p):float(mass[ceil(p*len(score))-1]/total) for p in RATIOS},
            'fraction_needed':{str(t):float((np.searchsorted(mass,t*total)+1)/len(score)) for t in TARGETS}}

def pilot(track,check,commit,fetch,optional):
    from ceilings import grouped_margin,grouped_response_approximation,geometric_ceiling
    from phase_iii.geometry import rotation_error
    from phase_ii.line_b.derivatives import feature_derivatives
    from ocamo.full_method import core
    optional['sgr_scope']='Stage 0 representative Validation trajectory; no Historical Test access'
    rows=[]
    chosen=(0,9,19,29,39)
    for i in chosen:
        check()
        start=perf_counter()
        obj=track.frame(i)
        ids=obj['id']
        p=np.asarray(obj['p'],dtype=np.float64)
        teacher=np.asarray(obj['teacher'],dtype=np.float64)
        n=len(ids)
        assert len(set(ids))==n and np.isfinite(p).all()
        np.testing.assert_allclose(teacher.sum(),n,rtol=1e-7)
        assert teacher.min()>=-1e-7 and teacher.max()<=4+1e-7
        evaluator,camera=obj['evaluator'],obj['camera']
        v,loss,_,neighbors=evaluator.terms(camera,np.zeros(3))
        np.testing.assert_allclose(loss.sum(),core.loss(camera.tree,obj['packet']['xyz'],track.geometry[i][0],
                                    camera.intrinsic,(track.geometry[i][2][1],track.geometry[i][2][0]),np.zeros(3)),
                                    rtol=2e-8,atol=1e-6)
        norms=np.linalg.norm(p,axis=0)
        t=track.track
        sl=slice(track.offsets[i],track.offsets[i+1])
        q=np.column_stack((t.response.odd[sl]/t.response.scale_a,t.response.even[sl]/t.response.scale_c))
        strengths=np.linalg.norm(q,axis=1)
        grad=np.zeros(n); hess=np.zeros(n)
        if np.any(v):
            _,g,h=feature_derivatives(camera.points[v],camera.intrinsic,camera.tree.data[neighbors[v]])
            grad[v]=np.linalg.norm(g,axis=1)
            hess[v]=np.linalg.norm(h,axis=(1,2))
        counts=np.ones(ceil(.1*n))
        take=order(ids,strengths)[:len(counts)]
        drop=np.ones(n,dtype=bool)
        drop[take]=False
        norm_delta=np.linalg.norm(q.sum(axis=0)-q[take].sum(axis=0))
        bound=strengths[drop].sum()
        assert norm_delta<=bound+1e-8*max(1.,bound)
        begin=perf_counter()
        lp=grouped_margin(obj['b'][:,take],counts,seconds=2)
        fit=grouped_response_approximation(p[:,take],counts,p@teacher,max_steps=20,tolerance=1e-7,check=check)
        assert lp.lower<=lp.upper+1e-7 and fit['primal_residual']<=1e-7*len(counts)
        solve_seconds=perf_counter()-begin
        task=f'I-bank-{i:02}'
        evidence=json.loads(fetch(task,'result.json').read_bytes())['bank']
        with np.load(fetch(task,'matrix.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['feature_ids'],ids)
            matrix=np.asarray(z['feature_losses'],dtype=np.float64)
            rotations=z['rotations_rad']
        names=evidence['methods']; archived=np.asarray(evidence['losses'])
        for name,w in [('Uniform',np.ones(n)),('Numerical Oracle',teacher)]:
            np.testing.assert_allclose(matrix@w,archived[:,names.index(name)],rtol=5e-8,atol=1e-6)
        for idx in np.unique([0,len(rotations)//2,len(rotations)-1]):
            direct=evaluator.terms(camera,rotations[idx])[1]
            np.testing.assert_allclose(matrix[idx,take],direct[take],rtol=5e-8,atol=1e-9)
        single=matrix[:,take]@fit.pop('weight')
        np.testing.assert_allclose(matrix[:,drop].sum(axis=1)+matrix[:,take].sum(axis=1),matrix.sum(axis=1))
        assert np.argmin(single)==np.argmin(single*n/len(take))
        err=np.rad2deg(rotation_error(track.gt,rotations))
        near=err<=.5
        begin=perf_counter()
        global_record=geometric_ceiling(matrix[:,take],near,np.arange(len(take)),[int(err.argmin())],
           tolerance=track.tolerance['absolute']*n,seconds=1,check=check)
        w=global_record.pop('weight')
        witness=global_record['near_candidate']
        gap=float(np.min((matrix[~near][:,take]-matrix[witness,take])@w))
        np.testing.assert_allclose(gap,global_record['lower'],atol=1e-6,rtol=1e-6)
        rows.append({'frame':i,'features':n,'visible':int(v.sum()),'gt_response':concentration(ids,strengths),
                     'current_loss':concentration(ids,np.abs(loss)),'current_gradient':concentration(ids,grad),
                     'current_hessian':concentration(ids,hess),'top10_delta':float(norm_delta),'top10_bound':float(bound),
                     'local_solve_s':solve_seconds,'global_solve_s':perf_counter()-begin,'qp':fit,
                     'lp':{'lower':lp.lower,'upper':lp.upper},'global':global_record,
                     'wall_s':perf_counter()-start})
    commit('sgr-stage0',{'scope':'VALIDATION_STAGE_0_PARITY_PILOT','historical_test_opened':False,
                         'trajectory_ordinal':0,'rows':rows,'checks':['feature_alignment','native_uniform_parity',
                         'cached_oracle_bank_rescoring','subset_direct_rescoring','scaled_argmin','background_uniform',
                         'triangle_bound','subset_feasibility','global_witness_lower_bound'],
                         'random_seeds_reserved':SEEDS})
