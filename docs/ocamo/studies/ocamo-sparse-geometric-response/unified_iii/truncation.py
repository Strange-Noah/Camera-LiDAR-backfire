"""SGR E3-T comparisons use the original archived weights, without solving F4."""
from math import ceil
from hashlib import sha256
import numpy as np
from sgr_pilot import order,SEEDS

RATIOS=(.01,.05,.10,.20,.50,1.)

def ranked_conditions(ids,q,weights,gt_loss):
    strength=np.linalg.norm(q,axis=1)
    return {**{name:order(ids,score) for name,score in {
        'T1':strength,'T2':weights*strength,'T3':abs(weights-1)*strength,
        'T4':weights,'T5':weights*abs(gt_loss)}.items()},
        **{f'T6-{seed}':order(ids,np.zeros(len(ids)),seed) for seed in SEEDS}}

def project(scores):
    # Frozen Phase II project() for a single block.
    scores=np.asarray(scores,dtype=np.float64)
    centered=scores-scores.max()
    low,high=centered.min()-4,centered.max()
    for _ in range(64):
        mid=low+(high-low)/2
        if np.clip(centered-mid,0,4).sum()>len(scores): low=mid
        else: high=mid
    w=np.clip(centered-(low+high)/2,0,4)
    assert abs(w.sum()-len(w))<=1e-8*len(w)
    return w

def variants(raw,n):
    mass=float(raw.sum())
    yield 'raw',raw
    if mass<=0:
        return
    small=raw*(len(raw)/mass)
    yield 'mass_m',small
    yield 'mass_n',raw*(n/mass)
    yield 'projected',project(small)

def signed_metrics(raw,n,tolerance):
    change=raw/n
    correct=change>tolerance
    wrong=change<-tolerance
    return {'correct':int(correct.sum()),'wrong':int(wrong.sum()),'unresolved':int((~(correct|wrong)).sum()),
            'total':len(change)}

def weight_domain(values, target_mass, tolerance_per_feature=2e-7):
    """Test the specified sum and cap, independent of any F4 geometry."""
    values = np.asarray(values, dtype=np.float64)
    mass_residual = float(values.sum() - target_mass)
    lower_excess = max(0., -float(values.min(initial=0.)))
    upper_excess = max(0., float(values.max(initial=0.)) - 4.)
    mass_tolerance = tolerance_per_feature * target_mass
    return {'target_mass': target_mass, 'signed_mass_residual': mass_residual,
            'mass_tolerance': mass_tolerance, 'bound_tolerance': tolerance_per_feature,
            'lower_excess': lower_excess, 'upper_excess': upper_excess,
            'feasible': abs(mass_residual) <= mass_tolerance
            and max(lower_excess, upper_excess) <= tolerance_per_feature}


def margin_certificate(full,kept,a,c,radius):
    old_a=a.T@full; old_c=c.T@full
    cut_a=a.T@kept; cut_c=c.T@kept
    d_a=old_a-cut_a; d_c=old_c-cut_c
    old_m=old_c-2*abs(old_a)/radius
    actual=cut_c-2*abs(cut_a)/radius
    lower=old_m-d_c-2*abs(d_a)/radius
    conservative=old_m-abs(d_c)-2*abs(d_a)/radius
    assert np.all(actual>=lower-1e-8*np.maximum(1,abs(old_m)+abs(d_c)+2*abs(d_a)/radius))
    return {'old_a':old_a,'old_c':old_c,'margin':actual,'old_margin':old_m,'lower':lower,'abs_lower':conservative}

def bank_scores(matrix,err,full_scores,local_scores,tolerance, *, raw, deleted_scores=None):
    index=int(np.argmin(local_scores))
    result={'winner':index,'error_deg':float(err[index]),'flat':bool(np.ptp(local_scores)<=tolerance),
            'tie_worst_deg':float(err[local_scores<=local_scores[index]+tolerance].max()),
            'score_sha256':sha256(np.asarray(local_scores,dtype='<f8').tobytes()).hexdigest(),
            'thresholds':{}}
    deleted=None
    if raw:
        if deleted_scores is None:
            raise ValueError('Raw truncation requires independently scored deleted features')
        deleted=np.asarray(deleted_scores,dtype=float)
        np.testing.assert_allclose(full_scores,local_scores+deleted,rtol=1e-10,atol=1e-8)
        result['decomposition_max_absolute_error']=float(np.max(abs(full_scores-local_scores-deleted)))
    for epsilon in (.5,1.,2.):
        near=err<=epsilon
        if not near.any() or near.all(): continue
        a=float(local_scores[near].min()); b=float(local_scores[~near].min())
        diff=b-a
        cell={'near_loss':a,'far_loss':b,'gap':diff,
              'far_competitors':int(np.sum(local_scores[~near]<=a+tolerance)),
              'preference':'near' if diff>tolerance else 'far' if diff< -tolerance else 'ambiguous'}
        if raw:
            base=float(full_scores[~near].min()-full_scores[near].min())
            tight=base-float(deleted[~near].max())+float(deleted[near].min())
            loose=base-float(np.ptp(deleted))
            assert diff>=tight-1e-8*max(1.,abs(base),abs(tight))
            cell.update(full_gap=base,deletion_lower=tight,oscillation_lower=loose,
                        positive_certified=tight>tolerance)
        result['thresholds'][str(epsilon)]=cell
    return result
