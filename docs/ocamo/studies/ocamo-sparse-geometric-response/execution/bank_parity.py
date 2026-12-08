"""Compare two F4 weight vectors on the same immutable finite candidate library."""
import numpy as np
from scipy.spatial.transform import Rotation


def compare(matrix, candidates_rad, gt_rad, feature_ids, archived_ids, old, reconstructed,
            *, near_deg, absolute_tol, relative_tol):
    if not np.array_equal(feature_ids, archived_ids):
        raise ValueError('Candidate bank and weight feature identities differ')
    losses=np.asarray(matrix,dtype=np.float64)
    old,new=np.asarray(old,dtype=np.float64),np.asarray(reconstructed,dtype=np.float64)
    rotations=np.asarray(candidates_rad,dtype=np.float64)
    gt=np.asarray(gt_rad,dtype=np.float64)
    if (old.shape!=new.shape or old.shape!=(len(feature_ids),) or
            losses.shape!=(len(rotations),len(old)) or rotations.shape!=(len(losses),3) or
            gt.shape!=(3,) or len(rotations)==0):
        raise ValueError('Candidate bank and weight dimensions differ')
    if not all(np.isfinite(x).all() for x in (losses,old,new,rotations,gt)):
        raise ValueError('Nonfinite candidate bank')
    error=np.rad2deg((Rotation.from_rotvec(gt).inv()*Rotation.from_rotvec(rotations)).magnitude())
    mask=error<=near_deg
    if near_deg<=0 or absolute_tol<0 or relative_tol<0:
        raise ValueError('Invalid frozen tolerance or threshold')
    # Phase IV uses the nearest-to-GT candidate as the relative reference,
    # and multiplies the absolute coefficient by the full feature mass.
    left,right=losses@old,losses@new
    anchor=int(np.argmin(error))
    common_tolerance=absolute_tol*len(old)+relative_tol*abs(float(left[anchor]))
    feature_loss_max=float(np.max(np.abs(losses)))
    if feature_loss_max>10+64*np.finfo(float).eps:
        raise ValueError('Per-feature Loss exceeds the ten-neighbor bound')
    l1=float(np.sum(np.abs(new-old)))
    bound=10*l1
    changes=np.abs(left-right)
    roundoff=64*np.finfo(float).eps*max(1.,float(np.max(np.abs(losses)@np.abs(old)+np.abs(losses)@np.abs(new))))
    if float(changes.max())>bound+roundoff:
        raise ValueError('Candidate rescoring violates the weight perturbation bound')

    def summarize(scores):
        best=int(np.argmin(scores))
        near=np.flatnonzero(mask)
        far=np.flatnonzero(~mask)
        minimum=float(scores[best])
        slack=common_tolerance
        tied=np.flatnonzero(scores<=minimum+slack)
        imin=lambda ids: int(ids[np.argmin(scores[ids])]) if len(ids) else None
        a,b=imin(near),imin(far)
        gap=float(scores[b]-scores[a]) if a is not None and b is not None else None
        return {'best_candidate':best,'best_error_deg':float(error[best]),'best_near_candidate':a,
                'best_far_candidate':b,'far_minus_near_loss':gap,'tie_tolerance':slack,
                'tie_candidate_indices':tied.tolist(),'tie_worst_error_deg':float(max(error[tied])),
                'preference': ('NO_NEAR_CANDIDATES' if a is None else 'NO_FAR_CANDIDATES' if b is None
                               else 'FLAT' if np.ptp(scores)<=slack else 'AMBIGUOUS' if abs(gap)<=slack
                               else 'NEAR' if gap>0 else 'FAR')}
    previous,current=summarize(left),summarize(right)
    return {'candidates':len(rotations),'near_threshold_deg':near_deg,
            'max_candidate_loss_difference':float(changes.max()),
            'common_tolerance':common_tolerance,'tolerance_anchor_candidate':anchor,
            'weight_l1_difference':l1,'candidate_loss_perturbation_bound':bound,
            'same_best_candidate':previous['best_candidate']==current['best_candidate'],
            'same_near_far_preference':previous['preference']==current['preference'],
            'same_tie_set':previous['tie_candidate_indices']==current['tie_candidate_indices'],
            'archived':previous,'reconstructed':current}
