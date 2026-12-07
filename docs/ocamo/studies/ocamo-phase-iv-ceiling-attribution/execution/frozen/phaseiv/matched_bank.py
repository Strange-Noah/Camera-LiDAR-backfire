"""Score local outputs and the offline reference on the same frozen frame objective."""
import numpy as np

from ceilings import search_attribution
from phase_iii.geometry import BOUND, rotation_error


def score_matched_bank(
    candidates_rad, feature_losses, weight, local_candidates, evaluator, truth_rad, *, tolerances, check,
):
    rotations = np.asarray(candidates_rad, dtype=np.float64)
    terms = np.asarray(feature_losses, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if (weight.ndim != 1 or rotations.shape != (len(terms), 3) or terms.shape[1:] != weight.shape
            or not np.isfinite(terms).all() or not np.isfinite(weight).all()
            or np.any(weight < 0) or np.any(weight > 4) or abs(weight.sum() - len(weight)) > 1e-5):
        raise ValueError("misaligned candidate matrix or invalid fixed weights")
    index = {tuple(np.round(candidate, 14)): i for i, candidate in enumerate(rotations)}
    if len(index) != len(rotations):
        raise ValueError("candidate bank contains duplicate canonical rotations")
    appended = []
    local_indices = {}
    for method, value in local_candidates.items():
        check()
        candidate = np.asarray(value, dtype=np.float64)
        if candidate.shape != (3,) or not np.isfinite(candidate).all() or np.any(np.abs(candidate) > BOUND):
            raise ValueError("illegal matched optimizer candidate")
        key = tuple(np.round(candidate, 14))
        if key not in index:
            index[key] = len(rotations) + len(appended)
            appended.append(candidate)
        local_indices[method] = index[key]
    if appended:
        additional = np.stack([np.asarray(evaluator(theta), dtype=np.float64) for theta in appended])
        if additional.shape != (len(appended), len(weight)) or not np.isfinite(additional).all():
            raise ValueError("invalid feature Loss for appended optimizer outputs")
        rotations = np.vstack((rotations, appended))
        terms = np.vstack((terms, additional))
    loss = terms @ weight
    errors = np.rad2deg(rotation_error(truth_rad, rotations))
    results = {method: {str(eps): search_attribution(loss, errors, rotations, local_index, eps, tol, len(weight))
                        for eps, tol in tolerances.items()} for method, local_index in local_indices.items()}
    return {"per_method": results, "candidate_errors_deg": errors, "weighted_losses": loss,
            "candidate_rotations_rad": rotations, "new_evaluations": len(appended)}
