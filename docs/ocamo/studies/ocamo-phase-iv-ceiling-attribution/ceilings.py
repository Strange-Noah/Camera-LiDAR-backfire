"""Phase IV finite-bank and within-frame descriptor diagnostics."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

THRESHOLDS = (0.5, 1.0, 2.0)


def search_attribution(loss, errors_deg, candidates_rad, local_index, epsilon, tolerance, features):
    """Use a common bank, including the local candidate, on one frozen objective."""
    loss = np.asarray(loss, dtype=np.float64)
    error = np.asarray(errors_deg, dtype=np.float64)
    if (loss.ndim != 1 or error.shape != loss.shape or not np.isfinite(loss).all()
            or not np.isfinite(error).all() or np.any(error < 0)
            or not 0 <= local_index < len(loss) or features <= 0 or epsilon <= 0 or tolerance < 0):
        raise ValueError("invalid finite search bank")
    from scipy.spatial.transform import Rotation

    rotations = Rotation.from_rotvec(np.asarray(candidates_rad, dtype=np.float64))
    if len(rotations) != len(loss):
        raise ValueError("candidate rotations and scores must align")
    near = error <= epsilon
    if not near.any() or near.all():
        raise ValueError("near and far reference sets are both required")
    best = int(loss.argmin())
    near_loss, far_loss = float(loss[near].min()), float(loss[~near].min())
    gap = far_loss - near_loss
    flat = bool(np.ptp(loss) <= tolerance)
    uncertain = flat or abs(gap) <= tolerance
    preference = "flat" if flat else "ambiguous" if uncertain else "near" if gap > 0 else "far"
    local_near, best_near = bool(near[local_index]), bool(near[best])
    rescue = not local_near and best_near
    harm = local_near and not best_near
    kind = "S4" if uncertain else "S0" if local_near and best_near else "S1" if rescue else "S2" if harm else "S3"
    return {
        "preference": preference, "classification": kind, "uncertain": uncertain,
        "rescue_raw": rescue, "harm_raw": harm, "best_index": best, "local_index": int(local_index),
        "near_loss": near_loss, "far_loss": far_loss, "gap": gap, "gap_per_feature": gap / features,
        "competitive_far": int(np.count_nonzero(loss[~near] <= near_loss + tolerance)),
        "worst_tie_error_deg": float(error[loss <= loss[best] + tolerance].max()),
        "A_deg": float(np.rad2deg((rotations[local_index].inv() * rotations[best]).magnitude())),
        "B_deg": float(error[best]), "C_deg": float(error[local_index]), "G": float(loss[local_index] - loss[best]),
    }


def exact_descriptor_groups(inputs):
    """Canonical float32 row equality within one frame, with signed zeros equal."""
    value = np.array(inputs, dtype=np.float32, copy=True, order="C")
    if value.ndim != 2 or value.size == 0 or not np.isfinite(value).all():
        raise ValueError("expected effective, finite float32 model input")
    value[value == 0] = 0
    return np.unique(value, axis=0, return_inverse=True)[1].reshape(-1)


def aggregate_groups(rows, groups):
    rows = np.asarray(rows, dtype=np.float64)
    groups = np.asarray(groups)
    if (rows.ndim != 2 or not rows.size or not np.isfinite(rows).all()
            or groups.shape != (rows.shape[1],) or not np.issubdtype(groups.dtype, np.integer)):
        raise ValueError("group IDs and feature columns must align")
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    compressed = np.stack([np.bincount(inverse, weights=row, minlength=len(counts)) for row in rows])
    return compressed, inverse, counts


@dataclass(frozen=True)
class MarginWitness:
    lower: float
    upper: float
    primal_residual: float
    weight: np.ndarray
    dual_mixture: np.ndarray
    solver: str


def grouped_margin(response, counts, *, seconds=None):
    """Bound max_v min_j response[j] @ v with tied capped weights.

    Any feasible primal gives a lower bound, and any simplex mixture of rows
    gives an upper bound from the exact capped mass support problem.
    """
    response = np.asarray(response, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if (response.ndim != 2 or not response.size or counts.shape != (response.shape[1],)
            or not np.isfinite(response).all() or not np.isfinite(counts).all() or np.any(counts <= 0)
            or (seconds is not None and seconds <= 0)):
        raise ValueError("invalid grouped margin system")
    n = counts.sum()
    fit = linprog(
        np.r_[np.zeros(len(counts)), -1.0],
        A_ub=np.column_stack((-response, np.ones(len(response)))), b_ub=np.zeros(len(response)),
        A_eq=[np.r_[counts, 0.0]], b_eq=[n],
        bounds=[(0, 4)] * len(counts) + [(None, None)], method="highs",
        options={} if seconds is None else {"time_limit": seconds},
    )
    weight = np.ones(len(counts))
    mixture = np.full(len(response), 1.0 / len(response))
    if fit.success:
        candidate = np.clip(fit.x[:-1], 0, 4)
        mass_error = n - counts @ candidate
        remaining = (4 - candidate) if mass_error >= 0 else candidate
        if abs(mass_error) > 0:
            candidate += remaining * (mass_error / (counts @ remaining))
        weight = candidate
        dual = np.maximum(0, -fit.ineqlin.marginals)
        if dual.sum() > 0:
            mixture = dual / dual.sum()
    dual_row = mixture @ response
    dual_vertex = capped_support(dual_row, counts)
    residual = max(abs(counts @ weight - n), -weight.min(), weight.max() - 4, 0)
    return MarginWitness(float((response @ weight).min()), float(dual_row @ dual_vertex),
                         float(residual), weight, mixture, fit.message)


def capped_support(score, counts):
    order = np.argsort(-score / counts, kind="stable")
    capacity = 4 * counts[order]
    used = np.minimum(capacity, np.maximum(0, counts.sum() - np.r_[0, np.cumsum(capacity[:-1])]))
    weight = np.zeros(len(counts))
    weight[order] = used / counts[order]
    return weight


def grouped_response_approximation(matrix, counts, target, *, max_steps, tolerance, check):
    """Solve the convex response QP without an N × N Gram matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (matrix.ndim != 2 or not matrix.size or target.shape != (len(matrix),)
            or counts.shape != (matrix.shape[1],) or not np.isfinite(matrix).all()
            or not np.isfinite(target).all() or not np.isfinite(counts).all()
            or np.any(counts <= 0) or max_steps < 0 or tolerance < 0):
        raise ValueError("invalid grouped response system")
    weight = np.ones(len(counts))
    for step in range(max_steps + 1):
        check()
        residual = matrix @ weight - target
        loss = float(np.mean(residual ** 2))
        gradient = (2.0 / len(matrix)) * (residual @ matrix)
        direction = capped_support(-gradient, counts) - weight
        gap = max(0.0, float(-gradient @ direction))
        if gap <= tolerance or step == max_steps:
            return {"weight": weight, "lower": max(0.0, loss - gap), "upper": loss,
                    "gap": gap, "steps": step, "achieved_tolerance": gap <= tolerance,
                    "primal_residual": float(max(abs(counts @ weight - counts.sum()),
                                                 -weight.min(), weight.max() - 4, 0))}
        response_step = matrix @ direction
        curvature = float(np.mean(response_step ** 2))
        fraction = min(1.0, gap / (2 * curvature)) if curvature > 0 else 1.0
        weight += fraction * direction


def geometric_upper_bound(feature_losses, near_mask, groups, *, seconds=None):
    """Relax near-candidate consistency via featurewise min of near-row losses."""
    losses = np.asarray(feature_losses, dtype=np.float64)
    near = np.asarray(near_mask, dtype=bool)
    if losses.ndim != 2 or near.shape != (len(losses),) or not near.any() or near.all():
        raise ValueError("near and far candidates required for geometric ceiling")
    rows, _, counts = aggregate_groups(losses[~near] - losses[near].min(axis=0), groups)
    return grouped_margin(rows, counts, seconds=seconds).upper


def geometric_ceiling(feature_losses, near_mask, groups, representative_indices, *, tolerance, seconds, check):
    """Use bounded witness solves and a featurewise relaxed upper certificate."""
    losses = np.asarray(feature_losses, dtype=np.float64)
    near = np.asarray(near_mask, dtype=bool)
    if losses.ndim != 2 or near.shape != (len(losses),) or not near.any() or near.all():
        raise ValueError("near and far candidates required for geometric ceiling")
    if not len(representative_indices) or tolerance < 0:
        raise ValueError("predeclared near witness indices and tolerance required")
    check()
    upper = geometric_upper_bound(losses, near, groups, seconds=seconds)
    witnesses = {}
    for index in representative_indices:
        check()
        if not 0 <= index < len(losses) or not near[index]:
            raise ValueError("witness must use an admitted near candidate")
        rows, inverse, counts = aggregate_groups(losses[~near] - losses[index], groups)
        fit = grouped_margin(rows, counts, seconds=seconds)
        witnesses[index] = fit, fit.weight[inverse]
        if fit.lower > tolerance or upper <= tolerance:
            break
    best = max(witnesses, key=lambda index: witnesses[index][0].lower)
    fit, feature_weight = witnesses[best]
    if fit.lower > upper + tolerance:
        raise ArithmeticError("geometric certificate bounds disagree")
    status = "FEASIBLE" if fit.lower > tolerance else "RULED_OUT" if upper <= tolerance else "UNRESOLVED"
    return {"status": status, "lower": fit.lower, "upper": max(upper, fit.lower),
            "near_candidate": best, "weight": feature_weight, "primal_residual": fit.primal_residual,
            "evaluated_indices": list(witnesses), "solver": fit.solver}


def unordered_input_identity(inputs):
    """Index genuinely identical unordered frame inputs, including multiplicity."""
    import hashlib

    value = np.array(inputs, dtype="<f4", copy=True, order="C")
    if value.ndim != 2 or not value.size or not np.isfinite(value).all():
        raise ValueError("effective model input must be a finite matrix")
    value[value == 0] = 0
    unique, counts = np.unique(value, axis=0, return_counts=True)
    sha = hashlib.sha256()
    sha.update(np.asarray(value.shape, dtype="<i8").tobytes())
    sha.update(unique.tobytes())
    sha.update(counts.astype("<i8").tobytes())
    return sha.hexdigest(), unique, counts


def equivalent_input_sets(left, right):
    _, left_values, left_counts = unordered_input_identity(left)
    _, right_values, right_counts = unordered_input_identity(right)
    return np.array_equal(left_values, right_values) and np.array_equal(left_counts, right_counts)
