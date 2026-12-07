"""Track metrics, empirical banks, and scene paired uncertainty."""
import numpy as np

from .responses import windows


def _frame_responses(response, weights):
    starts=np.r_[0,np.cumsum(response.counts)]
    return np.stack([np.stack((weights[i:j] @ response.odd[i:j],
                               weights[i:j] @ response.even[i:j]))
                     for i,j in zip(starts[:-1],starts[1:])])


def _window_response(response, frames, i, j):
    a,c=frames[i:j].sum(axis=0)/response.counts[i:j].sum()
    return (np.r_[a/response.scale_a,c/response.scale_c],
            np.r_[(c+2*a/response.radii)/response.scale_c,
                  (c-2*a/response.radii)/response.scale_c])


def evaluate(response, teacher, weight, tolerance, directions=None, candidate_terms=None, angles=None):
    if (tolerance["absolute"] if isinstance(tolerance,dict) else tolerance) <= 0:
        raise ValueError("signed numerical tolerance must be positive")
    rows = {}
    weights_by_frame = _frame_responses(response, weight)
    teacher_by_frame = _frame_responses(response, teacher)
    frame_errors = []
    for schedule in ("T1", "T5", "T10", "T20", "T40"):
        summaries = []
        for i, j, _ in windows(schedule):
            q, z = _window_response(response, weights_by_frame, i, j)
            oracle_q, oracle_z = _window_response(response, teacher_by_frame, i, j)
            radius2 = np.tile(response.radii**2 * response.scale_c / 2, 2)
            signed = z * radius2
            numerical_tolerance = response.selection_tolerance(weight, i, j, tolerance)
            # Use the historical order of operations for comparisons close to a decision surface.
            slack=1e-12*(1+np.abs(signed)+numerical_tolerance)
            if (np.any(np.abs(np.abs(signed)-numerical_tolerance)<=slack)
                or abs(min(oracle_z)-min(z)-1e-8)<=1e-12
                or np.any((np.abs(q[len(q)//2:])<=1e-14) & np.any(weights_by_frame[i:j,1]!=0.,axis=0))):
                q,z=response.evaluate(weight,i,j)
                oracle_q,oracle_z=response.evaluate(teacher,i,j)
                signed=z*radius2
            if schedule=="T1":
                frame_errors.append(q-oracle_q)
            curvature = q[len(q)//2:] * response.scale_c
            observed = dict(correct=float(np.mean(signed > numerical_tolerance)),
                            wrong=float(np.mean(signed < -numerical_tolerance)),
                            unresolved=float(np.mean(abs(signed) <= numerical_tolerance)),
                            minimum=float(min(z)), low=float(np.quantile(z, .05)), mean=float(np.mean(z)),
                            margin=z.tolist(), curvature_positive=float(np.mean(curvature > 0)),
                            curvature_negative=float(np.mean(curvature < 0)),
                            curvature_mean_abs=float(np.mean(abs(curvature))),
                            response_error=float(np.mean((q-oracle_q)**2)),
                            odd_error=float(np.mean((q[:len(q)//2]-oracle_q[:len(q)//2])**2)),
                            even_error=float(np.mean((q[len(q)//2:]-oracle_q[len(q)//2:])**2)),
                            constraint_violation=float(max(0., min(oracle_z)-min(z))))
            if directions is not None:
                a, b, c = np.asarray(directions).T
                design = np.column_stack((a*a, 2*a*b, 2*a*c, b*b, 2*b*c, c*c))
                h = np.linalg.lstsq(design, curvature, rcond=None)[0]
                observed["fitted_curvature_spectrum"] = np.linalg.eigvalsh([[h[0],h[1],h[2]],[h[1],h[3],h[4]],[h[2],h[4],h[5]]]).tolist()
            summaries.append(observed)
        rows[schedule] = {k: float(np.mean([x[k] for x in summaries])) for k in summaries[0] if np.isscalar(summaries[0][k])}
        rows[schedule]["constraint_violation_rate"] = float(np.mean([x["constraint_violation"] > 1e-8 for x in summaries]))
        rows[schedule]["windows"] = summaries
    sensitivity = np.linalg.norm(np.column_stack((response.odd, response.even)), axis=1)
    active = sensitivity > 0
    high = active & (sensitivity >= np.quantile(sensitivity[active], .9)) if active.any() else active
    rows["weight_mae"] = float(np.mean(abs(weight-teacher)))
    rows["no_response_weight_fraction"] = float(weight[~active].sum()/weight.sum())
    rows["high_sensitivity_error_contribution"] = float(np.linalg.norm((weight[high]-teacher[high]) @ response.odd[high]))
    frame_errors = np.stack(frame_errors)
    frame_norm_sum = np.sum(np.linalg.norm(frame_errors, axis=1) * response.counts)
    rows["response_cancellation_fraction"] = float(1-np.linalg.norm(frame_errors.T@response.counts)/frame_norm_sum) if frame_norm_sum else 0.
    if candidate_terms is not None:
        losses = np.asarray(candidate_terms) @ weight
        idx = int(np.argmin(losses))
        rows["bank_best"] = dict(index=idx, value=float(losses[idx]), so3_degrees=float(angles[idx]))
    return rows


def paired_scenes(first, second, metric, repeats=2000, seed=20261130):
    if set(first.keys()) != set(second.keys()):
        raise ValueError("paired scene sets differ")
    scenes = sorted(first)
    if not scenes:
        raise ValueError("no paired scenes")
    values = np.array([np.mean([metric(x)-metric(y) for x,y in zip(first[s], second[s], strict=True)]) for s in scenes])
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(repeats, len(values)))].mean(1)
    return dict(mean=float(values.mean()), ci95=np.quantile(means, [.025,.975]).tolist(),
                scenes=len(scenes), repeats=repeats, seed=seed)
