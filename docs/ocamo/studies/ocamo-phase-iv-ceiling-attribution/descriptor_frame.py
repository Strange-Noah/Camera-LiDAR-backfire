"""One aligned frame of Phase IV descriptor-constrained oracle evaluation."""
import numpy as np

from ceilings import (aggregate_groups, exact_descriptor_groups, geometric_ceiling,
                      grouped_margin, grouped_response_approximation)


def evaluate_descriptor_frame(
    *, feature_losses, candidate_errors_deg, response, signed, held_out_signed,
    oracle_weight, descriptor_inputs, approximate_labels, thresholds, seconds_per_lp,
    tie_tolerance, response_tolerance, response_steps, near_indices, check,
):
    n = len(oracle_weight)
    errors = np.asarray(candidate_errors_deg, dtype=np.float64)
    if (feature_losses.shape != (len(errors), n) or response.shape != (78, n)
            or signed.shape[1] != n or held_out_signed.shape[1] != n):
        raise ValueError("candidate and response arrays do not share feature order")
    counts_by_descriptor, configurations = {}, {"free": np.arange(n)}
    for name in ("X0", "Xphysics", "Xnew"):
        groups = exact_descriptor_groups(descriptor_inputs[name])
        _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        _, first = np.unique(inverse, return_index=True)
        conflict = np.linalg.norm(response - response[:, first[inverse]], axis=0)
        counts_by_descriptor[name] = {"groups": len(counts), "collision_groups": int((counts > 1).sum()),
                                      "collision_features": int(counts[counts > 1].sum()),
                                      "max_response_difference_from_group_representative": float(conflict.max())}
        configurations[name + ":exact"] = groups
        configurations.update({f"{name}:approximate:{label}": labels for label, labels in
                               approximate_labels[name].items()})
    target = response @ oracle_weight
    outputs = {}
    weights = {}
    for name, groups in configurations.items():
        check()
        matrix, inverse, counts = aggregate_groups(response, groups)
        fit = grouped_response_approximation(matrix, counts, target, max_steps=response_steps,
                                             tolerance=response_tolerance, check=check)
        q_weight = fit.pop("weight")[inverse]
        local_rows, _, _ = aggregate_groups(signed, groups)
        check()
        margin = grouped_margin(local_rows, counts, seconds=seconds_per_lp)
        m_weight = margin.weight[inverse]
        weights[name] = {"R": q_weight, "M": m_weight}
        row = {"n_groups": len(counts), "response_qp": fit,
               "local_lp": {"lower": margin.lower, "upper": margin.upper, "solver": margin.solver,
                            "primal_residual": margin.primal_residual},
               "held_out_minimum": {"R": float((held_out_signed @ q_weight).min()),
                                    "M": float((held_out_signed @ m_weight).min())},
               "global_finite_bank": {}}
        for threshold in thresholds:
            check()
            result = geometric_ceiling(feature_losses, errors <= threshold, groups, near_indices[threshold],
                                       tolerance=tie_tolerance, seconds=seconds_per_lp, check=check)
            feature_weight = result.pop("weight")
            weights[name][str(threshold)] = feature_weight
            result["held_out_hard_min"] = float((held_out_signed @ feature_weight).min())
            row["global_finite_bank"][str(threshold)] = result
        outputs[name] = row
    return {"within_frame_collision_summary": counts_by_descriptor, "configurations": outputs}, weights
