"""Prefix geometry on a common rotation bank and frozen per-frame weights."""
import numpy as np

from pretest import CUMULATIVE_FRAMES


def prefix_preference(loss_rows, errors_deg, *, thresholds, tolerance, indices=CUMULATIVE_FRAMES):
    """Each streamed row is the original weighted Loss on every shared rotation."""
    errors = np.asarray(errors_deg, dtype=np.float64)
    if (errors.ndim != 1 or not np.isfinite(errors).all() or np.any(errors < 0)
            or list(indices) != sorted(set(indices)) or not indices or indices[0] < 0):
        raise ValueError("invalid shared bank or cumulative indices")
    running = np.zeros(len(errors))
    previous_minima = {threshold: set() for threshold in thresholds}
    lost_minima = {threshold: set() for threshold in thresholds}
    output = []

    def measure(row, near, tol):
        optimum = float(row.min())
        ln, lf = float(row[near].min()), float(row[~near].min())
        gap = lf - ln
        order = np.argsort(row, kind="stable")
        return {"near_loss": ln, "far_loss": lf, "gap": gap,
                "preference": "ambiguous" if abs(gap) <= tol else "near" if gap > 0 else "far",
                "best_near_rank": int(np.flatnonzero(near[order])[0]+1),
                "argmin": int(order[0]), "tie_indices": np.flatnonzero(row <= optimum+tol).tolist()}

    for i, observation in enumerate(loss_rows):
        row = np.asarray(observation, dtype=np.float64)
        if row.shape != running.shape or not np.isfinite(row).all():
            raise ValueError("all original observations must score the same candidate rotations")
        running += row
        if i not in indices:
            continue
        estimates = {}
        for threshold in thresholds:
            near = errors <= threshold
            if not near.any() or near.all():
                raise ValueError("shared rotation bank lacks near or far reference")
            current = measure(row, near, tolerance(i, threshold, "current"))
            cumulative = measure(running / (i+1), near, tolerance(i, threshold, "cumulative"))
            current_minima = set(cumulative["tie_indices"])
            departed = previous_minima[threshold] - current_minima
            entered = current_minima - previous_minima[threshold] if output else set()
            lost_minima[threshold].update(departed)
            estimates[str(threshold)] = {
                "current": current, "cumulative": cumulative,
                "entered_cumulative_tie_set": sorted(entered),
                "regained_cumulative_tie_set": sorted(entered & lost_minima[threshold]),
            }
            previous_minima[threshold] = current_minima
        output.append({"frame": i, "observations": i+1, "thresholds": estimates})
    if [item["frame"] for item in output] != list(indices):
        raise ValueError("required causal prefix observations are missing")
    return output
