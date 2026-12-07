"""Phase IV paired statistics with explicit trajectory and scene coverage."""
from collections import defaultdict

import numpy as np


def paired_scene_interval(reference, candidate, *, seed, draws=2000):
    """Each mapping is {(scene, track): finite metric or None}."""
    matched = defaultdict(list)
    missing = []
    all_keys = set(reference) | set(candidate)
    for key in sorted(all_keys):
        first, second = reference.get(key), candidate.get(key)
        if first is None or second is None or not (np.isfinite(first) and np.isfinite(second)):
            missing.append(key)
            continue
        matched[key[0]].append(float(second-first))
    if not matched or draws < 1:
        raise ValueError("scene-paired bootstrap requires admissible matched data and draws")
    groups = sorted(matched)
    delta = np.array([np.mean(matched[scene]) for scene in groups])
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(delta), size=(draws, len(delta)))
    return {"difference": float(delta.mean()),
            "ci95": np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist(),
            "scene_differences": {scene: float(value) for scene, value in zip(groups, delta, strict=True)},
            "scenes": len(groups), "pairs": sum(len(x) for x in matched.values()),
            "requested_trajectories": len(all_keys), "missing_trajectories": missing, "seed": seed, "draws": draws}


def stable_fresh_time(trace, threshold):
    streak = 0
    for row in trace:
        error = row.get("so3_degrees")
        streak = streak+1 if row["fresh_output"] and error is not None and error <= threshold else 0
        if streak == 5:
            return row["output_s"]
    return None
