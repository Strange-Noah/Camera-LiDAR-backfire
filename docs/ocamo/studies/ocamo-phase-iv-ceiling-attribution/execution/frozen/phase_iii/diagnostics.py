"""Read-only descriptor diagnostics. Subsampling is excluded from formal training."""
from hashlib import sha256

import numpy as np
from scipy.linalg import solve

VARIANTS = {
    "X0": ("X0",), "XS": ("XS",), "XJ": ("XJ",), "XV": ("XV",),
    "XS+XJ": ("XS","XJ"), "XS+XV": ("XS","XV"), "XJ+XV": ("XJ","XV"),
    "Xphysics": ("XS","XJ","XV"), "Xnew": ("X0","XS","XJ","XV"),
}


def feature_order(track_fingerprint, ids):
    return np.argsort([sha256(f"{track_fingerprint}:{i}".encode()).hexdigest() for i in ids], kind="stable")


def descriptors(modules, mode, train_scales):
    parts = []
    for name in VARIANTS[mode]:
        x = np.asarray(modules[name], dtype=np.float64)
        mean, scale = train_scales[name]
        observed = np.isfinite(x)
        parts.append(np.column_stack((np.where(observed, (x - mean) / scale, 0.), ~observed)))
    out = np.concatenate(parts, axis=1)
    expected = {"X0":106, "Xphysics":88, "Xnew":194}.get(mode)
    if expected is not None and out.shape[1] != expected:
        raise ValueError("frozen descriptor width mismatch")
    return out


def ridge(train_x, train_y, test_x):
    center = train_x.mean(0)
    y_mean = train_y.mean(0)
    xc = train_x - center
    gram = xc.T @ xc
    gram.flat[::len(gram)+1] += 1.
    coef = solve(gram, xc.T @ (train_y - y_mean), assume_a="pos")
    return (test_x - center) @ coef + y_mean


def permute(features, grouping, seed=20261127):
    rng = np.random.default_rng(seed)
    result = features.copy()
    for group in np.unique(grouping):
        rows = np.flatnonzero(grouping==group)
        result[rows] = result[rng.permutation(rows)]
    return result


def response_statistics(predicted, true, threshold):
    error = predicted-true
    odd,even = np.split(error,2,axis=1)
    strength = np.linalg.norm(true,axis=1)
    pred_strength = np.linalg.norm(predicted,axis=1)
    nonzero = strength > 0
    pred_effective = pred_strength > threshold
    hits = (nonzero & pred_effective).sum()
    norm_error = np.square(error).mean(axis=1)
    measures = dict(odd_rmse=float(np.sqrt(np.square(odd).mean())), even_rmse=float(np.sqrt(np.square(even).mean())),
        cosine=float(np.divide((predicted*true).sum(1), pred_strength*strength, out=np.zeros(len(true)),
                               where=(pred_strength*strength)>0).mean()),
        sign_accuracy=float((np.sign(predicted[true!=0])==np.sign(true[true!=0])).mean()) if np.any(true!=0) else None,
        precision=float(hits/pred_effective.sum()) if pred_effective.any() else None,
        recall=float(hits/nonzero.sum()) if nonzero.any() else None,
        contribution_weighted_mse=float(np.average(norm_error,weights=strength)) if nonzero.any() else None)
    for frac in (.01,.10):
        order = np.argsort(-strength, kind="stable")[:max(1,int(np.ceil(len(true)*frac)))]
        measures[f"top_{int(100*frac)}_rmse"] = float(np.sqrt(norm_error[order].mean()))
    return measures


def paired_scenes(rows, metric, first, second, seed=20261130):
    """One mean per scene. Every reported pair uses its matched units."""
    scenes = {}
    excluded = 0
    for row in rows:
        if first not in row["methods"] or second not in row["methods"]:
            excluded += 1
            continue
        a,b = row["methods"][first][metric],row["methods"][second][metric]
        if a is None or b is None:
            excluded += 1
            continue
        scenes.setdefault(row["scene"],[]).append(a-b)
    if not scenes:
        raise ValueError("no eligible scene pairs")
    values = np.array([np.mean(scenes[s]) for s in sorted(scenes)])
    sample = np.random.default_rng(seed).integers(len(values),size=(2000,len(values)))
    return dict(mean=float(values.mean()), ci95=np.quantile(values[sample].mean(1),[.025,.975]).tolist(),
                scenes=len(values), matched=sum(map(len,scenes.values())), excluded=excluded, seed=seed)
