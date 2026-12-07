"""Benchmark the immutable hashed descriptor samples from Train and Validation."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from phase_ii.common import population
from phase_iii.diagnostics import VARIANTS, descriptors, response_statistics
from phase_iii.execution import atomic_json, digest

from approximate_groups import apply_tree, fit_tree
from response_neighbors import module_balanced, response_neighbors


def samples(root, split, *, track_ordinals):
    partition = population(split)
    output = defaultdict(list)
    identities = []
    files = []
    for ordinal in track_ordinals:
        path = root / split / f"{ordinal:03}.npz"
        with np.load(path, allow_pickle=False) as data:
            for key in ("X0", "XS", "XJ", "XV", "truth", "frame"):
                output[key].extend(data[key])
            track = partition[ordinal]
            identities.extend((track.scene, split, ordinal, i) for i in range(len(data["frame"])))
        files.append({"split": split, "ordinal": ordinal, "sha256": digest(path)})
    return {k: np.asarray(v) for k, v in output.items()}, identities, files


def representatives(split, maximum):
    scene_indices = {}
    for i, track in enumerate(population(split)):
        scene_indices.setdefault(track.scene, i)
    return tuple(scene_indices[k] for k in sorted(scene_indices)[:maximum])


def profile(root, normalization, output, *, max_train_scenes=14, max_validation_scenes=4, cap=256):
    started = monotonic()
    fit, fit_ids, manifest = samples(root, "train", track_ordinals=representatives("train", max_train_scenes))
    validation, val_ids, other = samples(root, "validation",
                                        track_ordinals=representatives("validation", max_validation_scenes))
    fit_scenes = {scene[0] for scene in fit_ids}
    val_scenes = {scene[0] for scene in val_ids}
    if fit_scenes & val_scenes:
        raise ValueError("Train and Validation scenes are not disjoint")
    norms = {key: tuple(np.asarray(part) for part in value) for key, value in
             json.loads(normalization.read_bytes()).items()}
    # A bounded deterministic benchmark subset, identical for each descriptor.
    indices = np.linspace(0, len(val_ids)-1, min(cap, len(val_ids)), dtype=int)
    result = {}
    for name in ("X0", "Xphysics", "Xnew"):
        tick = monotonic()
        modules = VARIANTS[name]
        widths = [2 * fit[module].shape[1] for module in modules]
        train = module_balanced(descriptors(fit, name, norms), widths)
        query = module_balanced(descriptors(validation, name, norms)[indices], widths)
        train_masks = np.column_stack([~np.isfinite(fit[m]) for m in modules])
        query_masks = np.column_stack([~np.isfinite(validation[m][indices]) for m in modules])
        start = monotonic()
        groups = fit_tree(train, depth=8, min_population=8)
        group_counts = {k: np.unique(v).size for k, v in apply_tree(query, groups, levels=(2, 4, 6, 8)).items()}
        groups_s = monotonic() - start
        start = monotonic()
        estimate = response_neighbors(train, fit["truth"], query, train_identity=fit_ids,
                                      query_identity=[val_ids[i] for i in indices],
                                      train_missing=train_masks, query_missing=query_masks)
        elapsed = monotonic()-start
        results = {}
        for k, measure in estimate.items():
            present = measure["covered"]
            row = {"covered": int(present.sum()), "requests": len(indices)}
            if present.any():
                row["neighbor_radius_p50_p95"] = np.quantile(measure["neighbor_radius"][present], [.5,.95]).tolist()
                row["signed_conflict_rate"] = float(measure["signed_conflict_rate"][present].mean())
                row["variance_proxy_mean"] = float(measure["conditional_variance_proxy"][present].mean())
                row["prediction_metrics"] = response_statistics(measure["mean"][present],
                                                                 validation["truth"][indices][present], 1e-8)
            results[str(k)] = row
        result[name] = {"neighbor_s": elapsed, "approximate_group_counts": group_counts,
                        "approximate_group_s": groups_s, "neighbors": results, "total_s": monotonic()-tick}
    atomic_json(output, {"status": "DEVELOPMENT_BENCHMARK", "historical_test_used": False,
                         "train_rows": len(fit_ids), "validation_subset_rows": len(indices),
                         "train_scenes": len(fit_scenes), "validation_scenes": len(val_scenes),
                         "input_files": manifest + other, "normalization_sha256": digest(normalization),
                         "results": result, "wall_s": monotonic()-started})


if __name__ == "__main__":
    profile(*(Path(arg) for arg in sys.argv[1:4]))
