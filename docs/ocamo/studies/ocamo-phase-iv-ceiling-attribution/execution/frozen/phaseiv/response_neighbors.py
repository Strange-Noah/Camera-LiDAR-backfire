"""Train-only neighboring response estimates and missingness-aware coverage."""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree


def module_balanced(inputs, module_widths):
    """Inputs contain already standardized values and their frozen missing encodings."""
    values = np.asarray(inputs, dtype=np.float32)
    if (values.ndim != 2 or sum(module_widths) != values.shape[1]
            or any(width < 1 for width in module_widths) or not np.isfinite(values).all()):
        raise ValueError("module widths must cover all finite effective input columns")
    factors = np.repeat(np.sqrt(module_widths), module_widths)
    return values / factors


def response_neighbors(
    train,
    responses,
    query,
    *,
    train_identity,
    query_identity,
    train_missing,
    query_missing,
    counts=(8, 32, 128),
):
    """Estimate only from the supplied disjoint Train sample, stratified by mask."""
    train, responses, query = (np.asarray(x, dtype=np.float64) for x in (train, responses, query))
    train_missing = np.asarray(train_missing, dtype=bool)
    query_missing = np.asarray(query_missing, dtype=bool)
    if (train.ndim != 2 or query.ndim != 2 or query.shape[1] != train.shape[1]
            or responses.shape != (len(train), 78) or train_missing.ndim != 2 or query_missing.ndim != 2
            or train_missing.shape[0] != len(train) or query_missing.shape[0] != len(query)
            or train_missing.shape[1] != query_missing.shape[1]
            or len(train_identity) != len(train) or len(query_identity) != len(query)
            or not all(np.isfinite(x).all() for x in (train, responses, query))
            or set(train_identity) & set(query_identity)
            or not counts or min(counts) <= 0):
        raise ValueError("descriptor, missing masks and disjoint identity populations must align")
    train_by_mask = defaultdict(list)
    query_by_mask = defaultdict(list)
    for i, row in enumerate(np.packbits(train_missing, axis=1)):
        train_by_mask[row.tobytes()].append(i)
    for i, row in enumerate(np.packbits(query_missing, axis=1)):
        query_by_mask[row.tobytes()].append(i)
    max_k = max(counts)
    output = {k: {"mean": np.full((len(query), 78), np.nan),
                  "conditional_variance_proxy": np.full(len(query), np.nan),
                  "neighbor_radius": np.full(len(query), np.nan),
                  "nearest_distance": np.full(len(query), np.nan),
                  "signed_conflict_rate": np.full(len(query), np.nan),
                  "covered": np.zeros(len(query), dtype=bool)} for k in counts}
    for mask, queries in query_by_mask.items():
        indices = np.asarray(train_by_mask.get(mask, []), dtype=int)
        available = min(len(indices), max_k)
        if not available:
            continue
        tree = cKDTree(train[indices])
        for start in range(0, len(queries), 128):
            chunk = np.asarray(queries[start:start+128])
            distances, neighbors = tree.query(query[chunk], k=list(range(1, available+1)), workers=1)
            nearest_responses = responses[indices[neighbors]]
            for k, result in output.items():
                if k > available:
                    continue
                sample = nearest_responses[:, :k]
                means = sample.mean(axis=1)
                variance = np.mean(np.sum((sample-means[:, None, :])**2, axis=2), axis=1)
                mixed = (sample.min(axis=1) < 0) & (sample.max(axis=1) > 0)
                result["mean"][chunk] = means
                result["conditional_variance_proxy"][chunk] = variance
                result["neighbor_radius"][chunk] = distances[:, k-1]
                result["nearest_distance"][chunk] = distances[:, 0]
                result["signed_conflict_rate"][chunk] = mixed.mean(axis=1)
                result["covered"][chunk] = True
    return output
