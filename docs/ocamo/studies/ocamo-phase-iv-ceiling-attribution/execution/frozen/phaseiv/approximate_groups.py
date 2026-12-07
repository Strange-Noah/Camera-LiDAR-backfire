"""Nested, Train-only descriptor grouping for conditional oracle diagnostics."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    coordinate: int
    threshold: float


def fit_tree(train_rows, *, depth, min_population):
    """Split an occupied cell by its largest Train-variance descriptor coordinate."""
    rows = np.asarray(train_rows, dtype=np.float64)
    if (rows.ndim != 2 or not rows.size or not np.isfinite(rows).all()
            or depth < 1 or min_population < 1):
        raise ValueError("invalid Train descriptor tree")
    tree = {}
    pending = [(1, 0, rows)]
    while pending:
        cell, level, block = pending.pop()
        if level == depth or len(block) < 2 * min_population:
            continue
        order = np.argsort(-np.var(block, axis=0), kind="stable")
        for coordinate in order:
            values = block[:, coordinate]
            threshold = float(np.median(values))
            near = values <= threshold
            if near.sum() < min_population or (~near).sum() < min_population:
                continue
            tree[cell] = Split(int(coordinate), threshold)
            pending.extend(((2 * cell, level+1, block[near]), (2 * cell+1, level+1, block[~near])))
            break
    return tree


def apply_tree(rows, tree, *, levels):
    """Return nested group labels at the requested depths, separately per frame."""
    rows = np.asarray(rows, dtype=np.float64)
    levels = tuple(levels)
    if (rows.ndim != 2 or not rows.size or not np.isfinite(rows).all() or not levels
            or min(levels) < 0 or max(levels) >= 62):
        raise ValueError("invalid group application")
    result = {}
    group = np.ones(len(rows), dtype=np.int64)
    for level in range(max(levels) + 1):
        if level in levels:
            result[level] = group.copy()
        if level == max(levels):
            break
        for current in np.unique(group):
            split = tree.get(int(current))
            if split is None:
                continue
            assigned = group == current
            group[assigned] = 2 * current + (rows[assigned, split.coordinate] > split.threshold)
    return result
