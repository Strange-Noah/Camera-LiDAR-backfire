"""Score a common empirical bank with frozen geometry and exact feature ordering."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def bank_metrics(archive, track, metadata, core, counts, weight_sets):
    geometry, truth = archive.geometry(track, metadata)
    offsets = np.r_[0, np.cumsum(counts)]
    if len(counts) != 40 or any(len(w) != offsets[-1] for w in weight_sets.values()):
        raise ValueError("bank weight arrays must match the frozen track")
    truth_rotation = Rotation.from_rotvec(truth)
    bank = None
    for index, (pose, intrinsic, size, _) in enumerate(geometry):
        packet = archive.packet(track, index, keys=(
            "xyz", "feature_id", "image_edge_xy", "candidate_bank_rad"))
        if len(packet["feature_id"]) != counts[index]:
            raise ValueError("bank feature count mismatch")
        candidates = packet["candidate_bank_rad"]
        if bank is None:
            bank = candidates
            transformed = truth_rotation * Rotation.from_rotvec(bank)
            native = transformed.as_rotvec()
            legal = np.max(np.abs(native), axis=1) <= np.deg2rad(18)
            if not legal.any():
                raise ValueError("no feasible archived candidates")
            scores = np.zeros((sum(legal), len(weight_sets)))
        else:
            np.testing.assert_array_equal(bank, candidates)
        tree = cKDTree(packet["image_edge_xy"])
        weight_matrix = np.column_stack([w[offsets[index]:offsets[index + 1]]
                                         for w in weight_sets.values()])
        for j, theta in enumerate(native[legal]):
            points = core.camera_points(packet["xyz"], pose, theta)
            pixels, visible = core.project(points, intrinsic, *size)
            distances, _ = tree.query(pixels[visible], k=10)
            terms = -np.exp(-distances**2 / 162).sum(axis=1)
            scores[j] += terms @ weight_matrix[visible]
    report = {}
    ids = np.flatnonzero(legal)
    for j, name in enumerate(weight_sets):
        best = int(np.argmin(scores[:, j]))
        original = ids[best]
        distance = (truth_rotation.inv() * Rotation.from_rotvec(native[original])).magnitude()
        report[name] = {"index": int(original), "value": float(scores[best, j] / 40),
                        "candidates": int(len(ids)), "so3_degrees": float(np.rad2deg(distance)),
                        "physical_frame_evaluations": 40 * len(ids)}
    return report
