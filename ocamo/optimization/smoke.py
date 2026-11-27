"""Run synthetic checks and optionally replay one frozen feature trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

from ocamo.full_method.core import PaperTracker, loss
from .evaluation import Candidate, empirical_reference, two_curves
from .objective import FeatureWeights, FrameObjective, PrefixObjective
from .online import OnlineRun, SGDSchaul


def verify(frames):
    original = OnlineRun(SGDSchaul())
    uniform = OnlineRun(SGDSchaul())
    oracle = OnlineRun(SGDSchaul())
    direct = PaperTracker()
    theta = (0., 0., 0.)
    oracle_values = []
    uniform_difference = 0.
    for kwargs, weights, archive in frames:
        ids = kwargs["ids"]
        unweighted = FrameObjective(**kwargs)
        uniform_weighted = FrameObjective(
            **kwargs, weights=FeatureWeights("conditional", ids, (1.,) * len(ids)))
        weighted = FrameObjective(**kwargs, weights=weights, archived_responses=archive)

        def baseline(candidate):
            return loss(kwargs["tree"], kwargs["corners"], kwargs["camera_to_lidar"],
                        kwargs["intrinsics"], kwargs["shape"], candidate)

        direct_status = direct.update(baseline)
        actual = original.observe(unweighted, 7)
        assert actual["status"] == direct_status
        np.testing.assert_array_equal(actual["theta"], direct.theta)
        other = uniform.observe(uniform_weighted, 7)
        a, b = unweighted.value(theta)[0], uniform_weighted.value(theta)[0]
        uniform_difference = max(uniform_difference, abs(a - b))
        np.testing.assert_allclose(actual["theta"], other["theta"], atol=2e-8, rtol=0)
        result = oracle.observe(weighted, 7)
        assert len(result["evaluations"]) == 7
        oracle_values.append(weighted.value(theta)[0])
        radius = oracle.prefix.size
        np.testing.assert_allclose(oracle.prefix.evaluate(theta), np.mean(oracle_values), rtol=1e-14)
        try:
            oracle.prefix.evaluate(theta, radius + 1)
        except ValueError:
            pass
        else:
            raise AssertionError("Future prefix accepted")
    counts = oracle.prefix
    assert counts.logical_frames == counts.physical_frames + counts.archive_hits + counts.cache_hits
    assert counts.current_calls == counts.prefix_calls * 7
    reference = empirical_reference(counts, counts.size, [
        Candidate(theta, "injected"), Candidate(result["theta"], "online")])
    curves = two_curves(counts, reference, Candidate(result["theta"], "online"), theta, 7)
    assert set(("A_degrees", "B_degrees", "C_degrees", "G_loss")) <= curves.keys()
    assert "evaluation" not in OnlineRun.__module__ and not hasattr(weighted, "gt")
    try:
        counts.append(weighted)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate observation accepted")
    try:
        FrameObjective(**kwargs, weights=FeatureWeights(weights.kind, ids[::-1], weights.values))
    except ValueError:
        pass
    else:
        raise AssertionError("Reordered IDs accepted")
    return dict(frames=counts.size, uniform_loss_max_difference=uniform_difference,
                original_tracker_exact_replay=True,
                oracle_kernel_calls=counts.physical_frames, exact_archive_hits=counts.archive_hits,
                cache_hits=counts.cache_hits, logical_frame_calls=counts.logical_frames,
                original_updates=original.optimizer.tracker.updates,
                oracle_updates=oracle.optimizer.tracker.updates,
                prefix_calls=counts.prefix_calls, two_curve_smoke=curves)


def fixture():
    rng = np.random.default_rng(7327)
    points = rng.uniform(-1, 1, size=(40, 3))
    points[:, 2] += 4
    ids = tuple(range(len(points)))
    weights = FeatureWeights("oracle_delta_0.01deg", ids, tuple(np.linspace(.2, 1.8, len(ids))))
    for index in range(12):
        kwargs = dict(token=str(index), timestamp=index, coordinate_frame="fixture",
                      ids=ids, corners=points, tree=KDTree(rng.uniform(10, 90, (90, 2))),
                      camera_to_lidar=np.eye(4),
                      intrinsics=np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]]), shape=(100, 100))
        yield kwargs, weights, None
    prefix = PrefixObjective()
    f = FrameObjective(**kwargs)
    scalar = f.value((0, 0, 0))[0]
    no_cache = FrameObjective(**kwargs, weights=FeatureWeights(
        "conditional", ids, (1.,) * len(ids)))
    np.testing.assert_allclose(no_cache.value((0, 0, 0))[0], scalar)
    archived = FrameObjective(**kwargs, archived_responses={
        (0, 0, 0): (ids, [scalar, *[0.] * (len(ids) - 1)])})
    prefix.append(archived)
    assert prefix.evaluate((0, 0, 0)) == scalar
    assert prefix.archive_hits == 1 and prefix.physical_frames == 0


def archived_frames(gate_path, archive_root, weight_row):
    entry = json.loads(gate_path.read_text())
    if isinstance(entry, dict):
        entry = entry["cases"]
    case = entry[0]
    from scipy.spatial.transform import Rotation

    clean = Rotation.from_matrix(case["injected_Q"]).inv().as_rotvec()
    for token, geom in zip(case["tokens"], case["geometry"], strict=True):
        with np.load(archive_root / case["scene"] / case["camera"] / (token + ".npz"),
                     allow_pickle=False) as packet:
            ids = tuple(packet["feature_id"].tolist())
            weights = FeatureWeights("oracle_delta_0.01deg", ids, packet["weights"][weight_row])
            kwargs = dict(token=token, coordinate_frame=(case["scene"], case["camera"], case["condition"]),
                          timestamp=geom["camera_timestamp"], ids=ids, corners=packet["xyz"],
                          tree=KDTree(packet["image_edge_xy"]),
                          camera_to_lidar=np.asarray(geom["perturbed_camera2lidar"]),
                          intrinsics=np.asarray(geom["camera_intrinsics"]), shape=geom["shape"])
            fresh = FrameObjective(**kwargs, weights=weights).value(clean)[0]
            np.testing.assert_allclose(fresh, packet["weighted_gt_loss"][weight_row] * len(ids),
                                       rtol=0, atol=2e-8)
            archived = {tuple(clean): (ids, packet["gt_loss"])}
            replayed = FrameObjective(**kwargs, weights=weights, archived_responses=archived)
            np.testing.assert_allclose(replayed.value(clean)[0], fresh, rtol=0, atol=2e-8)
        # GT data and GT-indexed cache are restricted to the offline checks above.
        yield kwargs, weights, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--oracle-row", type=int)
    args = parser.parse_args()
    result = dict(synthetic=verify(fixture()))
    if args.prepared:
        result["archived_trajectory"] = verify(archived_frames(
            args.prepared, args.archive_root, args.oracle_row))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
