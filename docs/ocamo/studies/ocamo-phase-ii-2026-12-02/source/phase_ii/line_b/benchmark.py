"""Bounded B1 exact-evaluation and B1-d response comparison drivers."""

from time import perf_counter, process_time
from resource import getrusage, RUSAGE_SELF
from collections import defaultdict
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .derivatives import finite_difference, hybrid_right, native_response, right_derivatives
from .exact import K_NEIGHBORS, RAEE

DEVELOPMENT_RADII = (.1, .5, 1, 3, 5, 10, 18)
QUERY_COUNTS = (1, 7, 16, 32, 64)
LOSS_ATOL = 2e-8
LOSS_RTOL = 2e-12


def _memory_bytes():
    raw = getrusage(RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024


def candidate_sequence(center, radius, count, seed):
    if not 1 <= count <= 64:
        raise ValueError("B1 per-region query count outside the frozen bound")
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=(count, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    length = rng.uniform(0, radius * (1 - 1e-9), count)
    length[0] = 0
    length[1::3] = radius * (1 - 1e-9)
    relative = axis * length[:, None]
    return (Rotation.from_rotvec(center) * Rotation.from_rotvec(relative)).as_rotvec()


def run_exact(evaluator, frame, center, settings=None, original_loss=None):
    """Audit matching candidate, visibility and distances before cost conclusions.

    When provided, original_loss must be the independent frozen scalar objective.
    The audit compares that objective but times the two instrumented kernel paths.
    """
    settings = {} if settings is None else settings
    rows = []
    for degrees in settings.get("radii_degrees", DEVELOPMENT_RADII):
        radius = np.deg2rad(degrees)
        for count in settings.get("query_counts", QUERY_COUNTS):
            sequence = candidate_sequence(center, radius, count, settings.get("seed", 20261127))
            start = perf_counter()
            raw = [evaluator.terms(frame, theta) for theta in sequence]
            original_time = perf_counter() - start
            baseline = [float(frame.weights @ item[1]) for item in raw]
            source_wall = None
            if original_loss is not None:
                source_start = perf_counter()
                independent = [original_loss(theta) for theta in sequence]
                source_wall = perf_counter() - source_start
                np.testing.assert_allclose(independent, baseline, atol=LOSS_ATOL, rtol=LOSS_RTOL)
            for strategy in settings.get("strategies", ("visibility", "tile", "feature", "fixed")):
                probe = RAEE(evaluator.candidate_limit, evaluator.tile_size)
                cpu, wall = process_time(), perf_counter()
                region = probe.prepare_region(frame, center, radius, strategy)
                prep = perf_counter() - wall
                active_start = perf_counter()
                fast = [probe.terms(frame, theta, region) for theta in sequence]
                active = perf_counter() - active_start
                cpu_elapsed = process_time() - cpu
                total = perf_counter() - wall
                lower = probe.region_bound(frame, center, radius)
                losses = np.array([float(frame.weights @ item[1]) for item in fast])
                for truth, trial in zip(raw, fast):
                    np.testing.assert_array_equal(truth[0], trial[0])
                    np.testing.assert_allclose(truth[1], trial[1], rtol=LOSS_RTOL, atol=2e-12)
                    np.testing.assert_allclose(truth[2], trial[2], rtol=LOSS_RTOL, atol=2e-12)
                np.testing.assert_allclose(losses, baseline, atol=LOSS_ATOL, rtol=LOSS_RTOL)
                if np.min(losses) < lower:
                    raise AssertionError("Finite region lower bound exceeded an evaluated objective")
                absolute = np.abs(losses - baseline)
                rows.append(dict(radius_degrees=float(degrees), queries=count,
                                 strategy=strategy, losses=losses.tolist(),
                                 absolute_error=absolute.tolist(),
                                 relative_error=(absolute / np.maximum(np.abs(baseline), 1e-15)).tolist(),
                                 min_bound=lower,
                                 always_invisible=float(region.invisible.mean()),
                                 fixed_neighbor=len(region.stable) / max(1, len(frame.points)),
                                 candidate_sizes=[len(ids) for ids in region.candidates.values()],
                                 tile_candidate_sizes=[len(ids) for _, ids in probe._tiles.values()
                                                       if ids is not None],
                                 visibility_errors=0, distance_errors=0,
                                 original_wall=original_time, frozen_source_wall=source_wall,
                                 evaluation_wall=active,
                                 preparation_wall=prep, total_wall=total, cpu_time=cpu_elapsed,
                                 peak_rss_bytes=_memory_bytes(), accounting=probe.evaluation_accounting(),
                                 independent_frozen_objective=original_loss is not None))
    return rows



def measured_strategy_table(rows):
    """Reduce development timings to a frozen strategy table by region scale."""
    grouped = defaultdict(list)
    for row in rows:
        if row["visibility_errors"] or row["distance_errors"]:
            raise ValueError("Cannot select a strategy from failed exactness measurements")
        grouped[float(row["radius_degrees"])].append(row)
    table = []
    for radius, matches in sorted(grouped.items()):
        direct = []
        strategies = defaultdict(list)
        for row in matches:
            n = row["queries"]
            original = row["original_wall"] if row["frozen_source_wall"] is None else row["frozen_source_wall"]
            direct.append(original / n)
            # A tile's lazily created cache is timed inside candidate evaluation.
            # Keeping it in the marginal rate avoids charging the same work twice.
            strategies[row["strategy"]].append((row["preparation_wall"], row["evaluation_wall"] / n))
        original = float(np.median(direct))
        costs = {name: np.median(values, axis=0).tolist() for name, values in strategies.items()}
        break_even = {name: prep / (original - each) if each < original else None
                      for name, (prep, each) in costs.items()}
        table.append(dict(radius=float(np.deg2rad(radius)), original=original,
                          strategies=costs, break_even_queries=break_even))
    return table


def run_tracker_parity(evaluator, frames, tracker_factory, atol=LOSS_ATOL, original_loss=None):
    """Compare the unchanged tracker, seven requests and state after every frame."""
    original, accelerated = tracker_factory(), tracker_factory()
    rows = []
    for frame in frames:
        center = np.array(accelerated.theta, copy=True)
        region = evaluator.prepare_region(frame, center, .002, strategy="fixed")
        baseline, trial = [], []
        def query(theta, records, prepared=None, source=None):
            value = source(frame, theta) if source is not None else evaluator.exact_evaluate(frame, theta, prepared)
            records.append(value)
            return value
        original_result = original.update(lambda theta: query(theta, baseline, source=original_loss))
        accelerated_result = accelerated.update(lambda theta: query(theta, trial, region))
        if original_result["status"] != accelerated_result["status"]:
            raise AssertionError("Exact-evaluation changes the frozen tracker status")
        np.testing.assert_allclose(original_result["delta"], accelerated_result["delta"],
                                   rtol=1e-6, atol=1e-9)
        if len(baseline) != 7 or len(trial) != 7:
            raise AssertionError("Frozen tracker must request seven frame evaluations")
        np.testing.assert_allclose(baseline, trial, rtol=LOSS_RTOL, atol=atol)
        def stencils(values):
            middle, plus, minus = values[0], np.array(values[1:4]), np.array(values[4:])
            return (plus - minus) / .002, (plus - 2 * middle + minus) / .001 ** 2
        g0, c0 = stencils(baseline)
        g1, c1 = stencils(trial)
        np.testing.assert_allclose(g0, g1, rtol=1e-7, atol=2 * atol / .002)
        np.testing.assert_allclose(c0, c1, rtol=1e-7, atol=4 * atol / .001 ** 2)
        for key in vars(original):
            x, y = getattr(original, key), getattr(accelerated, key)
            if isinstance(x, (np.ndarray, int, float)):
                np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-5, err_msg=f"Tracker field {key}")
        rows.append(dict(theta=accelerated.theta.tolist(), original_theta=original.theta.tolist(),
                         gradient=g1.tolist(), signed_curvature=c1.tolist(), logical_calls=7,
                         status=accelerated_result["status"]))
    return rows


def run_derivatives(evaluator, frame, center, settings=None):
    settings = settings or {}
    objective = lambda theta: evaluator.exact_evaluate(frame, theta)
    rows = []
    baseline = objective(center)
    for h in settings.get("steps", (.001, .0005, .0001)):
        analytic_time = perf_counter()
        right = right_derivatives(evaluator, frame, center)
        native = native_response(center, right)
        analytic_time = perf_counter() - analytic_time
        fd_time = perf_counter()
        fd = finite_difference(objective, center, h)
        fd_time = perf_counter() - fd_time
        hybrid = hybrid_right(evaluator, frame, center, h, settings.get("approved_analytic", False), h)
        proposed = -min(h, np.linalg.norm(hybrid.gradient)) * hybrid.gradient / max(np.linalg.norm(hybrid.gradient), 1e-15)
        trial = (Rotation.from_rotvec(center) * Rotation.from_rotvec(proposed)).as_rotvec()
        if np.any(np.abs(trial) > np.deg2rad(18)):
            actual_decrease = None
        else:
            actual_decrease = baseline - objective(trial)
        region = evaluator.prepare_region(frame, center, h, strategy="fixed")
        eg = np.linalg.norm(native.gradient - fd.gradient) / (np.linalg.norm(fd.gradient) + 1e-15)
        eh = np.linalg.norm(np.diag(native.hessian) - np.diag(fd.hessian)) / (np.linalg.norm(np.diag(fd.hessian)) + 1e-15)
        cos = (native.gradient @ fd.gradient
               / max(np.linalg.norm(native.gradient) * np.linalg.norm(fd.gradient), 1e-15))
        rows.append(dict(h=float(h), relative_gradient_error=float(eg), relative_curvature_error=float(eh),
                         gradient_cosine=float(cos), fd_gradient=fd.gradient.tolist(),
                         fd_signed_curvature=np.diag(fd.hessian).tolist(),
                         analytic_gradient=native.gradient.tolist(), analytic_full_hessian=native.hessian.tolist(),
                         hybrid=hybrid.method, actual_proposed_decrease=actual_decrease,
                         analytic_wall=analytic_time, finite_difference_wall=fd_time,
                         branch_certificate=bool(np.all(region.visible | region.invisible)
                                                 and all(i in region.stable for i in np.flatnonzero(region.visible))),
                         accounting=evaluator.evaluation_accounting()))
    return rows
