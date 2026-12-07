"""Offline reference banks, B12 comparisons, and paired evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .search import (
    BudgetStop, Frame, Objective, OnlineSearch, PREFIXES, fixed_prefix, run_search, theta3,
)


def canonical_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ReferenceCandidate:
    theta: tuple
    source: str
    gt_assisted: bool

    def __post_init__(self):
        theta3(self.theta)
        if not self.source or type(self.gt_assisted) is not bool:
            raise ValueError("explicit reference candidate provenance required")


def build_reference(frames, candidates, *, immutable_input_id, extra_calls=128, cpu_seconds=None):
    """Re-evaluate historical candidates and capped new queries on each exact prefix."""
    if not 0 <= extra_calls <= 128 or len(frames) != 40 or not immutable_input_id:
        raise ValueError("reference build must have a 40-frame input and ≤128 new calls/prefix")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("an existing legal reference bank is required")
    output = dict(immutable_input_id=immutable_input_id, prefixes={})
    obj = Objective(cpu_seconds=cpu_seconds, bound_frame_limit=40*len(PREFIXES)*(2*extra_calls+1))
    for frame in frames:
        obj.append(frame)
    for prefix in PREFIXES:
        rows = []
        obj.limit = obj.counts["logical_frame_requests"] + prefix * len(candidates)
        for candidate in candidates:
            if not isinstance(candidate, ReferenceCandidate):
                raise ValueError("untyped reference candidate")
            rows.append(dict(theta=list(candidate.theta), source=candidate.source,
                             gt_assisted=candidate.gt_assisted,
                             loss=obj.query(candidate.theta, prefix)))
        incumbent = min(rows, key=lambda r: (r["loss"], r["theta"], r["gt_assisted"], r["source"]))
        obj.limit = obj.counts["logical_frame_requests"] + prefix*extra_calls
        region_summary = {}
        if extra_calls:
            methods = ("bounded", None) if all(frame.bound for frame in frames[:prefix]) else ("grid", None)
            # No derived candidate may be mislabeled non-assisted when search starts from a GT-dependent point.
            search = run_search(obj, "REFERENCE", prefix, initial=incumbent["theta"],
                                broad_fraction=1, methods=methods)
            region_summary = search["regions"]
            rows.extend(dict(theta=point, source="deterministic_new_search",
                             gt_assisted=incumbent["gt_assisted"], loss=loss)
                        for point, loss in search["candidates"])
        result = min(rows, key=lambda r: (r["loss"], r["theta"], r["gt_assisted"], r["source"]))
        output["prefixes"][str(prefix)] = dict(best=result, evaluated=rows, regions=region_summary,
                                               coverage="empirical_finite_bank")
    output["version"] = canonical_hash(dict(input_id=immutable_input_id, prefixes=output["prefixes"]))
    output["accounting"] = obj.account()
    return output


def check_reference(reference, immutable_input_id):
    identity = reference["immutable_input_id"]
    if identity != immutable_input_id or canonical_hash(dict(input_id=identity,
            prefixes=reference["prefixes"])) != reference["version"]:
        raise ValueError("reference bank version or input identity mismatch")


def so3_error_degrees(left, right):
    difference = Rotation.from_rotvec(left).inv() * Rotation.from_rotvec(right)
    return float(np.rad2deg(difference.magnitude()))


def ceiling_metrics(reference, outputs, gt_rotvec, *, immutable_input_id):
    """Offline A/B/C/G. outputs maps prefix to (theta, freshly evaluated F_T)."""
    check_reference(reference, immutable_input_id)
    result = {}
    for t, (theta, loss) in outputs.items():
        best = reference["prefixes"][str(t)]["best"]
        result[str(t)] = dict(A=so3_error_degrees(theta,best["theta"]),
                              B=so3_error_degrees(best["theta"],gt_rotvec),
                              C=so3_error_degrees(theta,gt_rotvec),
                              G=float(loss-best["loss"]), reference_version=reference["version"])
    return result


def calibration_times(trace, gt_rotvec, observation_times):
    if len(trace) != len(observation_times) or not trace:
        raise ValueError("aligned causal trace and observation timestamps required")
    if any(not math.isfinite(t) for t in observation_times) or any(
            early > late for early, late in zip(observation_times, observation_times[1:])):
        raise ValueError("chronological finite observation timestamps required")
    errors = [so3_error_degrees(row["theta"], gt_rotvec) for row in trace]
    thresholds = {}
    for epsilon in (.5, 1., 2.):
        indices = [index for index in range(len(errors)-4) if max(errors[index:index+5]) <= epsilon]
        if indices:
            i = indices[0]
            thresholds[str(epsilon)] = dict(status="confirmed", start_index=i+1,
                                            confirmation_index=i+5, start_time=observation_times[i],
                                            confirmation_time=observation_times[i+4],
                                            start_accounting=trace[i]["accounting"],
                                            confirmation_accounting=trace[i+4]["accounting"],
                                            rebound=any(error>epsilon for error in errors[i+5:]))
        else:
            thresholds[str(epsilon)] = dict(status="right_censored", last_index=len(errors),
                                            last_time=observation_times[-1], accounting=trace[-1]["accounting"])
    return dict(thresholds=thresholds, errors_degrees=errors, final_degrees=errors[-1])


def scene_paired_uncertainty(scene_ids, left, right, *, seed=20261127, draws=2000):
    if len(scene_ids) != len(left) or len(left) != len(right) or not len(left):
        raise ValueError("paired scene-grouped outcomes required")
    if draws < 1:
        raise ValueError("positive bootstrap draw count required")
    differences = np.asarray(left) - np.asarray(right)
    if differences.ndim != 1 or not np.isfinite(differences).all():
        raise ValueError("pair differences must be finite (report censoring separately)")
    scenes = sorted(set(scene_ids))
    grouping = np.asarray(scene_ids)
    scene_samples = [differences[grouping == key] for key in scenes]
    sums = np.array([row.sum() for row in scene_samples])
    counts = np.array([len(row) for row in scene_samples])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(scenes), size=(draws, len(scenes)))
    estimates = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return dict(estimate=float(differences.mean()), ci95=np.quantile(estimates,[.025,.975]).tolist(),
                scenes=len(scenes), tracks=len(differences), draws=draws, seed=seed)


def evaluator_frames(evaluator, prepared_frames, frame_ids, *, derivative=None, regions=None,
                     adaptive_cost_table=None, fixed_strategies=None):
    """Connect the strict RAEE prepared-frame interface to the search layer."""
    if len(prepared_frames) != len(frame_ids):
        raise ValueError("feature frame identity list mismatch")
    if regions is not None and len(regions) != len(frame_ids):
        raise ValueError("region list does not match the frame cohort")
    rows = []
    for index, (identity, packet) in enumerate(zip(frame_ids, prepared_frames)):
        state = {"region": None if regions is None else regions[index]}

        def loss(theta, packet=packet, state=state):
            region = state["region"]
            if region is not None and (region.center.inv() * Rotation.from_rotvec(theta)).magnitude() > region.radius:
                region = None
            return evaluator.exact_evaluate(packet, theta, region=region)

        def activate(center, radius, expected, stage, packet=packet, state=state):
            strategy = (fixed_strategies.get(stage, "original") if fixed_strategies is not None
                        else evaluator.choose_strategy(radius,expected,adaptive_cost_table))
            prior = state["region"]
            if strategy == "original":
                state["region"] = None
            elif prior is None or prior.strategy != strategy or prior.radius != radius or not np.array_equal(
                    prior.center.as_quat(), Rotation.from_rotvec(center).as_quat()):
                state["region"] = evaluator.prepare_region(packet, center, radius, strategy=strategy)
            return strategy

        def bound(center, radius, packet=packet):
            return evaluator.region_bound(packet, center, radius)

        def response(theta, packet=packet):
            result = derivative(evaluator, packet, theta)
            return result.gradient, result.hessian

        rows.append(Frame(identity, loss, bound, response if derivative is not None else None,
                          evaluator.evaluation_accounting,
                          activate if adaptive_cost_table is not None or fixed_strategies is not None else None))
    return rows


def preparation_break_even(preparation_seconds, original_seconds, region_seconds, query_count):
    if min(preparation_seconds, original_seconds, region_seconds, query_count) < 0:
        raise ValueError("negative predictor measurement")
    savings = original_seconds-region_seconds
    return savings > 0 and query_count*savings > preparation_seconds


def b12_candidate_parity(original_frames, raee_frames, candidates, prefix, *, atol, rtol):
    if len(original_frames) != len(raee_frames) or any(
            l.id != r.id for l,r in zip(original_frames,raee_frames)):
        raise ValueError("fixed candidate comparison requires identical frame identity/order")
    points = [theta3(point) for point in candidates]
    result = {}
    for label, frames in [("original", original_frames), ("raee", raee_frames)]:
        objective = Objective()
        for frame in frames[:prefix]:
            objective.append(frame)
        objective.limit = prefix*len(points)
        values = [objective.query(point,prefix) for point in points]
        result[label] = dict(values=values, accounting=objective.account())
    left = result["original"]["values"]
    right = result["raee"]["values"]
    error = np.abs(np.asarray(left)-right)
    result["max_absolute_error"] = float(error.max(initial=0.))
    result["pass"] = bool(np.allclose(right, left, atol=atol, rtol=rtol))
    return result


def integrated(original_frames, raee_frames, *, prefix, calls, selected_methods, cpu_seconds=None,
               tracker_factory=None, candidates=((0.,0.,0.),), atol=2e-8, rtol=0.,
               adaptive_frames=None, parity_atol_rotvec=1e-10, hard_call_ceiling=None):
    """Run the requested six-cell B12 matrix under a common logical or bounded time limit."""
    parity = b12_candidate_parity(original_frames,raee_frames,candidates,prefix,atol=atol,rtol=rtol)
    if not parity["pass"]:
        return dict(status="failed", reason="candidate_sequence_numerical_parity", parity=parity)
    if adaptive_frames is not None and [f.id for f in adaptive_frames] != [f.id for f in raee_frames]:
        raise ValueError("adaptive evaluator frame identity mismatch")
    cells = {
        "baseline": (original_frames, "B00", (None,"schaul")),
        "b1_only": (raee_frames, "B00", (None,"schaul")),
        "b2_only": (original_frames, "BSELECT", selected_methods),
        "b1_b2": (raee_frames, "BSELECT", selected_methods),
        "bound_control": (original_frames, "B05", ("bounded",selected_methods[1])),
        "b12_integrated": (raee_frames if adaptive_frames is None else adaptive_frames,
                           "B05", ("bounded",selected_methods[1])),
    }
    options = {} if tracker_factory is None else {"tracker_factory":tracker_factory}
    result = {name:fixed_prefix(frames, exp,prefix,calls,cpu_seconds=cpu_seconds,
                                hard_call_ceiling=hard_call_ceiling,methods=methods,**options)
              for name,(frames,exp,methods) in cells.items()}
    same_paths = {}
    for left,right in (("baseline","b1_only"),("b2_only","b1_b2"),("bound_control","b12_integrated")):
        lp = [x[0] for x in result[left]["candidates"]]
        rp = [x[0] for x in result[right]["candidates"]]
        same_paths[left+"/"+right] = len(lp)==len(rp) and bool(np.allclose(lp,rp,atol=parity_atol_rotvec,rtol=0.))
    status = "failed" if cpu_seconds is None and not all(same_paths.values()) else "evaluated"
    return dict(status=status, parity=parity, cells=result, same_search_paths=same_paths,
                identical_paths_required=cpu_seconds is None,
                adaptive_cost_policy_supplied=adaptive_frames is not None)


def summarize_recovery(traces, gt_rotvecs, observation_times, *, wrong_basin_flags=None):
    """Preserve censored and failed tracks in denominators; basin flags are offline criteria."""
    if not len(traces) == len(gt_rotvecs) == len(observation_times) or not len(traces):
        raise ValueError("inconsistent trace cohort")
    if wrong_basin_flags is not None and len(wrong_basin_flags) != len(traces):
        raise ValueError("inconsistent offline basin classification")
    details = [calibration_times(trace,gt,times) for trace,gt,times in
               zip(traces,gt_rotvecs,observation_times)]
    metrics = {}
    for epsilon in (".5", "1.0", "2.0"):
        key = "0.5" if epsilon == ".5" else epsilon
        rows = [row["thresholds"][key] for row in details]
        completed = [row for row in rows if row["status"] == "confirmed"]
        metrics[key] = dict(fixed_budget_recovery_rate=len(completed)/len(rows),
                            right_censored=len(rows)-len(completed),
                            rebound_rate=(sum(row["rebound"] for row in completed)/len(completed)
                                          if completed else None))
    return dict(thresholds=metrics, tracks=details,
                wrong_basin_rate=(None if wrong_basin_flags is None else
                                  sum(map(bool, wrong_basin_flags))/len(traces)),
                final_mean_degrees=float(np.mean([row["final_degrees"] for row in details])))


def write_evaluation_figure(trace, gt_rotvec, output):
    """Write an offline figure against observations, logical requests and actual CPU time."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if not trace:
        raise ValueError("cannot plot an empty trace")
    error = [so3_error_degrees(row["theta"],gt_rotvec) for row in trace]
    figure = Figure(figsize=(10, 3.3), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1,3)
    work = [
        ("Observed frames",[row["prefix"] for row in trace]),
        ("Logical frame requests",[row["accounting"]["logical_frame_requests"] for row in trace]),
        ("CPU time (s)",[row["accounting"]["cpu_seconds"] for row in trace]),
    ]
    for axis,(label,x) in zip(axes,work):
        axis.plot(x,error,linewidth=1.5)
        axis.set_xlabel(label)
        axis.grid(alpha=.2)
    axes[0].set_ylabel("SO(3) error (deg)")
    figure.savefig(output,dpi=160)
