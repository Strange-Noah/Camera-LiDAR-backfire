"""Prefix convergence of the original OCaMo loss, with exact-candidate reuse."""
import math
import time

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def distance(a, b):
    return float((Rotation.from_rotvec(a).inv() * Rotation.from_rotvec(b)).magnitude() * 180 / math.pi)


class PrefixLoss:
    def __init__(self, functions):
        self.functions = functions
        self.values = {}
        self.frame_calls = 0

    def __call__(self, theta, prefix):
        key = tuple(float(x) for x in theta)
        if not all(math.isfinite(x) for x in key):
            raise FloatingPointError("Nonfinite candidate")
        values = self.values.setdefault(key, [])
        while len(values) < prefix:
            value = self.functions[len(values)](theta)
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite original loss")
            values.append(float(value))
            self.frame_calls += 1
        return math.fsum(values[:prefix]) / prefix


def powell(loss, prefix, start, calls, config):
    start = np.asarray(start, dtype=float)
    bounds = np.deg2rad(config["bounds_degrees"])
    if np.any(start < bounds[0]) or np.any(start > bounds[1]):
        raise ValueError("Initial condition outside frozen feasible set")
    trace = []
    updates = 0
    beginning = time.process_time()
    first_frames = loss.frame_calls

    def objective(theta):
        value = loss(theta, prefix)
        trace.append(dict(theta=np.asarray(theta).tolist(), loss=value,
                          updates=updates, full_evals=len(trace) + 1, gradient_evals=0,
                          logical_frames=(len(trace) + 1) * prefix,
                          executed_frames=loss.frame_calls - first_frames,
                          cpu_seconds=time.process_time() - beginning))
        return value

    def accepted(intermediate_result):
        nonlocal updates
        updates += 1
        trace[-1].setdefault("solver_updates", []).append(dict(
            theta=intermediate_result.x.tolist(), loss=float(intermediate_result.fun), update=updates))

    result = minimize(objective, start, method="Powell", bounds=[tuple(bounds)] * 3,
                      callback=accepted, options={"maxfev": calls,
                                                   "xtol": config["xtol_radians"],
                                                   "ftol": config["ftol"]})
    assert result.nfev == len(trace) and trace
    return dict(trace=trace, status=int(result.status), message=str(result.message),
                budget_exhausted=len(trace) >= calls, evaluations=len(trace), updates=updates,
                cpu_seconds=time.process_time()-beginning,
                executed_frames=loss.frame_calls-first_frames)


def prefix_curves(loss, prefix, online, gt, previous, config):
    budgets = config["budgets_full_evals"]
    settings = config["reference"]
    primary = powell(loss, prefix, online, settings["online_max_evals"], config)
    starts = [("online", primary)]
    for i, theta in enumerate(settings["independent_starts_degrees"]):
        starts.append((f"fixed_{i}", powell(loss, prefix, np.deg2rad(theta), settings["fixed_max_evals"], config)))
    if previous is not None:
        starts.append(("previous_prefix", powell(loss, prefix, previous, settings["warm_max_evals"], config)))

    def best(run):
        return min(run["trace"], key=lambda row: row["loss"])

    best_before_refinement = min((best(run) for _, run in starts), key=lambda row: row["loss"])
    starts.append(("refinement", powell(loss, prefix, best_before_refinement["theta"],
                                       settings["refinement_max_evals"], config)))
    winner, reference = min(((name, best(run)) for name, run in starts), key=lambda pair: pair[1]["loss"])
    gt_loss = loss(gt, prefix)
    scale = max(1.0, abs(reference["loss"]))
    tolerance = settings["relative_loss_tolerance"] * scale
    independent = [best(run) for name, run in starts if name.startswith("fixed_")]
    close_loss = [row for row in independent if row["loss"] - reference["loss"] <= tolerance]
    nearby = sum(distance(row["theta"], reference["theta"]) <= settings["rotation_tolerance_deg"]
                 for row in close_loss)
    bound = np.deg2rad(config["bounds_degrees"])
    probe = math.radians(settings["local_probe_deg"])
    neighbors = [np.clip(np.asarray(reference["theta"]) + sign * probe * vec, *bound)
                 for vec in np.eye(3) for sign in (-1, 1)]
    local_gain = reference["loss"] - min(loss(theta, prefix) for theta in neighbors)
    refinement_gain = best_before_refinement["loss"] - reference["loss"]
    provisional = []
    if len(close_loss) < 2:
        provisional.append("fewer_than_two_loss_agreeing_fixed_starts")
    if nearby != len(close_loss):
        provisional.append("loss_equivalent_rotations_disagree")
    if max(local_gain, refinement_gain) > tolerance:
        provisional.append("refinement_or_stencil_improves_loss")
    rows = []
    for budget in (0, *budgets):
        index = min(max(1, budget), len(primary["trace"]))
        last = primary["trace"][index-1]
        point = min(primary["trace"][:index], key=lambda row: row["loss"])
        rows.append(dict(budget=budget, evaluations=last["full_evals"], gradient_evals=0,
                         logical_frames=last["logical_frames"], executed_frames=last["executed_frames"],
                         cpu_seconds=last["cpu_seconds"], updates=last.get("solver_updates", [{}])[-1].get(
                             "update", last["updates"]), solver_status=primary["message"] if index == len(primary["trace"])
                             else "CHECKPOINT", theta=point["theta"], loss=point["loss"],
                         distance_to_reference_deg=distance(point["theta"], reference["theta"]),
                         gap_to_reference=point["loss"]-reference["loss"], error_deg=distance(point["theta"], gt)))
    return dict(reference_theta=reference["theta"], reference_loss=reference["loss"], original_loss_at_gt=gt_loss,
                gt_gap=gt_loss-reference["loss"], reference_error_deg=distance(reference["theta"], gt),
                reference_shift_deg=None if previous is None else distance(reference["theta"], previous),
                online_error_deg=distance(online, gt), reference_source=winner, local_probe_gain=local_gain,
                refinement_gain=refinement_gain, agreeing_fixed_losses=len(close_loss),
                agreeing_fixed_rotations=nearby, provisional_reasons=provisional,
                reference_status="PROVISIONAL" if provisional else "STABLE_UNDER_FROZEN_CHECKS",
                optimizer_runs=dict(starts), curve_a=rows)
