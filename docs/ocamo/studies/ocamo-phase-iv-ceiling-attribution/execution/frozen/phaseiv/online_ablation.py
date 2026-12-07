"""Phase IV deadline-aware current-frame ablation using frozen Line B primitives."""
from dataclasses import replace
from time import monotonic, process_time, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from phase_ii.line_b.realtime import DeadlineReached

from instrumented_arm import Arm
from supplement_clock import causal_replay

REFERENCE_SECONDS = 0.023165933
INITIAL_PERIOD = 0.5
ARMS = {
    "S": "current--SchaulFixed",
    "Q": "current--BOBYQA",
    "T": "current--AnalyticalTrust",
    "GQ": "current--BOBYQA--Grid",
    "GT": "current--AnalyticalTrust--Grid",
}
MATRIX = {None: tuple(ARMS), 0.02: ("S", "Q", "T"), 0.05: ("S", "Q", "T")}


class ReplayClock:
    """The optimizer-only replay clock excludes measured input/policy setup."""

    def __init__(self, mode):
        self.mode = mode
        self.excluded_seconds = 0.0

    def __call__(self):
        return monotonic() - self.excluded_seconds

    def prepare(self, operation, *args):
        start = monotonic()
        try:
            return operation(*args)
        finally:
            if self.mode == "optimizer_only":
                self.excluded_seconds += monotonic() - start


def dynamic_replay(timestamps, load_current, predict, exact_loss, *, arm_name, share, mode, check):
    """Pass only arrived observations and weights computed at the last accepted state.

    load_current(i) returns (feature observation, prepared derivative frame) for
    index i. Its frame's geometry must be algorithm-visible and GT-free. predict
    receives the observation and a copied rotvec. Ground truth is used only
    by an external scorer once the replay returns.
    """
    if mode not in ("optimizer_only", "end_to_end"):
        raise ValueError("invalid timing environment")
    if share not in MATRIX or arm_name not in MATRIX[share]:
        raise ValueError("algorithm/resource pair is outside the frozen matrix")
    arm = Arm(ARMS[arm_name])
    clock = ReplayClock(mode)
    records = {}
    active = np.zeros(3)

    def load(index):
        check()
        return clock.prepare(load_current, index)

    def step(prefix, meter, publish):
        check()
        nonlocal active
        i = len(prefix) - 1
        observation, derivative_frame = prefix[-1]
        before = active.copy()
        real_start, cpu_start = monotonic(), process_time()
        row = {"theta_before": before.tolist(), "completed_optimization": False}
        records[i] = row
        try:
            w, details = meter.operation(clock.prepare, predict, observation, before, i)
            row.update(details)
            row["policy_wall_s"] = monotonic() - real_start
            row["policy_cpu_s"] = process_time() - cpu_start
            meter.guard()
            weighted_frame = replace(derivative_frame, weights=np.asarray(w, dtype=np.float64))

            def valid_output(candidate):
                nonlocal active
                if publish(candidate):
                    active = np.asarray(candidate, dtype=np.float64).copy()
                    return True
                return False

            arm.step((weighted_frame,) * (i + 1), meter, valid_output, exact_loss)
            row["completed_optimization"] = True
        except DeadlineReached:
            row["policy_or_optimizer_timeout"] = True
            raise
        finally:
            row.update(excluded_preparation_wall_s=clock.excluded_seconds,
                       physical_process_wall_s=monotonic()-real_start,
                       physical_process_cpu_s=process_time()-cpu_start)

    budget = {"reference_seconds": REFERENCE_SECONDS} if share is None else {
        "alpha": share, "initial_period": INITIAL_PERIOD}
    trace = causal_replay(timestamps, load, step, strict=True, clock=clock, wait=sleep, **budget)
    for row in trace:
        index = row["observation"]-1
        row.update(records.get(index, {}))
        row.update(arm.trace.get(index+1, {}))
    return trace


def offline_geometry(trace, truth_rad):
    """Attach held-back geometry only after optimization finishes."""
    truth = Rotation.from_rotvec(truth_rad)
    return [{**row, "so3_degrees": None if row["candidate"] is None else float(np.rad2deg(
        (truth.inv() * Rotation.from_rotvec(row["candidate"])).magnitude()))} for row in trace]
