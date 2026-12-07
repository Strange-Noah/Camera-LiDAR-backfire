"""Bounded matched Objective BOBYQA and Trust probes on one online N2 weight snapshot."""
from dataclasses import replace
from time import monotonic, process_time

import numpy as np
from phase_ii.line_b.realtime import DeadlineReached

from instrumented_arm import Arm
from observation_source import exact_original_loss
from online_ablation import ARMS
from supplement_clock import WorkMeter


def matched_local_probe(frame, weight, initial_rotation, optimizer, seconds, check):
    if optimizer not in ("Q", "T") or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("choose a frozen matched local optimization arm and slot")
    arm = Arm(ARMS[optimizer])
    initial = np.asarray(initial_rotation, dtype=np.float64)
    arm.theta = initial.copy()
    weighted_frame = replace(frame, weights=np.asarray(weight, dtype=np.float64))
    check()
    start, cpu = monotonic(), process_time()
    meter = WorkMeter(start + seconds)
    found = initial.copy()
    publication = None

    def publish(candidate):
        nonlocal found, publication
        meter.guard()
        found, publication = np.asarray(candidate, dtype=np.float64).copy(), monotonic()-start
        return True

    def score(current, rotation):
        check()
        return exact_original_loss(current, rotation)

    try:
        arm.step((weighted_frame,), meter, publish, score)
    except DeadlineReached:
        stopping = "SLOT_EXPIRED"
    else:
        stopping = "OPTIMIZER_RETURNED"
    return found, {"stop": stopping, "candidate_publication_seconds": publication,
                   "cpu_seconds": process_time()-cpu, "wall_seconds": monotonic()-start,
                   "optimizer": arm.trace.get(1, {})}
