"""Bounded real-data jobs, using the accepted archive and frozen tracker."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial.transform import Rotation

from ..archive import CLOUD_HASH, prepare_frame
from ..common import Budget, PROTOCOL, identity
from . import benchmark
from .derivatives import right_derivatives
from .exact import RAEE
from .experiments import (
    ReferenceCandidate, build_reference, calibration_times, ceiling_metrics, evaluator_frames,
    integrated, write_evaluation_figure,
)
from .search import Frame, OnlineSearch, fixed_prefix, paper_tracker

SEARCH_LIMIT = np.deg2rad(18)


class LoadedTrack:
    def __init__(self, archive, track, evaluator, metadata=None):
        self.track = track
        self.archive = archive
        self.evaluator = evaluator
        start = perf_counter()
        metadata = archive.camera_metadata((track,)) if metadata is None else metadata
        self.geometry, self.truth = archive.geometry(track, metadata)
        self.preparation_seconds = perf_counter() - start
        self.reference_bank = None
        self.feature_rows = 0
        self.original_work = dict(physical_frame_evaluations=0, projected_features=0,
                                  nearest_neighbor_queries=0, gaussian_terms=0,
                                  cpu_seconds=0., wall_seconds=0.)
        self.input_id = identity({"archive": CLOUD_HASH, "scene": track.scene, "camera": track.camera,
                                  "condition": track.condition, "tokens": track.tokens,
                                  "calibration": archive.geometry_blocks[track.condition][track.scene]})
        self.prepared = []
        self.original = []
        self.fast = []

    def load(self, index):
        packet = self.archive.packet(self.track, index,
                                     keys=("xyz", "image_edge_xy", "feature_id", "weights",
                                           "candidate_bank_rad", "pre_visibility", "pre_uv",
                                           "gt_loss"))
        geometry = self.geometry[index]
        frame = prepare_frame(self.evaluator, packet, geometry)
        self.feature_rows += len(frame.weights)
        if self.reference_bank is None:
            self.reference_bank = packet["candidate_bank_rad"].copy()
        else:
            np.testing.assert_array_equal(self.reference_bank, packet["candidate_bank_rad"])
        pose, intrinsic, size, _ = geometry
        xyz = packet["xyz"]

        def raw(theta, per_feature=False):
            from ocamo.full_method.core import camera_points, project

            wall, cpu = perf_counter(), process_time()
            uv, visible = project(camera_points(xyz, pose, theta), intrinsic, *size)
            distances, _ = frame.tree.query(uv[visible], k=10)
            values = np.zeros(len(frame.weights))
            values[visible] = -np.exp(-distances**2 / 162).sum(axis=1)
            self.original_work["physical_frame_evaluations"] += 1
            self.original_work["projected_features"] += len(xyz)
            self.original_work["nearest_neighbor_queries"] += len(distances)
            self.original_work["gaussian_terms"] += distances.size
            self.original_work["cpu_seconds"] += process_time() - cpu
            self.original_work["wall_seconds"] += perf_counter() - wall
            if per_feature:
                return visible, uv, values
            return float(frame.weights @ values)

        visible, uv, _ = raw(np.zeros(3), per_feature=True)
        np.testing.assert_array_equal(visible, packet["pre_visibility"][0] == 2)
        np.testing.assert_allclose(uv[visible], packet["pre_uv"][0, visible],
                                   atol=1e-8, rtol=0)
        _, _, gt_terms = raw(self.truth, per_feature=True)
        np.testing.assert_allclose(gt_terms, packet["gt_loss"], atol=2e-8, rtol=0)
        token = self.track.tokens[index]
        fast = evaluator_frames(self.evaluator, (frame,), (token,), derivative=right_derivatives)[0]
        original = Frame(token, raw, fast.bound, fast.derivatives, self.original_account)
        self.prepared.append(frame)
        self.original.append(original)
        self.fast.append(fast)

    def load_until(self, count):
        for i in range(len(self.prepared), count):
            self.load(i)

    def original_account(self):
        return self.original_work.copy()


def run(stage, archive, track, options, checkpoint=None, previous=None, metadata=None):
    """Operate on one manifest track. Checkpoint online after each observed frame."""
    evaluator = RAEE()
    source = LoadedTrack(archive, track, evaluator, metadata=metadata)
    center = np.zeros(3)
    clock = perf_counter(), process_time()
    prefix = options.get("prefix", 5)
    calls = options.get("calls", 8)
    cpu = options.get("cpu_seconds", 900)
    if stage in {"B1", "B1-d", "B1-parity"}:
        count = options.get("frames", 1)
        if not 1 <= count <= 40:
            raise ValueError("invalid frame count")
        if stage == "B1-parity":
            source.load_until(count)
            raw_by_id = {id(f): orig.loss for f, orig in zip(source.prepared, source.original)}
            output = benchmark.run_tracker_parity(evaluator, source.prepared,
                                                  lambda: paper_tracker(center),
                                                  original_loss=lambda f, t: raw_by_id[id(f)](t))
        else:
            output = []
            for i in range(count):
                if process_time() - clock[1] > cpu:
                    from ..common import WorkLimitExceeded
                    raise WorkLimitExceeded("benchmark CPU deadline exceeded")
                source.load(i)
                frame = source.prepared[-1]
                if stage == "B1":
                    result = benchmark.run_exact(evaluator, frame, center, options.get("benchmark"),
                                                 original_loss=source.original[-1].loss)
                else:
                    result = benchmark.run_derivatives(evaluator, frame, center, options.get("benchmark"))
                output.append({"observation": i + 1, "result": result})
            if stage == "B1":
                output = {"frames": output, "preparation_cost_table": benchmark.measured_strategy_table(
                    [row for observed in output for row in observed["result"]]
                )}
    elif stage == "B2-fixed":
        source.load_until(prefix)
        output = fixed_prefix(source.original, options["experiment"], prefix, calls, cpu_seconds=cpu,
                              broad_fraction=options.get("global_share", 0.5),
                              methods=options.get("methods"), retained=options.get("retained", 3))
    elif stage == "B2-online":
        state = previous and previous.get("online")
        if state:
            source.load_until(len(state["frame_ids"]))
            driver = OnlineSearch.resume(state, source.original, immutable_input_id=source.input_id)
        else:
            driver = OnlineSearch(options["experiment"], multiplier=options.get("multiplier", 1),
                                  scope=options.get("scope", "current"),
                                  explore=options.get("explore", 10), cpu_seconds=cpu,
                                  retained=options.get("retained", 3),
                                  revisit=options.get("revisit", True),
                                  switch=options.get("switch", "fixed"),
                                  methods=options.get("methods"),
                                  global_share=options.get("global_share", .5))
        for i in range(len(source.original), 40):
            source.load(i)
            driver.push(source.original[-1])
            if checkpoint:
                checkpoint({"status": "running",
                            "online": driver.checkpoint(immutable_input_id=source.input_id)})
        times = [g[3] / 1_000_000 for g in source.geometry]
        output = {"trace": driver.trace, "confirmation": driver.finish(),
                  "offline_calibration": calibration_times(driver.trace, source.truth, times)}
    elif stage == "reference":
        source.load_until(40)
        truth = Rotation.from_rotvec(source.truth)
        bank = [ReferenceCandidate((0., 0., 0.), "zero_native", False)]
        for rotvec in source.reference_bank:
            theta = (truth * Rotation.from_rotvec(rotvec)).as_rotvec()
            if np.max(np.abs(theta)) <= SEARCH_LIMIT:
                bank.append(ReferenceCandidate(tuple(theta), "archive_powell", True))
        directions = json.loads((PROTOCOL / "directions.json").read_bytes())
        oracle_design = json.loads((PROTOCOL / "oracle_design.json").read_bytes())
        for degrees in oracle_design["radii_deg"]:
            for axis in directions["A"] + directions["B"]:
                theta = (truth * Rotation.from_rotvec(np.deg2rad(degrees) * np.asarray(axis))).as_rotvec()
                if np.max(np.abs(theta)) <= SEARCH_LIMIT:
                    bank.append(ReferenceCandidate(tuple(theta), "archive_oracle_probe", True))
        for row in options.get("additional_candidates", []):
            bank.append(ReferenceCandidate(tuple(row["theta"]), row["source"], row["gt_assisted"]))
        budget = Budget(128)
        extra = options.get("reference_calls", 128)
        budget.charge(extra)
        output = build_reference(source.original, bank, immutable_input_id=source.input_id,
                                 extra_calls=extra, cpu_seconds=cpu)
    elif stage in {"B12", "B12-online"}:
        if "adaptive_cost_table" not in options:
            raise ValueError("B12 requires a frozen measured B1 preparation cost table")
        count = 40 if stage == "B12-online" else prefix
        source.load_until(count)
        fixed = evaluator_frames(evaluator, source.prepared, track.tokens[:count],
                                 derivative=right_derivatives,
                                 fixed_strategies=options.get("fixed_strategies", {
                                     "global": "tile", "local": "feature", "online_local": "fixed"
                                 }))
        adaptive = evaluator_frames(evaluator, source.prepared, track.tokens[:count],
                                    derivative=right_derivatives,
                                    adaptive_cost_table=options["adaptive_cost_table"])
        selected_methods = tuple(options["selected_methods"])
        cpu_per_cell = cpu / 6 if options.get("actual_cpu_budget", False) else None
        if stage == "B12-online":
            output = integrated_online(source, fixed, adaptive, selected_methods, options,
                                       cpu_per_cell)
        else:
            output = integrated(source.original, fixed, prefix=prefix, calls=calls,
                                selected_methods=selected_methods, adaptive_frames=adaptive,
                                cpu_seconds=cpu_per_cell,
                                hard_call_ceiling=options.get("hard_call_ceiling"))
        if output["status"] == "failed":
            from ..common import atomic_json
            if options.get("failure_receipt"):
                atomic_json(options["failure_receipt"], output)
            raise ValueError("B12 candidate or search-path parity failed")
    elif stage == "evaluate-b":
        from .search import Objective

        source.load_until(40)
        trace = accepted_result(options["trace_receipt"], source.input_id)["trace"]
        reference = accepted_result(options["reference_receipt"], source.input_id)
        if len(trace) != 40 or [r["prefix"] for r in trace] != list(range(1, 41)):
            raise ValueError("trace chronology or coverage mismatch")
        cumulative = Objective(cpu_seconds=cpu)
        for frame in source.original:
            cumulative.append(frame)
        cumulative.limit = sum((5, 10, 20, 40))
        measured = {
            t: (trace[t - 1]["theta"], cumulative.query(trace[t - 1]["theta"], t))
            for t in (5, 10, 20, 40)
        }
        output = {
            "ceiling": ceiling_metrics(reference, measured, source.truth,
                                       immutable_input_id=source.input_id),
            "calibration": calibration_times(trace, source.truth, [g[3] / 1_000_000 for g in source.geometry]),
            "offline_accounting": cumulative.account(),
        }
        if options.get("figure"):
            figure = Path(options["figure"])
            if figure.exists():
                raise FileExistsError(figure)
            write_evaluation_figure(trace, source.truth, figure)
            output["figure"] = str(figure)
    else:
        raise ValueError("unknown Line B stage")
    return {"result": output, "input_id": source.input_id,
            "preparation_seconds": source.preparation_seconds,
            "phase_wall_seconds": perf_counter() - clock[0],
            "phase_cpu_seconds": process_time() - clock[1],
            "feature_rows_read": source.feature_rows,
            "kernel_counters": evaluator.evaluation_accounting(),
            "original_kernel_counters": source.original_account()}


def accepted_result(path, input_id):
    checkpoint = json.loads(Path(path).read_bytes())
    state = checkpoint["state"]
    if (checkpoint["sha256"] != identity(state) or state["status"] != "accepted"
        or state["output_sha256"] != identity(state["output"])
        or state["output"]["input_id"] != input_id):
        raise ValueError("evaluation receipt is incomplete, corrupted, or from another track")
    return state["output"]["result"]


def integrated_online(source, fixed, adaptive, methods, options, cpu_per_cell):
    cells = {
        "baseline": (source.original, (None, "schaul")),
        "b1_only": (fixed, (None, "schaul")),
        "b2_only": (source.original, methods),
        "b1_b2": (fixed, methods),
        "bound_control": (source.original, ("bounded", methods[1])),
        "b12_integrated": (adaptive, ("bounded", methods[1])),
    }
    output = {}
    times = [g[3] / 1_000_000 for g in source.geometry]
    for name, (frames, pair) in cells.items():
        driver = OnlineSearch(multiplier=options.get("multiplier", 1),
                              scope=options.get("scope", "current"),
                              explore=options.get("explore", 10), methods=pair,
                              cpu_seconds=cpu_per_cell)
        for frame in frames:
            driver.push(frame)
        output[name] = {"trace": driver.trace, "confirmation": driver.finish(),
                        "offline_calibration": calibration_times(driver.trace, source.truth, times)}
    pairs = [("baseline", "b1_only"), ("b2_only", "b1_b2"),
             ("bound_control", "b12_integrated")]
    parity = {
        f"{a}/{b}": bool(np.allclose([r["theta"] for r in output[a]["trace"]],
                                    [r["theta"] for r in output[b]["trace"]],
                                    atol=1e-10, rtol=0))
        for a, b in pairs
    }
    return {"status": "evaluated" if cpu_per_cell or all(parity.values()) else "failed",
            "same_search_paths": parity, "cells": output}
