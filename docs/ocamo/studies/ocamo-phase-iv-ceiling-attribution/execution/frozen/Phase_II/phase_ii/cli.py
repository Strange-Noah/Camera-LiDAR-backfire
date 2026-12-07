"""Manifest-driven Phase II controller. Listing jobs has no execution side effects."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import process_time

from .common import Job, PROTOCOL, file_digest, identity, population

B_STAGES = ("B1", "B1-d", "B1-parity", "B2-fixed", "B2-online", "B12", "B12-online",
            "reference", "evaluate-b")
PILOT_SWEEP = (
    ("B1", {"frames": 1, "benchmark": {"radii_degrees": [0.1, 3, 18], "query_counts": [1, 7]}}),
    ("B1-d", {"frames": 1}),
    ("B1-parity", {"frames": 40}),
    ("B2-fixed", {"experiment": "B03", "prefix": 5, "calls": 16}),
    ("B2-fixed", {"experiment": "B01-P", "prefix": 5, "calls": 16}),
    ("B2-fixed", {"experiment": "B04", "prefix": 5, "calls": 16}),
    ("B2-fixed", {"experiment": "B05", "prefix": 5, "calls": 16}),
    ("B2-fixed", {"experiment": "B01-Q", "prefix": 5, "calls": 16}),
    ("B2-fixed", {"experiment": "B02", "prefix": 5, "calls": 16}),
    ("B2-online", {"experiment": "B00", "multiplier": 1}),
    ("B12-online", {"selected_methods": ["grid", "schaul"], "multiplier": 1}),
)


def stages_for_pilot():
    return [{"stage": stage, "options": options} for stage, options in PILOT_SWEEP]


def stage_input(args, config):
    from .archive import Archive
    from .deploy import check

    root = PROTOCOL.parents[1]
    receipt = check(root, args.checkout, args.archive)
    if args.partition == "test":
        if args.selection is None:
            raise ValueError("test access requires a previously frozen Validation selection receipt")
        selection = json.loads(args.selection.read_bytes())
        body = selection["decision"]
        if (selection["sha256"] != identity(body) or body["population"] != config["population"]
            or body["split"] != "validation" or body["candidate_sha256"] != receipt["candidate_sha256"]
            or body["selected_job"] != config["job"]):
            raise ValueError("selection receipt does not authorize this frozen Test job")
    sys.path.insert(0, str(args.checkout.resolve()))
    return Archive(args.archive), receipt


def run_b(args):
    from .line_b import runner

    rows = population(args.partition, pilot=args.a0_pilot)
    if not 0 <= args.track < len(rows):
        raise ValueError(f"track index outside selected set of {len(rows)}")
    track = rows[args.track]
    jobs = stages_for_pilot() if args.stage == "pilot-b" else [
        {"stage": args.stage, "options": json.loads(args.options)}
    ]
    pop_id = file_digest(PROTOCOL / "population.json")
    start_cpu = process_time()
    outputs = []
    metadata = None
    cost_table = None
    for i, spec in enumerate(jobs):
        if args.stage == "pilot-b" and spec["stage"] == "B12-online":
            if not cost_table:
                outputs.append({"stage": "B12-online", "status": "blocked", "reason": "B1 timings unavailable"})
                continue
            spec = {**spec, "options": {**spec["options"], "adaptive_cost_table": cost_table}}
        configuration = {"population": pop_id, "job": spec,
                         "deadline_seconds": args.cpu_seconds}
        archive, receipt = stage_input(args, configuration)
        output = Path(args.output) / f"{i:02d}-{spec['stage']}"
        selected = {**spec["options"], "cpu_seconds": args.cpu_seconds}
        job = Job(output, {"archive_manifest": archive.root.as_posix(), "track": asdict(track),
                           "candidate_sha256": receipt["candidate_sha256"]}, configuration)
        if metadata is None:
            metadata = archive.camera_metadata((track,))
        elapsed = process_time() - start_cpu
        if elapsed > args.cpu_seconds:
            raise RuntimeError("stage controller CPU budget expired")
        selected["cpu_seconds"] = args.cpu_seconds - elapsed
        state = job.execute(lambda previous: runner.run(
            spec["stage"], archive, track, selected, checkpoint=job.save, previous=previous,
            metadata=metadata
        ))
        outputs.append({"stage": spec["stage"], "status": state["status"], "receipt": str(job.path)})
        if state["status"] == "accepted" and spec["stage"] == "B1":
            cost_table = state["output"]["result"]["preparation_cost_table"]
        if state["status"] != "accepted" and args.stage != "pilot-b":
            break
    print(json.dumps(outputs, indent=2))
    return int(any(r["status"] != "accepted" for r in outputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    run = commands.add_parser("run-b")
    run.add_argument("stage", choices=(*B_STAGES, "pilot-b"))
    run.add_argument("--checkout", type=Path, required=True)
    run.add_argument("--archive", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--track", type=int, required=True)
    run.add_argument("--partition", choices=["train", "validation", "test"], required=True)
    run.add_argument("--a0-pilot", action="store_true")
    run.add_argument("--options", default="{}")
    run.add_argument("--selection", type=Path)
    run.add_argument("--cpu-seconds", type=int, choices=range(1, 2701), metavar="1..2700", required=True)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        config = json.loads((PROTOCOL / "config.json").read_bytes())
        from .plan import matrix

        config["experiment_matrix"] = matrix()
        config["b_pilot_jobs"] = stages_for_pilot()
        print(json.dumps(config, indent=2))
        return 0
    if not args.execute:
        parser.error("execution requires --execute")
    if args.stage == "pilot-b" and (args.partition != "train" or not args.a0_pilot):
        parser.error("pilot must use the preselected Train population")
    return run_b(args)


if __name__ == "__main__":
    raise SystemExit(main())
