"""Drive the three admitted Phase IV module commands within one guarded lease."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from pretest import sha256
from phase_iii.execution import atomic_json

MODULES = ("MODULE_I", "MODULE_II", "MODULE_III")


def read(path):
    return json.loads(path.read_bytes())


def receipt(root, stage, freeze_hash):
    path = root / stage / "SCIENTIFIC_ACCEPTED.json"
    if not path.exists():
        return False
    data = read(path)
    artifacts = [(root/name).resolve() for name in data["artifacts"]]
    if any(root.resolve() not in path.parents for path in artifacts):
        raise ValueError("module evidence escapes Phase IV output root")
    return (data["status"] == "SCIENTIFIC_ACCEPTED" and data["pretest_sha256"] == freeze_hash
            and bool(data["artifacts"]) and all(
                sha256(root / name) == digest for name, digest in data["artifacts"].items()))


def run_guarded(root, module, entry, freeze_hash, work_until):
    module_root = root / module
    module_root.mkdir(exist_ok=True)
    log = module_root / "work.log"
    previously_started = len(list(module_root.glob("PROCESS_STARTED-*.json")))
    if receipt(root, module, freeze_hash):
        return "SCIENTIFIC_ACCEPTED"
    for attempt in range(previously_started+1, entry["attempts"]+1):
        if receipt(root, module, freeze_hash):
            return "SCIENTIFIC_ACCEPTED"
        window = min(entry["max_process_seconds"], work_until - time.time())
        if window <= 30 or (root/"BUDGET_STOP").exists():
            return "LEASE_STOP"
        started = time.time()
        atomic_json(module_root/f"PROCESS_STARTED-{attempt:02}.json",
                    {"status": "PROCESS_STARTED", "at": started, "pretest_sha256": freeze_hash})
        with log.open("ab") as out:
            with subprocess.Popen(entry["command"], start_new_session=True,
                                  stdin=subprocess.DEVNULL, stdout=out, stderr=out) as proc:
                while proc.poll() is None:
                    if time.time()-started >= window or (root/"BUDGET_STOP").exists():
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        except ProcessLookupError:
                            proc.wait()
                        break
                    time.sleep(2)
        atomic_json(module_root/f"PROCESS_EXITED-{attempt:02}.json",
                    {"status": "PROCESS_EXITED", "return_code": proc.returncode, "started": started,
                     "ended": time.time(), "pretest_sha256": freeze_hash})
        if receipt(root, module, freeze_hash):
            return "SCIENTIFIC_ACCEPTED"
    return "BLOCKED_WITHOUT_ACCEPTANCE"


def run(root, freeze_path, provider_guard, work_until):
    frozen = read(freeze_path)
    guard = read(provider_guard)
    if (frozen["status"] != "FROZEN" or guard["status"] != "ARMED"
            or not time.time()+30 < work_until < guard["stop_at"]-30):
        raise ValueError("formal queue lacks admission or independent stop buffer")
    commands = frozen["controller"]["modules"]
    if set(commands) != set(MODULES):
        raise ValueError("formal freeze must contain all three module commands")
    for entry in commands.values():
        if (not entry["command"] or not 1 <= entry["attempts"] <= 2 or entry["max_process_seconds"] <= 30):
            raise ValueError("invalid bounded Phase IV command")
        if not set(entry["requires"]) <= set(MODULES):
            raise ValueError("invalid dependency in Phase IV controller")
    frozen_sha = sha256(freeze_path)
    state = {}
    for stage in MODULES:
        entry = commands[stage]
        if any(MODULES.index(req) >= MODULES.index(stage) for req in entry["requires"]):
            raise ValueError("Phase IV dependencies must precede their consumer")
        state[stage] = ("BLOCKED_DEPENDENCY" if not all(receipt(root, req, frozen_sha) for req in entry["requires"])
                        else run_guarded(root, stage, entry, frozen_sha, work_until))
        atomic_json(root/"CONTROLLER_STATUS.json", {"phase": "FORMAL_EXECUTION", "modules": state,
                                                     "freeze_sha256": frozen_sha})
    atomic_json(root/"PHASE_IV_WORKLOAD_EXIT.json",
                {"status": "PROCESS_EXITED", "modules": state, "freeze_sha256": frozen_sha})
    (root/"END_PHASE_IV_WORKLOAD").touch()
    return 0 if all(value == "SCIENTIFIC_ACCEPTED" for value in state.values()) else 75


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("provider_guard", type=Path)
    parser.add_argument("work_until", type=int)
    args = parser.parse_args()
    sys.exit(run(args.root, args.freeze, args.provider_guard, args.work_until))
