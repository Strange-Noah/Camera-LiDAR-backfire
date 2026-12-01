"""Population, immutable input identities, and atomic per-job recovery."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, process_time

PROTOCOL = Path(__file__).with_name("protocol")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def identity(value):
    return sha256(canonical(value)).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as source:
        return __import__("hashlib").file_digest(source, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(value) + b"\n"
    with NamedTemporaryFile(dir=path.parent, prefix=".phase-ii-", delete=False) as staged:
        staged.write(data)
        staged.flush()
        os.fsync(staged.fileno())
    try:
        os.replace(staged.name, path)
    finally:
        Path(staged.name).unlink(missing_ok=True)


@dataclass(frozen=True)
class Track:
    scene: str
    camera: str
    condition: str
    partition: str
    tokens: tuple[str, ...]

    def __post_init__(self):
        if self.partition not in {"train", "validation", "test"}:
            raise ValueError("unknown data partition")
        if len(self.tokens) != 40 or len(set(self.tokens)) != 40:
            raise ValueError("track must contain exactly 40 distinct chronological observations")
        if any(not part or Path(part).name != part or part in {".", ".."}
               for part in (self.scene, self.camera, self.condition, *self.tokens)):
            raise ValueError("invalid association path component")


def population(partition=None, pilot=False):
    if partition not in {None, "train", "validation", "test"}:
        raise ValueError("unknown partition")
    manifest = json.loads((PROTOCOL / "population.json").read_bytes())
    chosen = {(r["scene"], r["camera"]) for r in manifest["a0_pilot"]}
    rows = [Track(**{**r, "tokens": tuple(r["tokens"])}) for r in manifest["tracks"]]
    return tuple(t for t in rows if (partition is None or t.partition == partition)
                 and (not pilot or (t.scene, t.camera) in chosen))


class WorkLimitExceeded(RuntimeError):
    """A request would exceed a frozen budget."""


@dataclass
class Budget:
    maximum: int
    used: int = 0

    def charge(self, count):
        if type(count) is not int or count < 0:
            raise ValueError("invalid work")
        if self.used + count > self.maximum:
            raise WorkLimitExceeded(f"request {count}, remaining {self.maximum - self.used}")
        self.used += count


class Job:
    """Single process per output directory; checkpoint only completed state transitions."""

    def __init__(self, directory, inputs, config):
        self.directory = Path(directory)
        self.path = self.directory / "checkpoint.json"
        self.token = identity({"inputs": inputs, "configuration": config})

    @contextmanager
    def locked(self):
        import fcntl
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "job.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def load(self):
        if not self.path.exists():
            return None
        checkpoint = json.loads(self.path.read_bytes())
        if checkpoint["identity"] != self.token or checkpoint["sha256"] != identity(checkpoint["state"]):
            raise ValueError("checkpoint identity or content mismatch")
        return checkpoint["state"]

    def save(self, state):
        atomic_json(self.path, {"identity": self.token, "sha256": identity(state), "state": state})

    def execute(self, operation):
        with self.locked():
            wall, cpu = monotonic(), process_time()
            previous = self.load()
            if previous and previous["status"] == "accepted":
                return previous
            try:
                output = operation(previous)
                state = {"status": "accepted", "output": output, "output_sha256": identity(output)}
            except WorkLimitExceeded as error:
                state = {"status": "rejected", "error": str(error)}
            except Exception as error:
                state = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
            if state["status"] != "accepted":
                progress = self.load()
                for key in ("online", "windows"):
                    if progress and key in progress:
                        state[key] = progress[key]
            state.update(wall_seconds=monotonic() - wall, cpu_seconds=process_time() - cpu)
            self.save(state)
            return state
