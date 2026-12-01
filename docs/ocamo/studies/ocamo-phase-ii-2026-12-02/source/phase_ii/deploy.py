"""Read-only preflight for a staged Phase II candidate and an existing CPU runtime."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from .common import PROTOCOL, file_digest, identity

REPOSITORY = "https://github.com/Strange-Noah/Camera-LiDAR-backfire"


def source_head(checkout):
    output = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    )
    return output.strip()


def candidate_files(root):
    root = Path(root)
    for folder in ("phase_ii", "tests"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                if path.is_symlink():
                    raise ValueError(f"unexpected symlink: {path}")
                yield path
    for name in ("PROTOCOL.md", "requirements-cloud.txt", "pilot.sh"):
        yield root / name


def inventory(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): file_digest(p) for p in candidate_files(root)}


def check(root, checkout, archive_root):
    from .archive import Archive, read_json

    root = Path(root)
    config = json.loads((PROTOCOL / "config.json").read_bytes())
    commit = source_head(checkout)
    if commit != config["base_commit"]:
        raise ValueError(f"checkout HEAD is {commit} instead of frozen {config['base_commit']}")
    source_paths = ["ocamo/full_method/core.py", "ocamo/optimization/objective.py",
                    "ocamo/optimization/online.py"]
    for file in source_paths:
        payload = subprocess.check_output(["git", "-C", str(checkout), "show", f"HEAD:{file}"])
        if (Path(checkout) / file).read_bytes() != payload:
            raise ValueError(f"modified dependency in frozen checkout: {file}")
    source_manifest = json.loads((root / "DEPLOYMENT_MANIFEST.json").read_bytes())
    files = inventory(root)
    if source_manifest["files"] != files or source_manifest["candidate_sha256"] != identity(files):
        raise ValueError("deployment manifest does not match current candidate")
    required = dict(
        line.split("==")
        for line in (root / "requirements-cloud.txt").read_text().splitlines()
        if line and not line.startswith("#")
    )
    observed = {name: importlib.metadata.version(name) for name in required}
    if required != observed:
        raise ValueError(f"dependency versions differ: {observed}")
    archive = Archive(archive_root)
    auxiliary = Path(config["auxiliary_archive"])
    sibling_hash = "5fc9de3b81ab905a810db3cb1208b6ca0e6f612174d2adedd06870fdbdecd3f2"
    auxiliary_rows = read_json(auxiliary / ".manifest.json")
    auxiliary_receipt = read_json(auxiliary / ".complete.json")
    if (file_digest(auxiliary / ".manifest.json") != sibling_hash
        or auxiliary_receipt["manifest_sha256"] != sibling_hash
        or len(auxiliary_rows) != 1113
        or sum(row["bytes"] for row in auxiliary_rows) != 2067734279):
        raise ValueError("supplemental historical evidence receipt mismatch")
    if not all((folder / ".verified.jsonl").is_file() for folder in (archive.root, auxiliary)):
        raise ValueError("archived content verification record missing")
    return {"status": "PREFLIGHT-PASS", "python": sys.version.split()[0],
            "checkout": commit, "dependencies": observed,
            "candidate_sha256": identity(files), "archive_manifest_members": len(archive.files),
            "supplemental_archive_members": len(auxiliary_rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(PROTOCOL.parents[1], args.checkout, args.archive), indent=2))


if __name__ == "__main__":
    main()
