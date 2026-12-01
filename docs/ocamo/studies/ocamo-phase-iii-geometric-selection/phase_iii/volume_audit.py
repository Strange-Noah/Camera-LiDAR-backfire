"""Inspect Phase II original receipts on an already authorized read-only volume mount."""
import argparse
import hashlib
import json
from pathlib import Path

FORMAL = Path("results/phase-ii-formal/ocamo-phase-ii-formal-1796049877")
V11 = FORMAL / "efficiency-v11"
A_FORMAL = V11 / "ocamo-formal-a-1796069896"
VALIDATION = V11 / "ocamo-phase-ii-final-a-1796128525"
ORIGINAL = Path("/workspace")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_packets(paths, expected):
    records = []
    for path in paths:
        if path.name != "checkpoint.json":
            raise ValueError(path.name)
        record = json.loads(path.read_bytes())
        state = record["state"]
        if state["status"] != "accepted" or not state.get("output_sha256"):
            raise ValueError(f"unaccepted checkpoint {path}")
        payload=state["output"]
        from phase_ii.common import identity
        if identity(state) != record["sha256"] or identity(payload) != state["output_sha256"]:
            raise ValueError(f"checkpoint output identity mismatch: {path}")
        records.append(dict(path=str(path), bytes=path.stat().st_size, sha256=checksum(path),
                            output_sha256=state["output_sha256"]))
    if len(records) != expected:
        raise ValueError(f"read {len(records)} checkpoint files, expected {expected}")
    return records


def find_weight_values(obj):
    """Conservative: identify possible payloads without equating them with aligned weights."""
    if isinstance(obj, dict):
        result = []
        for key, value in obj.items():
            if key.lower() in {"weights", "weight", "w", "primal_weights", "weight_path", "weights_sha256"}:
                result.append(key)
            elif isinstance(value, dict):
                result.extend(find_weight_values(value))
        return result
    return []


def audit_m(volume, inventory):
    raw=json.loads(inventory.read_bytes())["windows"]
    output={}
    for k, entry in raw.items():
        track, begin, end = map(int,k.split("-"))
        if end-begin != 1:
            continue
        path=volume / Path(entry["path"]).relative_to(ORIGINAL)
        if checksum(path)!=entry["sha256"]:
            raise ValueError(f"original M source checksum mismatch {k}")
        source=json.loads(path.read_bytes())
        possible=find_weight_values(source)
        nearby=sorted(p.name for p in path.parent.iterdir() if p.suffix in {".npz",".npy",".pt",".safetensors"})
        output[k]=dict(track=track, begin=begin, source_sha256=entry["sha256"],
                       weight_recovery="manual_alignment_needed" if possible or nearby else "no_inline_or_adjacent_weight_found",
                       possible_weight_fields=sorted(set(possible)), adjacent_candidate_files=nearby)
    if len(output)!=480:
        raise ValueError("original M single-frame inventory does not match frozen population")
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("volume",type=Path)
    cli.add_argument("--m-inventory",required=True,type=Path)
    args=cli.parse_args()
    root=args.volume.resolve(strict=True)
    if not (root/FORMAL).is_dir():
        cli.error("specified path is not the original project volume mount")
    result=dict(g0=audit_packets(sorted((root/A_FORMAL/"a-numerical-g0").glob("*/*/checkpoint.json")),84),
                validation=audit_packets(sorted((root/VALIDATION/"a-evaluation/validation").glob("*/checkpoint.json")),24),
                m=audit_m(root,args.m_inventory))
    print(json.dumps(result,indent=2))
