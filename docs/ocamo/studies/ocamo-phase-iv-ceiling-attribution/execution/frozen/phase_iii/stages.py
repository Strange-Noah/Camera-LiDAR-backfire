"""Fail-closed admission report for the frozen experimental dependency graph."""
import argparse
import hashlib
import json
from pathlib import Path

STAGES = {
    "synthetic": (),
    "mount_and_budget": ("synthetic",),
    "a_i_pilot": ("mount_and_budget",),
    "a_i_validation": ("a_i_pilot",),
    "teacher_freeze": ("a_i_validation",),
    "descriptor_diagnostics": ("teacher_freeze",),
    "full_frame_fit": ("teacher_freeze",),
    "architecture_freeze": ("descriptor_diagnostics", "full_frame_fit"),
    "formal_train": ("architecture_freeze",),
    "final_freeze": ("formal_train",),
    "historical_test": ("final_freeze",),
    "online_validation": ("final_freeze",),
    "scientific_summary": ("historical_test", "online_validation"),
    "public_archive_readback": ("scientific_summary",),
}


def inspect(root, config_path):
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    result = {}
    digests = {}
    for stage, requirements in STAGES.items():
        path = root / f"{stage}.json"
        prerequisites = {key:digests[key] for key in requirements if key in digests}
        if len(prerequisites)!=len(requirements):
            result[stage] = "BLOCKED_BY_DEPENDENCY"
            continue
        if not path.exists():
            result[stage] = "PENDING"
            continue
        payload = path.read_bytes()
        d=json.loads(payload)
        if d.get("config_sha256")!=config_sha or d.get("dependencies")!=prerequisites or d.get("stage")!=stage:
            result[stage]="IDENTITY_MISMATCH"
            continue
        if d.get("status")!="accepted":
            result[stage]="NOT_ACCEPTED"
            continue
        evidence=d.get("outputs",[])
        if not evidence or any(
            not (root/item["path"]).resolve().is_relative_to(root.resolve()) or
            hashlib.sha256((root/item["path"]).read_bytes()).hexdigest()!=item["sha256"] for item in evidence
        ):
            result[stage]="CHECKSUM_MISMATCH"
            continue
        result[stage]="ACCEPTED"
        digests[stage]=hashlib.sha256(payload).hexdigest()
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt_root",type=Path)
    cli.add_argument("--config",type=Path,default=Path("CONFIG.json"))
    args=cli.parse_args()
    print(json.dumps(inspect(args.receipt_root,args.config),indent=2))
