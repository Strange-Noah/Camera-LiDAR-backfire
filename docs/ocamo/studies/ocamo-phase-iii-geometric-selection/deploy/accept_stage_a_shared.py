"""Validate all frozen Stage A shared-bank cells and rank direct-weight representatives."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys


FRAMES = (0, 9, 19, 29, 39)
DIRECT = ("N0", "N1-medium", "N2")


def accepted_banks(sources, shortlist):
    coverage = {(t, f) for t in range(24) for f in FRAMES}
    locked = {
        f"{arch}/{epoch:02}": shortlist["probes"][arch][str(epoch)]["checkpoint_sha256"]
        for arch, roles in shortlist["roles"].items()
        for epoch in roles.values()
    }
    grouped = defaultdict(list)
    receipts = []
    for raw in sources:
        bank = json.loads(raw)
        key = (bank["track"], bank["frame"])
        if key not in coverage or bank["checkpoint_hashes"] != locked:
            raise ValueError(f"duplicate, out-of-population or wrong model identity at {key}")
        coverage.remove(key)
        landscape = bank["landscape"]
        scores = landscape["per_method"]
        if set(scores) != set(locked) | {"Uniform", "Numerical Oracle"}:
            raise ValueError(f"missing matched score column at {key}")
        if len(landscape["candidates"]) != len(landscape["losses"]):
            raise ValueError(f"unaligned common landscape at {key}")
        receipts.append({"track": key[0], "frame": key[1], "sha256": sha256(raw).hexdigest(),
                         "search_seconds": landscape["wall"], "inference_seconds": bank["inference_s"],
                         "candidate_count": len(landscape["candidates"])})
        for method, metrics in scores.items():
            p = bank["probes"][method]
            grouped[method].append({
                "degenerate": p["true_effective_mass"] == 0 or p["held_out"]["unresolved"] == 1,
                "held_out": p["held_out"]["correct"],
                "hard_minimum": p["held_out"]["hard_minimum"],
                "p05": p["held_out"]["p05"],
                "success_0p5": metrics["success"]["0.5"],
                "so3_deg": metrics["so3_deg"],
                "far_gap": metrics["far_minus_near"],
                "competitive_far": metrics["competitive_far"],
                "tie_extent_deg": metrics["max_tie_error"],
            })
    if coverage:
        raise ValueError(f"{len(coverage)} of the 120 shared banks are missing")
    return grouped, receipts


def report(sources, shortlist):
    groups, receipts = accepted_banks(sources, shortlist)
    scores = {}
    for label, rows in groups.items():
        scores[label] = {key: mean(r[key] for r in rows) for key in rows[0]}
        scores[label]["median_far_gap"] = median(r["far_gap"] for r in rows)
    admissible = {}
    for label in scores:
        if "/" not in label:
            continue
        arch, epoch = label.split("/")
        probes = shortlist["probes"][arch][str(int(epoch))]
        if probes["invalid_frames"] == 0 and probes["degenerate_frames"] < 960:
            admissible[label] = probes

    def order(label):
        counts = admissible[label]
        score = scores[label]
        arch, epoch = label.split("/")
        return (counts["degenerate_frames"], -score["success_0p5"], score["competitive_far"],
                -score["median_far_gap"], -score["held_out"], -score["hard_minimum"], -score["p05"],
                DIRECT.index(arch) if arch in DIRECT else len(DIRECT), int(epoch))

    winners = {}
    for arch in shortlist["roles"]:
        candidates = [x for x in admissible if x.startswith(arch + "/")]
        if candidates:
            winners[arch] = min(candidates, key=order)
    direct = sorted((winner for arch, winner in winners.items() if arch in DIRECT), key=order)
    result = {"status": "STAGE_A_SHARED_EVALUATED", "banks": receipts, "scores": scores,
              "direct_preference": direct, "representatives": winners,
              "historical_test_used": False}
    if direct:
        reference = direct[0].split("/")[0]
        resolver = Path(__file__).with_name("resolve_stage_v_matrix.py")
        stage_v = json.loads(subprocess.check_output([sys.executable,str(resolver),reference],timeout=15))
        result.update(stage_v_eligibility=stage_v,
                      conditions=stage_v["conditions"],
                      stage_v_execution_status="PENDING_REAL_BUDGET_AND_CACHE_ADMISSION")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_banks", type=Path)
    parser.add_argument("shortlist", type=Path)
    args = parser.parse_args()
    with gzip.open(args.raw_banks, "rb") as f:
        header = json.loads(next(f))
        if header["format"] != "Stage A shared banks" or header["banks"] != 120:
            raise ValueError("expected the complete shared-bank archive")
        print(json.dumps(report(f, json.loads(args.shortlist.read_bytes())), indent=2, allow_nan=False))
