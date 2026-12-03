"""Recover Stage A checkpoint roles from existing Train and Validation receipts."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean


def collect(sources):
    training = defaultdict(list)
    validation = defaultdict(list)
    coverage = Counter()
    seen = set()
    for path in sources:
        with gzip.open(path, "rt") as source:
            next(source)
            for line in source:
                row = json.loads(line)
                kind = row["kind"]
                if kind == "hot_train_epoch02":
                    continue  # The complete epoch-2 archive carries the authoritative copy.
                epoch = row["epoch"] if "epoch" in row else 1
                kind = kind.removesuffix("_epoch01")
                key = (row["architecture"], epoch)
                ordinal = int(row.get("track_ordinal", row.get("ordinal")))
                identity = (key, kind, ordinal)
                if identity in seen:
                    raise ValueError(f"duplicate record {identity}")
                seen.add(identity)
                coverage[key, kind] += 1
                record = row.get("data", row.get("result"))
                if kind == "train":
                    training[key].append(record["loss"])
                elif kind == "validation":
                    if len(record) != 40:
                        raise ValueError(f"incomplete validation track {identity}")
                    validation[key].extend({
                        "degenerate": f["true_effective_mass"] == 0 or f["held_out"]["unresolved"] == 1,
                        "invalid": not math.isfinite(f["mass_residual"]) or f["mass_residual"] > 1e-7,
                        "correct": f["held_out"]["correct"],
                        "hard_min": f["held_out"]["hard_minimum"],
                        "p05": f["held_out"]["p05"],
                    } for f in record)
                else:
                    raise ValueError(f"unrecognized receipt {kind}")
    return training, validation, coverage


def shortlist(source, inventory):
    train, validation, coverage = collect(source)
    choices, details = {}, {}
    if set(inventory) != {"N0", "N1-medium", "N2", "N3"}:
        raise ValueError("incomplete Stage A architecture population")
    for arch, identities in inventory.items():
        if [r["epoch"] for r in identities] != list(range(1, 31)):
            raise ValueError(f"incomplete checkpoint coverage for {arch}")
        data = {}
        for record in identities:
            epoch = record["epoch"]
            key = (arch, epoch)
            if (coverage[key, "train"], coverage[key, "validation"]) != (84, 24):
                raise ValueError(f"incomplete frozen Train/Validation population for {key}")
            val = validation[key]
            data[epoch] = {
                "checkpoint_sha256": record["checkpoint_sha256"],
                "train_loss": mean(train[key]),
                "invalid_frames": sum(x["invalid"] for x in val),
                "degenerate_frames": sum(x["degenerate"] for x in val),
                "held_out_correct": mean(x["correct"] for x in val),
                "mean_hard_minimum": mean(x["hard_min"] for x in val),
                "mean_p05": mean(x["p05"] for x in val),
            }
        def geometry_order(epoch):
            d = data[epoch]
            return (d["invalid_frames"], d["degenerate_frames"], -d["held_out_correct"],
                    -d["mean_hard_minimum"], -d["mean_p05"], epoch)
        choices[arch] = {
            "best": min(data, key=geometry_order),
            "latest": max(data),
            "lowest_training_loss": min(data, key=lambda e: (data[e]["train_loss"], e)),
        }
        details[arch] = data
    return choices, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    choices, details = shortlist(args.archives, json.loads(args.inventory.read_bytes()))
    print(json.dumps({"roles": choices, "probes": details,
                      "status": "shortlist_only_shared_search_required"}, indent=2, allow_nan=False))
