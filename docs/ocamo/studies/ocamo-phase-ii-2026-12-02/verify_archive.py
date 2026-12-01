"""Read-only verification of the Phase II public archive and optional mounted originals."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
A = ROOT / "line-a"
TEST = A / "test-sealed"
DEV = A / "development"
NUM = A / "numerical"
FORMAL = Path("results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11")
SEAL = FORMAL / "ocamo-phase-ii-closure-a-1796131867"
TRAIN = FORMAL / "ocamo-formal-a-1796069896"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def records(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def require(condition, description):
    if not condition:
        raise ValueError(description)


def close(actual, expected, label):
    require(abs(actual - expected) < 1e-10, label)


def metric(row, name):
    if name == "final_online_so3_deg":
        return row["online"]["final_so3_deg"]
    if name == "bank_so3_deg":
        return row["bank"]["so3_degrees"]
    side, field = {
        "signed_T40": ("construction", "correct"),
        "held_out_signed_T40": ("held_out", "correct"),
        "margin_p05_T40": ("construction", "low"),
        "odd_T40": ("held_out", "odd_error"),
        "even_T40": ("held_out", "even_error"),
        "response_error_T40": ("held_out", "response_error"),
    }[name]
    return row[side]["T40"][field]


def verify_public(bootstrap):
    for entry in read_json(ROOT / "MANIFEST.json")["files"]:
        path = ROOT / entry["path"]
        require(path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"], entry["path"])
    capture = read_json(A / "A_SEAL_INDEPENDENT_READBACK.json")
    freeze = read_json(TEST / "A_PRETEST_FREEZE.json")
    require(sha256(ROOT / "source/runtime/line-a-score/a_evaluate.py") == freeze["scoring_source_sha256"],
            "frozen scoring source")
    test = records(TEST / "track-frame-results.jsonl.gz")
    training = records(DEV / "train-update-history.jsonl.gz")
    model_ids = set(freeze["models_to_score"])
    require(len({r["track"] for r in test}) == len(test) == capture["verified_test_tracks"] == 108, "Test tracks")
    require({r["model"] for r in training} == model_ids and len(model_ids) == 31, "training model population")
    require(len({(r["model"], r["epoch"]) for r in training}) == len(training) == 31 * 30, "epoch coverage")
    require(all(len(r["train"]) == 84 for r in training), "update coverage")
    scenes = defaultdict(list)
    for r in test:
        require(set(r["results"]) == model_ids | {"Uniform", "NumericalOracle"}, r["track"])
        require(all(len(x["online"]["trace"]) == 40 for x in r["results"].values()), r["track"])
        scenes[r["identity"]["scene"]].append(r["results"])
    require(len(scenes) == 18 and all(len(x) == 6 for x in scenes.values()), "Test scene coverage")
    comparison = read_json(TEST / "A_test_SCIENTIFIC_COMPARISONS.json")
    for model, stats in comparison["models"].items():
        for name, expected in stats.items():
            values = [metric(r["results"][model], name) for r in test]
            close(mean(values), expected["mean"], name)
            close(median(values), expected["median"], name)
    for pair, stats in comparison["paired"].items():
        first, second = pair.split(" minus ")
        for name, expected in stats["metrics"].items():
            scene_values = [mean(metric(r[first], name) - metric(r[second], name) for r in scenes[s])
                            for s in sorted(scenes)]
            close(mean(scene_values), expected["mean"], pair + "/" + name)
            if bootstrap:
                import numpy as np
                rng = np.random.default_rng(expected["seed"])
                draws = rng.integers(0, len(scene_values), size=(expected["repeats"], len(scene_values)))
                interval = np.quantile(np.asarray(scene_values)[draws].mean(1), [.025, .975])
                for actual, reference in zip(interval, expected["ci95"], strict=True):
                    close(actual, reference, f"{pair}/{name} CI")
    m = read_json(NUM / "A_M_FREEZE.json")["windows"]
    m_analysis = read_json(NUM / "A_M_MARGIN_ANALYSIS.json")["window"]
    require(len(m) == 528 and set(m) == set(m_analysis), "M certificate coverage")
    require(all(m[k]["certificate"] == m_analysis[k]["certificate"] and
                m[k]["sha256"] == m_analysis[k]["sha256"] for k in m), "M certificate provenance")
    g = read_json(NUM / "A0_G0_PROGRESS.json")["jobs"]
    require(len(g) == 84 and all(r["status"] == "accepted" for r in g.values()), "G0 receipt coverage")
    with (NUM / "C-plus-final-frontier.csv").open(newline="") as stream:
        c = list(csv.DictReader(stream))
    require(len(c) == 10 and sum(x["status"] == "ITERATION_CAP" for x in c) == 7, "C+ frontier")
    print("PUBLIC PASS: 108 Test tracks, 33 result groups, 40 frames, 31 models, 78,120 updates, 528 M, 84 G0 receipts, 10 C+")
    if bootstrap:
        print("PUBLIC PASS: frozen Test scene bootstrap confidence intervals")


def verify_volume(volume, check_m):
    manifest = read_json(A / "A_SEAL_INDEPENDENT_READBACK.json")
    require(sha256(volume / SEAL / manifest["archive"]) == manifest["sha256"], "original Test seal")
    for entry in manifest["verified_weights"]:
        file = volume / TRAIN / "line-a" / Path(entry["path"]).name
        require(file.stat().st_size == entry["bytes"] and sha256(file) == entry["sha256"], file.name)
    if check_m:
        for entry in read_json(NUM / "A_M_FREEZE.json")["windows"].values():
            path = volume / Path(entry["path"]).relative_to("/workspace")
            require(sha256(path) == entry["sha256"], str(path))
    print("VOLUME PASS: original seal and 31 models" + (", plus all 528 M source receipts" if check_m else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", type=Path, help="existing authorized project volume mount")
    parser.add_argument("--verify-m-sources", action="store_true", help="rehash all original M receipts")
    parser.add_argument("--bootstrap", action="store_true", help="also verify confidence intervals with frozen NumPy")
    args = parser.parse_args()
    if args.verify_m_sources and args.volume is None:
        parser.error("--verify-m-sources requires --volume")
    verify_public(args.bootstrap)
    if args.volume:
        verify_volume(args.volume, args.verify_m_sources)
