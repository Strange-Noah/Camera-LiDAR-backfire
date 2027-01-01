"""Screen 01 secondary analysis. Default: verified GitHub tables. --r2: GET-only, in memory."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "screen" / "results"
RECEIPT = "534881b27c61746ee5821548a26e6cb33f99d9b36cdcd42cdddc983b8a2712c6"
SOURCE = "2c35ed56f7a30064edfc84aa8e5e7723b876d0c6"
GROUPS = ("original", "0.5", "5")
ARMS = ("current_direct", "past_direct", "mean", "rank", "medoid", "past", "all")
LIMIT = 1 + 1e-8


def check(ok, label):
    if not ok:
        raise ValueError(label)


def match(data, record):
    check(len(data) == record["bytes"] and
          hashlib.sha256(data).hexdigest() == record["sha256"], "asset mismatch")
    return data


def public():
    raw = (ROOT / "verification.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == RECEIPT, "receipt mismatch")
    receipt = json.loads(raw)

    def load(name):
        data = match((ROOT / name).read_bytes(), receipt["files"][name])
        return list(csv.DictReader(io.StringIO(data.decode()))) if name.endswith(".csv") else json.loads(data)

    events = [x for x in load("events.csv") if x["group"] in GROUPS]
    check(len(events) == len({(x["arm"], x["group"], x["track"]) for x in events}) == 576, "events")
    covered = {x["track"]: int(x["covered"]) for x in load("coverage.csv") if x["group"] == "original"}
    centers = [x for x in load("centers.csv") if x["version"] == "strict"]
    controls = [x for x in load("controls.csv") if x["scale"] == "full" and x["group"] == "5"]

    def stats(rows):
        delta = [float(x["A"]) - float(x["initial"]) for x in rows]
        return dict(n=len(rows), **{k: mean(float(x[k]) for x in rows) for k in ("initial", "A", "E")},
                    delta_A=mean(delta), median_delta_A=median(delta),
                    improved_A=sum(d < -1e-8 for d in delta),
                    **{k: sum(int(x[k]) for x in rows) for k in ("moves", "harm")},
                    outcomes=dict(Counter(x["reason"] for x in rows)))

    result = {}
    for arm in ARMS:
        subset = [x for x in events if x["arm"] == arm]
        result[arm] = {g: stats([x for x in subset if x["group"] == g]) for g in GROUPS}
        result[arm]["far"] = stats([x for x in subset if x["group"] != "0.5"])
        if arm == "past_direct":
            for c in (0, 1):
                result[arm]["original_H" + str(c)] = stats([x for x in subset
                    if x["group"] == "original" and covered[x["track"]] == c])
    result["F4"] = {}
    for cat in ("G", "0.01", "0.5", "2", "5", "blind_competitor"):
        rows = [x for x in centers if x["category"] == cat]
        result["F4"][cat] = dict(n=len(rows), **{k: mean(float(x[k]) for x in rows)
            for k in ("mass", "both", "at_G", "local_change", "local_to_Z")})
    result["anchor_5"] = {}
    for method in ("full_G", "past", "current", "equal"):
        col = "equal" if method == "equal" else "selected"
        errors = [float(x[col]) for x in controls if x["method"] == ("full_G" if method == "equal" else method)]
        check(len(errors) == 12, "anchor count")
        result["anchor_5"][method] = dict(error=mean(errors), hit=sum(e <= LIMIT for e in errors))
    result["nonfirst_H_delta"] = {
        x["group"] + "/H_" + x["method"] + "-all": float(x["paired_mean"])
        for x in load("windows.csv") if x["window"] == "nonfirst" and x["area"] == "pooled"
        and x["method"] in ("mean", "rank", "medoid") and int(x["paired_n"]) == 468}
    check(len(result["nonfirst_H_delta"]) == 9, "window coverage")
    return result, load("r2.json")


def fixed_tasks(ref):
    import boto3
    client = boto3.Session(profile_name="r2-ocamo").client(
        "s3", region_name="auto", endpoint_url=os.environ["OCAMO_ENDPOINT"])

    def fetch(key, record):
        with client.get_object(Bucket="ocamo-research", Key=key)["Body"] as response:
            return match(response.read(), record)

    registry = json.loads(fetch(ref["key"], ref))
    prefix = registry["prefix"]
    check(registry["source"] == SOURCE and ref["key"].startswith(prefix + "delivery/"), "source")
    for k, group in enumerate(GROUPS):
        for i in range(72, 84):
            label = f"fixed-{i}-{k}"
            key = "tasks/" + label + ".json.gz"
            raw = fetch(prefix + key, registry["objects"][key])
            x = json.loads(gzip.decompress(raw))
            t = x["task"]
            sign = ("+x", "-x", "+y", "-y", "+z", "-z")[(i-72) % 6]
            check(t["id"] == label and t["kind"] == "fixed" and t["track"] == i
                  and t["event"] == (group if not k else group + sign), "task identity")
            yield group, x


def trace_stats(loop):
    tr, m = loop["trace"], loop["metrics"]
    check([a["frame"] for a in tr] == list(range(40)), "frame order")
    fresh = [a for a in tr if a["delivery"] is not None and a["delivery"] < m["H"]]
    moves = [a for a in fresh if a["kind"] == "MOVE"]
    check(len(fresh) == m["fresh"] and len(moves) == m["moves"], "moves")
    inside = [a for a in moves if a["before_error"] <= LIMIT]
    outside = [a for a in moves if a["before_error"] > LIMIT]
    de = [a["error"] - a["before_error"] for a in outside]
    exits = sum(a["error"] > LIMIT for a in inside)
    check(exits == m["exits"], "exits")
    return dict(moves=len(moves), inside_moves=len(inside), exits=exits, outside_moves=len(outside),
                outside_improved=sum(d < -1e-8 for d in de), outside_delta=sum(de),
                outside_entered=sum(a["error"] <= LIMIT for a in outside),
                ever_inside=int(any(a["error"] <= LIMIT for a in fresh)))


def analyze(tasks):
    masses, pairs, transitions = defaultdict(list), defaultdict(list), defaultdict(Counter)
    for group, x in tasks:
        scene = {12: "S1", 13: "S2"}[x["scene"]]
        records = x["static"]["records"]
        check([a["frame"] for a in records] == list(range(40)), "static frames")
        for arm in ARMS:
            row = trace_stats(x["loops"][arm])
            for scope in (scene, "pooled"):
                transitions[f"{scope}/{group}/{arm}"].update(row)
        differences = defaultdict(list)
        for a in records[1:]:
            ref = a["reference"]
            differences["D_past-current"].append(ref["past"]["direct"] - ref["current"]["direct"])
            for method in ("mean", "rank", "medoid"):
                differences["H_" + method + "-all"].append(a["temporal"][method] - a["methods"]["all"]["error"])
        for key, values in differences.items():
            for scope in (scene, "pooled"):
                pairs[f"{scope}/{group}/{key}"].append(mean(values))
        if group == "original":
            per_frame = defaultdict(list)
            for row in records[19]["study"]:
                name = row["center"]
                cat = next((s for s in ("0.01", "0.5", "2", "5") if name.startswith(s)), name)
                v = row["variants"]["strict"]
                check(v["accepted"], "QP")
                values = [row["q_mass"], v["mass"], v["weighted_mass_on_q"], v["unweighted_mass_on_wq"]]
                check(all(math.isfinite(z) and 0 <= z <= 1+1e-8 for z in values), "mass")
                check(values[0]+1e-8 >= values[3] and values[1]+1e-8 >= values[2], "top support")
                per_frame[cat].append(values)
            for cat, rows in per_frame.items():
                check(len(rows) == (6 if cat in ("0.01", "0.5", "2", "5") else 1), "directions")
                for scope in (scene, "pooled"):
                    masses[f"{scope}/{cat}"].append(list(map(mean, zip(*rows))))
    check(len(pairs) == 36 and len(transitions) == 63 and len(masses) == 30, "groups")
    check(all(len(rows) == (12 if key.startswith("pooled/") else 6)
              for table in (pairs, masses) for key, rows in table.items()), "paired tracks")
    labels = ("q_on_q", "wq_on_wq", "wq_on_q", "q_on_wq")
    return dict(mass={k: dict(zip(labels, map(mean, zip(*rows)))) for k, rows in masses.items()},
                track_delta_deg={k: dict(n=len(v), avg=mean(v), med=median(v), improved=sum(d < -1e-8 for d in v))
                                 for k, v in pairs.items()}, transitions=dict(transitions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r2", action="store_true", help="read the registry and 36 frozen task outputs")
    args = parser.parse_args()
    report, reference = public()
    summary = {"github": report}
    if args.r2:
        extra = analyze(fixed_tasks(reference))
        for cat, row in report["F4"].items():
            check(abs(extra["mass"]["pooled/"+cat]["wq_on_wq"] - row["mass"]) < 1e-7, "mass parity")
        for arm in ARMS:
            for g in GROUPS:
                check(report[arm][g]["moves"] == extra["transitions"][f"pooled/{g}/{arm}"]["moves"], "move parity")
        for name, d in report["nonfirst_H_delta"].items():
            check(abs(extra["track_delta_deg"]["pooled/" + name]["avg"] - d) < 1e-7, "fixed H parity")
        summary["r2"] = extra
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
