"""Summarize recovered Validation populations using frozen scene pairing and budget definitions."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from statistics import mean

ROOT = Path("docs/ocamo/studies")
A = ROOT / "ocamo-phase-iii-geometric-selection/results/real-execution"
B = ROOT / "ocamo-phase-ii-2026-12-02/line-b-low-resource-supplement/results"


def quantified(values, probabilities=(.5,.95,.99)):
    x = sorted(values)
    if not x:
        return None
    def interpolate(p):
        index = (len(x)-1)*p
        i = int(index)
        return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(index-i)
    return [interpolate(p) for p in probabilities]


def read_data(path):
    with gzip.open(path, "rb") as stream:
        header = json.loads(next(stream))
        return header, [json.loads(row) for row in stream]


def content_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired(differences, seed):
    scenes = [mean(values) for _,values in sorted(differences.items()) if values]
    if not scenes:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0,len(scenes),size=(2000,len(scenes)))
    boot = np.asarray(scenes)[draws].mean(axis=1).tolist()
    return {"scene_count": len(scenes), "mean":mean(scenes), "ci95":quantified(boot,(.025,.975))}


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


b_file = B / "validation-supplement.jsonl.gz"
a_file = A / "stage-a-shared-banks-120.jsonl.gz"
feu_file = B / "validation-feu.jsonl.gz"
b_meta, b_rows = read_data(b_file)
f_meta, f_rows = read_data(feu_file)
a_meta, a_rows = read_data(a_file)
freeze = json.loads((B/"FREEZE.json").read_bytes())
assert b_meta["config_sha256"] == f_meta["config_sha256"] == freeze["config_sha256"]
assert len(b_rows) == 480 and len(f_rows) == 8 and len(a_rows) == 120
assert a_meta["stages"]["PROCESS_EXITED"]["exit"] == 0 and a_meta["stages"]["STAGE_COMPLETE"]["banks"] == 120
ord_to_scene = defaultdict(set)
for row in b_rows:
    ord_to_scene[row["ordinal"]].add(row["scene"])
assert set(ord_to_scene) == set(range(24)) and all(len(v)==1 for v in ord_to_scene.values())
orig_scene = {i:next(iter(s)) for i,s in ord_to_scene.items()}
assert list(Counter(orig_scene.values()).values()) == [6]*4
assert all(len({orig_scene[i] for i in range(j,j+6)})==1 for j in (0,6,12,18))
assert {(r["track"],r["frame"]) for r in a_rows} == {(t,f) for t in range(24) for f in (0,9,19,29,39)}
a_rollup = json.loads((A/"stage-a-validation-architecture-selection.json").read_bytes())
a_methods = a_rollup["scores"]
for bank in a_rows:
    assert set(bank["landscape"]["per_method"]) == set(a_methods)
a_pairs = {}
for method in a_methods:
    for ref in ("Uniform","Numerical Oracle","N0/21"):
        if method==ref:
            continue
        result = {}
        for metric in ("success_0p5","so3_deg","competitive_far","far_minus_near"):
            diffs = defaultdict(list)
            for row in a_rows:
                def value(arm):
                    m = row["landscape"]["per_method"][arm]
                    return int(m["success"]["0.5"]) if metric=="success_0p5" else m[metric]
                diffs[orig_scene[row["track"]]].append(value(method)-value(ref))
            result[metric] = paired(diffs,20261130)
        a_pairs[f"{method} vs {ref}"] = result
dump(A/"stage-a-shared-validation-scene-analysis.json",{
    "coverage":{"scenes":4,"trajectories":24,"frames_per_track":5,"banks":120},
    "archive_sha256":content_hash(a_file), "selection":a_rollup["direct_preference"],
    "status":"STAGE_A_VALIDATION_ONLY", "scores":a_methods,"pairs":a_pairs,
    "bootstrap":{"unit":"scene", "draws":2000, "seed":20261130, "rng":"NumPy default_rng","version":np.__version__}
})


def horizon(row):
    f = row["trace"][-1]
    return f["available_time"]+f["slot_allowance"]


def recover(row, k):
    t = row["stable"][k]
    return min(horizon(row),t) if t is not None else horizon(row)


def summary(rows):
    frames = [frame for row in rows for frame in row["trace"]]
    assert len(frames)==40*len(rows)
    first = [r for r in frames if r.get("first_candidate_wall_s") is not None]
    fresh = [r for r in frames if r["fresh_output"]]
    changed = [r for r in fresh if r.get("candidate_changed")]
    rates = {}
    for k in ("0.5","1.0","2.0"):
        rates[k] = {"stable":sum(r["stable"][k] is not None for r in rows),
                    "restricted_mean_s":mean(recover(r,k) for r in rows)}
    return {"tracks":len(rows),"frames":len(frames),"fresh":len(fresh),"changed":len(changed),
            "geometric_improvements":sum(r["geometric_improvement_deg"]>0 for r in changed),
            "slot_overruns":sum(r["slot_overrun"] for r in frames),
            "quota_boundaries":sum(r.get("quota_boundary",False) for r in frames),
            "arrival_misses":sum(r["deadline_miss"] for r in frames),
            "loss_calls":sum(r.get("frame_evaluations",0) for r in frames),
            "derivative_calls":sum(r.get("derivative_frames",0) for r in frames),
            "objective_cpu_s":sum(r.get("objective_cpu_s",0) for r in frames),
            "derivative_cpu_s":sum(r.get("derivative_cpu_s",0) for r in frames),
            "trust_model_solve_cpu_s":sum(r.get("trust_model_solve_cpu_s",0) for r in frames),
            "first_changed_candidate_wall_s":quantified(r["first_changed_candidate_wall_s"] for r in frames
                                                       if r.get("first_changed_candidate_wall_s") is not None),
            "archive_preparation_s":quantified(r["prep_seconds"] for r in rows),
            "kernel_ready_replay_s":quantified(r["replay_seconds"] for r in rows),
            "prepared_end_to_end_s":quantified(r["end_to_end_prepared_replay_s"] for r in rows),
            "cpu_s":sum(r.get("total_optimizer_cpu_s",0) for r in frames),
            "frames_with_optimizer_trace":sum("total_optimizer_cpu_s" in r for r in frames),
            "observed_frame_cpu_fraction":sum(r["worker_cpu_seconds"] for r in frames)/sum(r["physical_period_s"] for r in frames),
            "first_candidate_wall_s":quantified(r["first_candidate_wall_s"] for r in first),
            "first_candidate_loss_calls":quantified(r["objectives_before_first"] for r in first),
            "first_candidate_derivative_calls":quantified(r["derivatives_before_first"] for r in first),
            "new_output_latency_s":quantified(r["output_latency"] for r in fresh),
            "final_so3_deg":quantified(r["final_so3_deg"] for r in rows if r["final_so3_deg"] is not None),
            "no_final_output_tracks":sum(r["final_so3_deg"] is None for r in rows),"recovery":rates}


groups = defaultdict(dict)
for row in b_rows+f_rows:
    t,s,a = row["ordinal"],row["slot"],row["arm"]
    assert t not in groups[s,a] and row["scene"] == orig_scene[t]
    assert row["partition"] == "validation" and len(row["trace"])==40
    if s=="7-loss-feu":
        assert max(f["attempted_loss_calls"] for f in row["trace"])<=7
    groups[s,a][t] = row
metrics, paired_b = {}, {}
for (slot,arm), rows in sorted(groups.items()):
    expected = 2 if slot=="7-loss-feu" else 24
    assert set(rows)==set(range(expected))
    label = f"{slot}/{arm}"
    metrics[label] = summary(list(rows.values()))
    reference=groups.get((slot,"current--SchaulFixed"))
    if not reference or arm=="current--SchaulFixed" or slot=="7-loss-feu":
        continue
    pairs=defaultdict(lambda:defaultdict(list))
    for i,r in rows.items():
        u=reference[i]
        scene=r["scene"]
        pairs["stable_0p5"][scene].append(int(r["stable"]["0.5"] is not None)-int(u["stable"]["0.5"] is not None))
        pairs["restricted_time_s"][scene].append(recover(r,"0.5")-recover(u,"0.5"))
        if r["final_so3_deg"] is not None and u["final_so3_deg"] is not None:
            pairs["final_so3_deg"][scene].append(r["final_so3_deg"]-u["final_so3_deg"])
    paired_b[label] = {k:paired(v,20261202) for k,v in pairs.items()}
dump(B/"supplement-validation-stage-analysis.json",{
    "coverage":{"validation":480,"validation_feu":8,"scenes":4,"tracks":24,"historical_test":None},
    "freeze":freeze,"sha256":{"validation":content_hash(b_file),"validation_feu":content_hash(feu_file)},
    "groups":metrics,"scene_pairs_vs_fixed_sgd":paired_b,
    "bootstrap":{"unit":"scene","draws":2000,"seed":20261202,"rng":"NumPy default_rng","version":np.__version__},
    "limitations":["Analytical Trust high-share columns are separately attributed; no unmatched high-share comparison is inferred.",
                   "FEU control has 2 trajectories and is descriptive.",
                   "Historical Test data and final count are pending original-volume readback."]
})
