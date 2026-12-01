"""Matched-scene analysis of the full 480-frame core receipt capsule."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("input",type=Path)
args=parser.parse_args()
with gzip.open(args.input,"rt") as f:
    header=json.loads(next(f))
    rows=[json.loads(x) for x in f]
assert header["stage"]=="core" and len(rows)==480
groups=np.array([int(x["original_relative_path"].split("/")[-3]) for x in rows])
assert len(Counter(groups))==12 and set(Counter(groups).values())=={40}
scenes=sorted(set(groups))
data=[x["result"] for x in rows]
labels=["Uniform","Oracle","M","D2","D3","D4"]
construct={}
held={}
def summary(method,label):
    return {k:mean(row["probes"][method][label][k] for row in data)
          for k in ("correct","wrong","unresolved","hard_minimum","p05","mean_abs_signed_loss")}
for method in labels:
    construct[method]=summary(method,"construction")
    held[method]=summary(method,"held_out")
draw=np.random.default_rng(20261130).integers(len(scenes),size=(2000,len(scenes)))
contrasts={}
for method,baseline in (("M","Oracle"),("D2","M"),("D3","M"),("D4","M")):
    results={}
    for axis in ("construction","held_out"):
        for metric in ("correct","hard_minimum","p05"):
            dist=np.array([row["probes"][method][axis][metric]-row["probes"][baseline][axis][metric] for row in data])
            cluster=np.array([dist[groups==s].mean() for s in scenes])
            results[f"{axis}_{metric}"]={"mean":float(cluster.mean()),
                          "ci95":np.quantile(cluster[draw].mean(1),[.025,.975]).tolist()}
    contrasts[f"{method}-{baseline}"]=results
interior={}
for tolerance in ("1e-08","1e-06","0.0001"):
    probe=[row["interior"][tolerance] for row in data]
    interior[tolerance]=dict(
       median_count=float(np.median([q["interior_count"] for q in probe])),
       max_count=max(q["interior_count"] for q in probe),
       mean_mass=mean(q["interior_mass"] for q in probe),
       mean_constraint_absolute_share=mean(mean(q["interior_share"]) for q in probe),
       median_hard_minimum_without_interior=float(np.median([q["without_interior_margin"] for q in probe])),
       changed_weak_probe=sum(q["without_interior_weak"]!=int(np.argmin(r["lp"]["signed_response"]))
                              for q,r in zip(probe,data,strict=True)))
print(json.dumps(dict(frames=480,independent_train_scenes=12,construction=construct,held=held,
        scene_paired_contrasts=contrasts,interior=interior,
        certificate_max_gap=max(r["lp"]["gap"] for r in data),
        original_certificates_with_checked_candidate=sum(r["existing_certificate"] is not None for r in data),
        binary_strict_certified={k:sum(r["binary_delta"][k]["strict_positive_certificate"] for r in data)
                                 for k in ("D2","D3","D4")}),indent=2))
