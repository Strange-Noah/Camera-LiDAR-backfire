"""Aggregate release-safe replay rows. Separate quotas, slots and physical deadlines."""
from collections import defaultdict
import gzip
import json
from math import floor
from pathlib import Path
import sys

def quantile(values, q):
    if not values:
        return None
    data = sorted(values)
    point = (len(data)-1)*q
    i = floor(point)
    return data[i] + (point-i)*(data[min(i+1,len(data)-1)]-data[i])

def add_file(path):
    groups = defaultdict(list)
    with gzip.open(path,"rt") as f:
        header = json.loads(next(f))
        for line in f:
            row = json.loads(line)
            groups[row["partition"],row["slot"],row["method"]].append(row)
    rows = []
    for (part,slot,method),replays in sorted(groups.items()):
        frame=[t for r in replays for t in r["trace"]]
        assert len(frame)==40*len(replays)
        latency=[x["output_latency"]*1000 for x in frame if x.get("fresh_output") and x.get("output_latency") is not None]
        time_slot=sum(x["slot_allowance"] for x in frame)
        cpu_time=sum(x["worker_cpu_seconds"] for x in frame)
        rows.append(dict(partition=part,slot=slot,method=method,replays=len(replays),frames=len(frame),
                         fresh_outputs=len(latency),latency_ms_p50_p95_p99=[quantile(latency,q) for q in (.5,.95,.99)],
                         full_budget_seconds=time_slot,worker_cpu_seconds=cpu_time,
                         worker_cpu_to_slot_total=cpu_time/time_slot,
                         frame_evaluations=sum(t.get("frame_evaluations",0) for t in frame),
                         physical_frozen_objective_f_e_u=sum(t.get("physical_FEU",0) for t in frame),
                         intra_frame_steps=sum(t.get("intra_frame_steps",0) for t in frame),
                         quota=sum(r["metrics"]["quota_boundaries"] for r in replays),
                         slot_overrun=sum(r["metrics"]["slot_overruns"] for r in replays),
                         deadline=sum(r["metrics"]["next_arrival_misses"] for r in replays)))
    if sum(x["replays"] for x in rows)!=header["count"]:
        raise ValueError("incomplete rows")
    return rows

if __name__ == "__main__":
    package = {Path(p).name:add_file(p) for p in sys.argv[1:]}
    print(json.dumps(package,indent=2,allow_nan=False))
