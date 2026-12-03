"""Verify and export already-written Historical Test checkpoints without filling missing cells."""
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, median
import sys


source, destination, report = map(Path, sys.argv[1:4])
with gzip.open(source, "rb") as stream:
    header = json.loads(next(stream))
    records = [json.loads(row) for row in stream]
assert header["dataset"]=="historical-test-recovered-prefix"
assert len(records)==header["cells"] and header["expected_cells"]==2160
arm_names={"current--SchaulFixed","current--Schaul","current--BOBYQA","current--AnalyticalTrust"}
expected={(slot,arm) for slot in ("alpha-0.01","alpha-0.02","alpha-0.05","original-matched") for arm in arm_names}
expected |= {(slot,"current--AnalyticalTrust") for slot in ("alpha-0.1","alpha-0.25","alpha-0.5","alpha-1")}
matrix=defaultdict(set)
scenes={}
counts=Counter()
for row in records:
    ordinal,identity=row["ordinal"],(row["slot"],row["arm"])
    assert row["partition"]=="test" and 0 <= ordinal < 108 and identity in expected
    assert len(row["trace"])==40 and identity not in matrix[ordinal]
    assert len(row["sha256"])==64
    assert scenes.setdefault(ordinal,row["scene"])==row["scene"]
    matrix[ordinal].add(identity)
    counts["/".join(identity)] += 1
process=header["markers"].get("PROCESS_EXITED.json")
freeze=header["markers"]["FREEZE.json"]
if len(records)!=2160:
    assert "test-DONE.json" not in header["markers"] and "SUPPLEMENT_COMPLETE.json" not in header["markers"]
coverage={"verified_cells":len(records),"expected_cells":2160,"remaining":2160-len(records),
 "tracks_with_at_least_one_cell":len(matrix),"tracks_with_all_20_cells":sum(v==expected for v in matrix.values()),
 "represented_scenes":len(set(scenes.values())),
 "fully_covered_scenes":sum(len(tracks)==6 and all(matrix[t]==expected for t in tracks)
                           for group in set(scenes.values()) if (tracks:=[t for t,s in scenes.items() if s==group])),
 "cells_per_condition":dict(sorted(counts.items())),
 "cells_per_trajectory":{str(k):len(v) for k,v in sorted(matrix.items())}}
with destination.open("wb") as out:
    with gzip.GzipFile(fileobj=out,mode="wb",mtime=0,compresslevel=5) as target:
        def write(x):
            target.write((json.dumps(x,separators=(",",":"),allow_nan=False)+"\n").encode())
        write({"dataset":"historical-test-recovered-prefix","coverage":coverage,
               "config_sha256":freeze["config_sha256"],"historical_test_population_complete":len(records)==2160})
        for r in records: write(r)
with destination.open("rb") as f:
    digest=file_digest(f,"sha256").hexdigest()
safe={n:header["markers"][n] for n in ("PROCESS_EXITED.json","SELF_STOP-formal.json","test-lease-checkpoint.json","test-DONE.json","SUPPLEMENT_COMPLETE.json")
      if n in header["markers"]}
full_tracks={ordinal for ordinal,conditions in matrix.items() if conditions==expected}
matched=defaultdict(list)
for r in records:
    if r["ordinal"] in full_tracks:
        matched[f'{r["slot"]}/{r["arm"]}'].append(r)
def describe(rows):
    def limit(r):
        last=r["trace"][-1]
        return last["available_time"]+last["slot_allowance"]
    times={k:[min(r["stable"][k],limit(r)) if r["stable"][k] is not None else limit(r) for r in rows] for k in ("0.5","1.0","2.0")}
    return {"tracks":len(rows),"stable":{k:sum(r["stable"][k] is not None for r in rows) for k in times},
            "restricted_mean_s":{k:mean(v) for k,v in times.items()},
            "final_so3_median_deg":median(final) if (final:=[r["final_so3_deg"] for r in rows if r["final_so3_deg"] is not None]) else None}
deadline=all("WorkLimitExceeded: provider deadline" in header["logs"].get(name,"") for name in ("test-0.log","test-1.log"))
receipt={"coverage":coverage,"matched_prefix_descriptive":{k:describe(v) for k,v in sorted(matched.items())},
         "matched_prefix_selection":"all trajectories with existing receipts for every frozen supplement condition",
         "exit_cause":"provider work deadline reached in both workers" if deadline else "unverified",
"config_sha256":freeze["config_sha256"],"historical_test_complete":len(records)==2160,
         "export_sha256":digest,"stage_receipts":safe,
         "formal_test_inference":"requires all frozen trajectories and per-condition matches"}
report.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
print(json.dumps(receipt,indent=2))
