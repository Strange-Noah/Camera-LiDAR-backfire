"""Export one complete fixed-population A-I stage from a mounted Phase III run."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import sys

root=Path(sys.argv[1])
stage=sys.argv[2]
counts={"core":480,"landscape":60,"validation":960,"effective":480}
summary=json.loads((root/"LIVE_PHASE_III.json").read_bytes())
if summary.get(stage,{}).get("coverage",{}).get("accepted")!=counts[stage]:
    raise SystemExit("population not fully accepted")
files=sorted((root/"queues"/stage).glob("*/*/checkpoint.json"))
if len(files)!=counts[stage]:
    raise SystemExit("file coverage does not match accepted population")
private_marker=re.compile(rb'(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])')
with gzip.GzipFile(mode="wb",fileobj=sys.stdout.buffer,mtime=0) as out:
    first={"kind":"stage_manifest","stage":stage,"coverage":len(files),"measurements":summary[stage],
           "run":root.name}
    out.write((json.dumps(first,separators=(",",":"),allow_nan=False)+"\n").encode())
    for path in files:
        payload=path.read_bytes()
        s=json.loads(payload)["state"]
        if s["status"]!="accepted":
            raise ValueError("queue contains an unaccepted receipt")
        row={"original_relative_path":str(path.relative_to(root)),
             "original_sha256":hashlib.sha256(payload).hexdigest(),
             "output_sha256":s["output_sha256"],"result":s["output"],
             "scientific_wall_seconds":s["wall_seconds"],"scientific_cpu_seconds":s["cpu_seconds"]}
        if "weight_sha256" in s["output"]:
            row["weight_path"]=str((path.parent/"weights.npz").relative_to(root))
        raw=(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode()
        if private_marker.search(raw):
            raise ValueError("potential raw lookup identifier")
        out.write(raw)
