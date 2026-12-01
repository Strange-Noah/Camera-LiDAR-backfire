"""Read only this specific formal Phase III run and publish complete stage capsules."""
from pathlib import Path
import gzip
import json
import os
import shlex
import subprocess
import sys
import time

w=Path(sys.argv[1]); live=w/"live-formal-recovery"
out=w/"docs/ocamo/studies/ocamo-phase-iii-geometric-selection/results/real-execution"
out.mkdir(exist_ok=True,parents=True)
base="docs/ocamo/studies/ocamo-phase-iii-geometric-selection/results/real-execution/"
counts={"core":480,"landscape":60,"validation":960,"effective":480}
raw=w/"stage_capsule.py"
until=time.time()+360
while not (live/"delivery.json").exists() and time.time()<until and not (live/"run-done.json").exists():
    time.sleep(8)
if not (live/"delivery.json").exists():
    raise SystemExit("no admitted formal delivery")
d=json.loads((live/"delivery.json").read_bytes())
ssh=json.loads((live/"ssh-formal.json").read_bytes())
def read(*args):
    return subprocess.run([*ssh,*args],capture_output=True,timeout=20)
for _ in range(4000):
    snap=live/"LIVE_PHASE_III.json"
    if snap.is_file():
        try:
            state=json.loads(snap.read_bytes())
        except ValueError:
            state={}
        for stage,n in counts.items():
            if state.get(stage,{}).get("coverage",{}).get("accepted")!=n:
                continue
            result=out/f"{stage}.jsonl.gz"
            already=out/f"{stage}.publication.json"
            if already.is_file():
                continue
            if not result.is_file():
                tmp=result.with_suffix(".partial")
                c="python3 -B - "+shlex.join([d["root"],stage])
                try:
                    with raw.open("rb") as source,tmp.open("wb") as destination:
                        q=subprocess.run([*ssh,c],stdin=source,stdout=destination,stderr=subprocess.PIPE,timeout=180)
                    if q.returncode!=0:
                        (out/f"{stage}.read-pending.log").write_bytes(q.stderr[:1000])
                        continue
                    with gzip.open(tmp,"rt") as stream:
                        stage_header=json.loads(next(stream))
                        seen=sum(1 for _ in stream)
                    if stage_header["stage"]!=stage or seen!=n:
                        raise ValueError("stage capsule coverage")
                    tmp.replace(result)
                except (OSError,ValueError,subprocess.SubprocessError):
                    continue
            try:
                parent=subprocess.check_output(["gh","api","repos/Strange-Noah/Camera-LiDAR-backfire/branches/noah/ocamo-experiments",
                                                  "--jq",".commit.sha"],text=True,timeout=20).strip()
                with already.with_suffix(".partial").open("wb") as ack:
                    q=subprocess.run([sys.executable,str(w/"publish.py"),str(w),parent,
                       "Archive completed Phase III A-I "+stage,base+result.name],stdout=ack,stderr=subprocess.STDOUT,timeout=310)
                if q.returncode==0:already.with_suffix(".partial").replace(already)
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
    if (live/"run-done.json").exists() or time.time()>d["stop"]+90:
        break
    time.sleep(20)
