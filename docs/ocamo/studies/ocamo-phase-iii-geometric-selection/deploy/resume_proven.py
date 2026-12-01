"""Run a formal-only equivalent CPU after a verified qualification and closed lease."""
import json
from pathlib import Path
import os
import runpy
import subprocess
import sys
import time

m=runpy.run_path(str(Path("lease.py").resolve()))
a=m["api"]
prior=Path(sys.argv[1])
if not (prior/"run-done.json").is_file():
    raise SystemExit("prior lease requires independent EXITED receipt")
p=json.loads((prior/"quality-stop-confirmed.json").read_bytes())
l=json.loads((prior/"lease.json").read_bytes())
pr=json.loads((prior/"REAL_PREFLIGHT.json").read_bytes())
rr=json.loads((prior/"REAL_KILL_RESTART.json").read_bytes())
if p.get("status")!="EXITED" or p.get("observed_source")!="detached-host-watchdog" or any(x.get("status")!="ACCEPTED" for x in (pr,rr)):
    raise SystemExit("missing original scoped self-stop or real parity and restart")
if any(x.get("name","").startswith("ocamo-phase-iii-") and x["status"] not in ("EXITED","TERMINATED") for x in m["pods"]()):
    raise SystemExit("refusing concurrent Phase III instance")
cfg=m["read"]("launch-settings.json")
d=m["fresh"](cfg)
if cfg["source_sha"]!=l["candidate"]:
    raise SystemExit("source differs from the independently qualified execution")
now=int(time.time())
rate=d["cpu_rate"]+d["temporary_rate"]
secs=min(23.5*3600,3600*min(d["net"]-.2,d["balance"]-d["b_remaining"]-d["space_reserve"]-.60)/rate)
if secs<2700:
    raise SystemExit("phase III net balance does not cover this bounded continuation")
name=f"ocamo-phase-iii-a-{now}"
lease=dict(l,name=name,end=int(now+secs),root=l["root"])
m["save"]("lease.json",lease)
m["save"]("generation.json",{"role":"formal"})
with Path("guard.log").open("ab") as log:
    subprocess.Popen(["/usr/bin/caffeinate","-is",sys.executable,"-B",str(Path("lease.py").resolve()),"guard"],
       stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
for _ in range(30):
    if Path("guard-ready.json").exists():
        break
    time.sleep(.1)
else:
    raise RuntimeError("independent fallback could not start")
request={"name":name,"image":"runpod/base:1.0.2-ubuntu2404","cloud":"SECURE",
    "cpu":{"id":"cpu3m","vcpuCount":2},"dataCenterIds":["EU-RO-1"],"disk":15,
    "mounts":{"network":[{"volumeId":lease["volume"],"path":"/workspace"}]},
    "ports":["22/tcp"],"startSsh":True}
try:
    response=a("POST","pods",request)
    pod=response.get("id") or (response.get("pod") or {}).get("id")
    if not pod: raise ValueError("missing created Pod")
    m["save"]("created.json",{"id":pod,"name":name})
    print("RESUMED_ON_EQUAL_CPU",pod,flush=True)
    ssh=m["setup"]("formal",pod,lease,str(p["at"]))
    while time.time()<lease["end"]-60:
        try:
            if a("GET","pods/"+pod)["status"]=="EXITED":break
            for key in ("LIVE_PHASE_III.json","END_PHASE_III.json","BENCHMARK.json","REMOTE_GUARD-formal.json"):
                content=m["get_remote"](ssh,lease["root"],key,timeout=9)
                if content:Path(key).write_bytes(content)
        except (OSError,subprocess.SubprocessError,ValueError):
            pass
        if Path("END_PHASE_III.json").is_file():
            break
        time.sleep(10)
finally:
    for _ in range(15):
        try:
            if m["stop_owned"](lease):
                m["save"]("run-done.json",{"status":"EXITED","at":time.time()})
                break
        except (OSError, ValueError):
            pass
        time.sleep(4)
