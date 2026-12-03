"""Benchmark real matched Stage V epochs, keep their checkpoints, advance bounded conditions."""
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import monotonic, time

from phase_iii.execution import atomic_json, digest


training, prior, runtime, root = map(Path, sys.argv[1:5])
deadline = int(sys.argv[5])
freeze = runtime / "freeze.json"
config = json.loads(freeze.read_bytes())
assert config["status"] == "STAGE_A_SHARED_EVALUATED"
assert config["banks"] and len(config["banks"]) == 120 and config["historical_test_used"] is False
assert config["direct_preference"][0] == "N2/21"
conditions = [c["id"] for c in config["conditions"] if c["action"] == "matched_training"]
assert set(conditions) == {"N2-W0-smooth-Xnew","N2-Wv-hard-Xnew","N2-Wv-smooth-Xnew"}
cpus = sorted(os.sched_getaffinity(0))
assert len(cpus)>=2
price = .112778
# The active A lease is separately reserved in the host's cumulative ledger.
mask_path = root / "observable-mask"
root.mkdir(parents=True,exist_ok=True)


def leased(reserve=120):
    return time()+reserve < deadline and not (root/"BUDGET_STOP").exists()


def paths(cell,split,epoch):
    return sorted((root/cell/split/f"{epoch:02}").glob("*.json"))


def check_epoch(cell,epoch):
    target=root/cell/f"epoch-{epoch:02}.json"
    if not target.is_file():
        return False
    evidence=json.loads(target.read_bytes())
    return (len(paths(cell,"train",epoch))==84 and len(paths(cell,"validation",epoch))==24
            and evidence["checkpoint_sha256"]==digest(target.with_suffix(".pt")))


def run(cell, cpu, through):
    cmd=["taskset","-c",str(cpu),sys.executable,"-B",str(runtime/"stage_vx_condition.py"),
         str(training),str(prior),str(runtime/"stage_s.py"),str(runtime/"base"),
         str(freeze),str(root),cell,str(deadline),"--through-epoch",str(through)]
    with (root/f"{cell}.log").open("ab") as log:
        return subprocess.Popen(cmd,stdout=log,stderr=log)


def launch_round(cells,through):
    running={}; queue=list(cells); failures={}
    while queue or running:
        while queue and leased():
            slot=next((i for i in range(2) if i not in running),None)
            if slot is None:break
            name=queue.pop(0)
            running[slot]=(name,run(name,cpus[slot],through))
        if not running:break
        for slot,(name,worker) in list(running.items()):
            code=worker.poll()
            if code is None:continue
            del running[slot]
            if code!=0 or not check_epoch(name,through):
                failures[name]=code
        status={name:sum((root/name/f"epoch-{i:02}.json").is_file() for i in range(1,31)) for name in conditions}
        atomic_json(root/"LIVE_STAGE_V.json",{"phase":"matched_benchmark" if through<=2 else "formal",
                   "epochs":status,"active":[name for name,_ in running.values()],
                   "through":through,"isolated":failures,"at":time()})
        if running:
            import time as clock
            clock.sleep(12)
    for cell,code in failures.items():
        receipt=root/cell/f"through-{through:02}-attempts.json"
        attempts=(json.loads(receipt.read_bytes())["attempts"] if receipt.exists() else 0)+1
        atomic_json(receipt,{"attempts":attempts,"exit":code,"deadline_reached":not leased(),"at":time()})
    return failures


def epoch_times(cell,epoch):
    from statistics import quantiles
    def stats(split):
        seconds=[json.loads(p.read_bytes())["seconds"] for p in paths(cell,split,epoch)]
        if not seconds:raise ValueError("unmeasured benchmark population")
        return {"count":len(seconds),"total_s":sum(seconds),"p50_s":median(seconds),
                "p95_s":quantiles(seconds,n=20,method="inclusive")[-1]}
    return {split:stats(split) for split in ("train","validation")}


# Wv-hard writes the observable mask first. The Wv-smooth condition then reuses it.
warmup = [c for c in conditions if c.endswith("W0-smooth-Xnew") or c.endswith("Wv-hard-Xnew")]
launch_round([c for c in warmup if not check_epoch(c,1)],1)
smooth = next(c for c in conditions if c.endswith("Wv-smooth-Xnew"))
if check_epoch(next(c for c in conditions if "Wv-hard" in c),1) and not check_epoch(smooth,1):
    launch_round([smooth],1)
first_ready=[c for c in conditions if check_epoch(c,1)]
failed_first={c for c in conditions if c not in first_ready}
for c in sorted(failed_first):
    if leased(900):launch_round([c],1)
first_ready=[c for c in conditions if check_epoch(c,1)]
launch_round([c for c in first_ready if not check_epoch(c,2)],2)
measured={c:{"cold_and_first":epoch_times(c,1),"warm":epoch_times(c,2)} for c in first_ready if check_epoch(c,2)}
forecast={}
for cell,x in measured.items():
    warm=x["warm"]
    base=sum(warm[k]["total_s"] for k in ("train","validation"))
    # Conservative per-epoch work uses observed per-track P95, empirical warm wall,
    # and a 15% allowance for checkpoint I/O and later projection temperature.
    slow=sum(warm[k]["count"]*warm[k]["p95_s"] for k in ("train","validation"))
    conservative=max(1.15*base,slow)
    forecast[cell]={"baseline_epoch_s":base,"conservative_epoch_s":conservative,
      "remaining_epochs":28,"baseline_cpu_work_hours":base*28/3600,
      "conservative_cpu_work_hours":conservative*28/3600}
def makespan(key):
    # Two pinned workers. Put the longest estimated condition first.
    lanes=[0.,0.]
    for x in sorted((row[key] for row in forecast.values()),reverse=True):
        i=min(range(2),key=lanes.__getitem__)
        lanes[i]+=x
    return max(lanes)
base=makespan("baseline_cpu_work_hours")
slow=makespan("conservative_cpu_work_hours")
result={"measurement_conditions":measured,"forecast":forecast,"baseline_pod_hours":base,
         "conservative_pod_hours":slow,"baseline_estimate_usd":base*price,
         "conservative_estimate_usd":slow*price,"active_lease_remaining_upper_usd":max(0,deadline-time()+240)*price/3600,
         "deadline":deadline,"missing_benchmarks":sorted(set(conditions)-set(measured)),
         "stage_scope":"remaining Stage V training only; bank evaluation and later stages are separately gated"}
atomic_json(root/"STAGE_V_MEASURED_BUDGET.json",result)
ready=sorted(measured,key=lambda c:forecast[c]["conservative_epoch_s"],reverse=True)
if leased() and ready:
    failed=launch_round(ready,30)
    for cell in failed:
        if leased(900):
            launch_round([cell],30)
done=[c for c in conditions if check_epoch(c,30)]
atomic_json(root/"STAGE_V_TRAINING_EXIT.json",{"at":time(),"complete":done,
            "missing":sorted(set(conditions)-set(done)),"historical_test_used":False})
raise SystemExit(0 if len(done)==len(conditions) else 75)
