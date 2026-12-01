"""One true killed-worker replay test on the frozen Train frame queue."""
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import time

from phase_iii.execution import atomic_json, digest
from phase_iii.run import checkpoints, command

root, base = map(Path,sys.argv[1:3])
deadline=min(int(sys.argv[3]),int(time.time()+340))
test_root=root/f"verified-restart-fixture-{int(time.time())}"
test_root.mkdir(exist_ok=True)
for name in ("INPUT_IDENTITY.json","M_WEIGHT_INVENTORY.json"):
    atomic_json(test_root/name,json.loads((root/name).read_bytes()))
first=test_root/"queues/core/01/00/checkpoint.json"
weights=first.parent/"weights.npz"

def valid():
    return {k for k,v in checkpoints(test_root,"core",1).items() if v["status"]=="accepted"}

def worker(log):
    return subprocess.Popen(command(test_root,base,"core",1,deadline),
                            stdout=log,stderr=log,start_new_session=True)

with (test_root/"restart-worker.log").open("ab") as log:
    one=worker(log)
    while time.time()+20<deadline and one.poll() is None and not first.exists():
        time.sleep(.018)
    if one.poll() is not None or not first.exists():
        raise RuntimeError("worker may not exit before the forced kill")
    os.kill(one.pid,signal.SIGSTOP)
    if 0 not in valid():
        os.kill(one.pid,signal.SIGKILL)
        raise RuntimeError("first real checkpoint was not accepted")
    saved=(digest(first),digest(weights))
    before=valid()
    if len(before)>=39:
        os.kill(one.pid,signal.SIGKILL)
        raise RuntimeError("worker advanced too far for a genuine resume test")
    os.kill(one.pid,signal.SIGKILL)
    assert one.wait(timeout=12)==-signal.SIGKILL
    two=worker(log)
    try:
        while time.time()+15<deadline and two.poll() is None and len(valid())<=len(before):
            time.sleep(.05)
        after=valid()
        assert before<after and (digest(first),digest(weights))==saved
        atomic_json(root/"REAL_KILL_RESTART.json",dict(status="ACCEPTED",first_exit=-9,
          accepted_before=len(before),accepted_after=len(after),original_checkpoint_sha256=saved[0],
          original_weight_sha256=saved[1]))
    finally:
        if two.poll() is None:
            two.kill()
            two.wait(timeout=15)
