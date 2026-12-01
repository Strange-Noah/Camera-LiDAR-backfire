"""Own one authorized CPU Pod with an independent local safety fallback."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import tomllib
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError

STAGE = Path.cwd()
TOKEN = None


def api(method,path,data=None):
    global TOKEN
    if TOKEN is None:
        TOKEN=tomllib.loads((Path.home()/".runpod/config.toml").read_text())["apikey"]
    req=Request("https://api.runpod.io/v2/"+path,method=method,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Authorization":"Bearer "+TOKEN,"Content-Type":"application/json"})
    with urlopen(req,timeout=14) as remote:
        raw=remote.read()
    return json.loads(raw) if raw else {}


def save(name,obj):
    target=STAGE/name
    temp=target.with_suffix(".partial")
    with temp.open("w") as f:
        json.dump(obj,f,indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(target)


def read(name):
    return json.loads((STAGE/name).read_bytes())


def pods():
    p=api("GET","pods")
    return p if isinstance(p,list) else p.get("pods",p.get("data",[]))


def stop_owned(lease):
    ids=[r["id"] for r in pods() if r.get("name")==lease["name"]]
    if len(ids)!=1:
        return False
    pod=api("GET","pods/"+ids[0])
    if pod.get("name")!=lease["name"]:
        raise ValueError("unexpected pod identity")
    if pod["status"]!="EXITED":
        api("POST","pods/"+ids[0]+"/action",{"action":"stop"})
        return False
    save("stopped.json",dict(id=ids[0],status="EXITED",when=time.time()))
    return True


def guard():
    lease=read("lease.json")
    save("guard-ready.json",dict(status="ARMED",pid=os.getpid(),time=time.time()))
    last=time.time()
    while True:
        now=time.time()
        if (STAGE/"run-done.json").exists() or (STAGE/"create-rejected.json").exists():
            return
        scheduled=lease["end"]
        role=read("generation.json") if (STAGE/"generation.json").exists() else {"role":"quality"}
        if role["role"]=="quality":
            scheduled=min(scheduled,lease["quality_stop"]+90)
        cause=None
        try:
            balance=api("GET","billing/balance")["balanceAmount"]
            last=now
            if balance<lease["cash_reserve"]:cause="prepaid protective reserve"
            save("guard-live.json",dict(at=now,last=last,scheduled=scheduled,role=role["role"]))
        except (OSError,TimeoutError,ValueError,KeyError) as err:
            print("BALANCE_RETRY",type(err).__name__,flush=True)
        if now>=scheduled:cause="absolute deadline"
        if now-last>300:cause="control-plane readings stale more than five minutes"
        if cause:
            save("fallback-reason.json",dict(cause=cause,at=now,role=role["role"]))
            for _ in range(25):
                try:
                    if stop_owned(lease):
                        return
                except (OSError,TimeoutError,ValueError) as err:
                    print("STOP_RETRY",type(err).__name__,flush=True)
                time.sleep(5)
            raise RuntimeError("fall-back stop readback not confirmed")
        time.sleep(15)


def fresh(args):
    b=api("GET","pods/"+args["protected_b_id"])
    l=args["protected_b_lease"]
    now=time.time()
    q="billing/pods?"+urlencode({"startTime":"2026-11-29T00:00:00Z","endTime":
       datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z"),"bucketSize":"hour"})
    bills=api("GET",q)
    b_posted=sum(x["totalAmount"] for x in bills["records"] if x["podId"]==args["protected_b_id"])
    posted=bills["metadata"]["totals"]["totalAmount"]
    pre=max(float(l["previous_upper_usd"]),posted-b_posted)
    b_cap=max(0,l["emergency_stop_epoch"]-now)/3600*.112778 if b["status"]=="RUNNING" else 0.
    bound_epoch=now if b["status"]=="RUNNING" else min(now,l["emergency_stop_epoch"])
    unposted=max(0,max(0,bound_epoch-l["start_request_epoch"])/3600*.112778-b_posted)
    volume=api("GET","network-volumes/"+args["volume_id"])
    if volume["dataCenter"]!="EU-RO-1" or volume["size"]!=210:
        raise ValueError("original volume identity mismatch")
    cpu=api("GET","catalog/cpus/cpu3m?include=AVAILABILITY&product=POD")
    if cpu["ramGbPerVcpu"]!=8 or not any(x["id"]=="EU-RO-1" and x["availability"] in {"HIGH","MEDIUM"}
                                       for x in cpu["dataCenters"]):
        raise RuntimeError("compatible CPU unavailable")
    rate=2*float(cpu["price"]["securePerVcpu"])
    charges=dict(at=now,posted=posted,b_status=b["status"],b_remaining=b_cap,b_unposted=unposted,
                 b_posted=b_posted,base_upper=pre,space_reserve=.49,closure_reserve=.30,cpu_rate=rate,
                 temporary_rate=.002778,balance=api("GET","billing/balance")["balanceAmount"])
    charges["authorization"]=float(args["authorization_usd"])
    charges["net"]=charges["authorization"]-pre-b_posted-b_cap-unposted-charges["space_reserve"]-charges["closure_reserve"]
    save("accounting.json",charges)
    return charges


def command(args,argv,**kwargs):
    return subprocess.run([*args,*argv],**kwargs)


def connection(pod,until):
    binding=["-i",str(Path.home()/".ssh/id_ed25519"),"-o","BatchMode=yes","-o","ConnectTimeout=8",
       "-o","ServerAliveInterval=8","-o","StrictHostKeyChecking=accept-new","-o",f"UserKnownHostsFile={STAGE}/known_hosts"]
    while time.time()<until:
        try:
            record=api("GET","pods/"+pod)
            direct=(record.get("ssh") or {}).get("direct") or {}
            if direct.get("host") and direct.get("port"):
                host=direct.get("username","root")+"@"+direct["host"]
                port=str(direct["port"])
                ssh=["ssh",*binding,"-p",port,host]
                r=command(ssh,["mountpoint -q /workspace"],capture_output=True,timeout=12)
                if r.returncode==0:
                    return ssh,["scp",*binding,"-P",port],host,record
        except (OSError,TimeoutError,subprocess.SubprocessError):
            pass
        time.sleep(4)
    raise RuntimeError("SSH or original mount unavailable")


def setup(role,pod,lease,proof=None):
    ack=read("guard-ready.json")
    if time.time()-ack["time"]>180 and not (STAGE/"guard-live.json").exists():
        raise RuntimeError("independent local guard cannot be confirmed")
    end=lease["quality_stop"] if role=="quality" else lease["end"]-120
    scientific=end-125
    ssh,scp,host,p=connection(pod,min(time.time()+330,scientific))
    if p.get("gpu") or p.get("cpu",{}).get("vcpuCount")!=2 or float(p.get("cost",-1))!=lease["cpu"]:
        raise ValueError("unexpected CPU Pod configuration")
    mounts=(p.get("mounts") or {}).get("network",[])
    if not any(x.get("path")=="/workspace" and x.get("volumeId")==lease["volume"] for x in mounts):
        raise ValueError("provider returned another volume")
    remote_volatile="/tmp/ocamo-phase-iii-runtime"
    command(ssh,[f"mkdir -p {remote_volatile}"],check=True,timeout=20)
    command(scp,[str(STAGE/"base.tar.gz"),str(STAGE/"source.tar.gz"),host+":"+remote_volatile+"/"],check=True,timeout=40)
    cmd="bash -s -- "+shlex.join([lease["root"],pod,lease["candidate"],str(scientific),str(end),role,remote_volatile,proof or ""])
    launcher="""set -euo pipefail
root=$1; runtime=$7
umask 077
mkdir -p "$root" "$runtime/source"
tar --no-same-owner --no-same-permissions -xzf "$runtime/source.tar.gz" -C "$runtime/source"
if [[ "$6" = formal ]]; then
  printf '{"status":"EXITED","observed_source":"independent provider stop verified before admission","epoch":%s}\n' "$8" >"$root/PROVIDER_STOP_QUALIFIED.partial"
  mv "$root/PROVIDER_STOP_QUALIFIED.partial" "$root/PROVIDER_STOP_QUALIFIED.json"
fi
nohup setsid flock -n "$root/.controller-lock" bash "$runtime/source/deploy/bootstrap.sh" "${@:1:7}"   </dev/null >>"$root/launcher-$6.log" 2>&1 &
"""
    command(ssh,[cmd],input=launcher,text=True,timeout=30,check=True)
    save(f"ssh-{role}.json",ssh)
    save("delivery.json",dict(id=pod,role=role,root=lease["root"],deadline=scientific,stop=end))
    print("DETACHED",role,pod,lease["root"],scientific,flush=True)
    return ssh


def get_remote(ssh,root,name,timeout=12):
    command_text="cat "+shlex.quote(root+"/"+name)
    r=command(ssh,[command_text],capture_output=True,timeout=timeout)
    return r.stdout if r.returncode==0 else None


def launch():
    config=read("launch-settings.json")
    d=fresh(config)
    if not config.get("explicit_paid_authorization") or not 0.1<=d["cpu_rate"]<=.12:
        raise RuntimeError("paid admission or configured price absent")
    rate=d["cpu_rate"]+d["temporary_rate"]
    prepaid=max(0,d["balance"]-d["b_remaining"]-d["space_reserve"]-.60)
    maximum=min(23.5*3600,3600*min(max(0,d["net"]-.20),prepaid)/rate)
    if maximum<2700:
        raise RuntimeError("remaining paid allowance or balance cannot cover lease")
    now=int(time.time())
    reuse=config.get("resume_owned_id")
    name=f"ocamo-phase-iii-a-{now}"
    if reuse:
        previous=api("GET","pods/"+reuse)
        if previous.get("status")!="EXITED" or previous.get("name")!=config["resume_owned_name"]:
            raise ValueError("only the exact stopped Phase III instance may resume")
        name=previous["name"]
    root=f"/workspace/results/phase-iii/{name}"+(f"-r{now}" if reuse else "")
    lease=dict(name=name,root=root,
        end=int(now+maximum),quality_stop=now+1050,cash_reserve=d["b_remaining"]+.60,
        cpu=d["cpu_rate"],volume=config["volume_id"],candidate=config["source_sha"])
    save("lease.json",lease)
    with (STAGE/"guard.log").open("ab") as f:
        subprocess.Popen(["/usr/bin/caffeinate","-is",sys.executable,"-B",__file__,"guard"],
            stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    for _ in range(30):
        if (STAGE/"guard-ready.json").is_file():break
        time.sleep(.1)
    else:raise RuntimeError("independent guard did not start")
    request={"name":name,"image":"runpod/base:1.0.2-ubuntu2404","cloud":"SECURE",
        "cpu":{"id":"cpu3m","vcpuCount":2},"dataCenterIds":["EU-RO-1"],"disk":15,
        "mounts":{"network":[{"volumeId":lease["volume"],"path":"/workspace"}]},
        "ports":["22/tcp"],"startSsh":True}
    try:
        try:
            if reuse:
                api("POST","pods/"+reuse+"/action",{"action":"start"})
                p={"id":reuse}
            else:
                p=api("POST","pods",request)
        except HTTPError as e:
            if 400<=e.code<500:save("create-rejected.json",{"code":e.code})
            print("CREATE_HTTP",e.code,e.read(400).decode(errors="replace"),flush=True)
            raise
        pod=p.get("id") or (p.get("pod") or {}).get("id")
        if not pod:
            raise RuntimeError("create response omitted Pod identity")
        save("created.json",dict(id=pod,name=name))
        print("CREATED",pod,flush=True)
        qualify_and_run(pod,lease)
    finally:
        if not (STAGE/"create-rejected.json").exists():
            for _ in range(15):
                try:
                    if stop_owned(lease):
                        save("run-done.json",dict(status="EXITED",at=time.time()))
                        break
                except (OSError,TimeoutError,ValueError):
                    pass
                time.sleep(4)



def qualify_and_run(pod,lease):
    ssh=setup("quality",pod,lease)
    quality=None
    stop_intent=None
    while time.time()<lease["quality_stop"]+48:
        try:
            status=api("GET","pods/"+pod)["status"]
            if status=="EXITED":break
            quality=get_remote(ssh,lease["root"],"QUALITY_DONE.json") or quality
            for f in ("REAL_PREFLIGHT.json","REAL_RESTART.json","PHASE_II_INDEPENDENT_READBACK.json",
                      "REMOTE_GUARD-quality.json"):
                b=get_remote(ssh,lease["root"],f,timeout=8)
                if b:(STAGE/f).write_bytes(b)
            stop_intent=get_remote(ssh,lease["root"],"SELF_STOP-quality.json") or stop_intent
        except (OSError,subprocess.SubprocessError,ValueError):
            pass
        time.sleep(4)
    else:
        raise RuntimeError("Pod self-stop was not observed within the qualification lease")
    if not quality or not all((STAGE/f).exists() for f in
            ("REAL_PREFLIGHT.json","REAL_RESTART.json","REMOTE_GUARD-quality.json")):
        raise RuntimeError("quality receipts missing before the verified EXITED")
    if (STAGE/"fallback-reason.json").exists():
        raise RuntimeError("local fallback intervened before self-stop proof")
    proof=str(int(time.time()))
    save("quality-stop-confirmed.json",dict(status="EXITED",at=int(proof),self_stop_signal_seen=bool(stop_intent)))
    print("QUALIFIED_SELF_STOP",pod,proof,flush=True)
    save("generation.json",dict(role="formal"))
    api("POST","pods/"+pod+"/action",{"action":"start"})
    ssh=setup("formal",pod,lease,proof)
    while time.time()<lease["end"]-60:
        try:
            state=api("GET","pods/"+pod)["status"]
            if state=="EXITED":break
            for f in ("LIVE_PHASE_III.json","END_PHASE_III.json","BENCHMARK.json","REMOTE_GUARD-formal.json",
                      "PHASE_II_INDEPENDENT_READBACK.json"):
                r=get_remote(ssh,lease["root"],f,timeout=8)
                if r:(STAGE/f).write_bytes(r)
        except (OSError,subprocess.SubprocessError,ValueError):
            pass
        time.sleep(12)


def adopt_failed_qualification():
    old=read("lease.json")
    config=read("launch-settings.json")
    pod=read("created.json")["id"]
    p=api("GET","pods/"+pod)
    if p.get("name")!=old["name"] or p.get("status")!="RUNNING":
        raise RuntimeError("qualification Pod identity or state changed")
    if not (STAGE/"guard-live.json").is_file() or time.time()-read("guard-live.json")["at"]>70:
        raise RuntimeError("original independent fallback is unavailable")
    if time.time()+230>=old["quality_stop"]:
        raise RuntimeError("insufficient original qualification lease for scoped retry")
    lease={**old,"root":old["root"]+"-r2","candidate":config["source_sha"]}
    save("qualification-r2.json",lease)
    try:
        qualify_and_run(pod,lease)
    finally:
        for _ in range(15):
            try:
                if stop_owned(lease):
                    save("run-done.json",dict(status="EXITED",at=time.time()))
                    break
            except (OSError,TimeoutError,ValueError):
                pass
            time.sleep(4)

if __name__=="__main__":
    {"guard":guard,"adopt-qualification":adopt_failed_qualification}.get(sys.argv[1] if len(sys.argv)>1 else "",launch)()
