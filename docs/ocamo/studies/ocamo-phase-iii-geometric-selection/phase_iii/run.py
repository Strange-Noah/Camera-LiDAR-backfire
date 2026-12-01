"""Execute isolated real queues and capture durable progress, throughput, and failures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
import hashlib
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from .execution import (FORMAL, PRIOR, FRAMES, PARTITIONS, RealTrack, atomic_json,
                        digest, inspect_m)
from .volume_audit import A_FORMAL, VALIDATION, audit_packets

ROOT = Path("/workspace")
INPUT_MANIFEST = "f2d8a0f9412fc37fdd4d908bed45a53265e6c923015844aa31f8e42577a337ad"
POPULATION = "f8d9968f91812e0342a0dfac8128d9c3ba154100aa1a98841613a770312280ab"


def checkpoints(root, stage, index):
    from phase_ii.common import identity
    rows = {}
    directory = root/"queues"/stage/f"{index:02}"
    for f in sorted(directory.glob("*/checkpoint.json")):
        wrapper=json.loads(f.read_bytes())
        s=wrapper["state"]
        if wrapper["sha256"]!=identity(s) or (s["status"]=="accepted" and identity(s["output"])!=s["output_sha256"]):
            raise ValueError("checkpoint identity mismatch")
        if s["status"]=="accepted" and "weight_sha256" in s["output"]:
            if digest(f.parent/"weights.npz")!=s["output"]["weight_sha256"]:
                raise ValueError("checkpoint weights identity mismatch")
        rows[int(f.parent.name)] = s
    return rows


def phase_ii_readback(root):
    targets={"G0":(ROOT/A_FORMAL/"a-numerical-g0","*/*/checkpoint.json",84),
             "Validation":(ROOT/VALIDATION/"a-evaluation/validation","*/checkpoint.json",24)}
    result={}
    for label,(base,pattern,count) in targets.items():
        paths=sorted(base.glob(pattern))
        try:
            result[label]={"status":"ACCEPTED","records":audit_packets(paths,count)}
        except (ValueError,OSError,KeyError) as e:
            result[label]={"status":"FAILED_READBACK","error":type(e).__name__,"observed":len(paths)}
            continue
        tmp=root/f"PHASE_II_{label}.jsonl.gz.partial"
        with gzip.open(tmp,"wt") as out:
            for index,path in enumerate(paths):
                j=json.loads(path.read_bytes())["state"]
                def safe(value):
                    if isinstance(value,dict):
                        return {k:safe(v) for k,v in value.items() if k not in
                                ("identity","scene","tokens","camera","condition","feature_ids","feature_id")}
                    if isinstance(value,list):
                        return [safe(v) for v in value]
                    return value
                out.write(json.dumps({"ordinal":index,"original_sha256":digest(path),
                                      "path_rel":str(path.relative_to(base)), "output":safe(j["output"])},
                                     allow_nan=False,separators=(",",":"))+"\n")
        final=root/f"PHASE_II_{label}.jsonl.gz"
        tmp.replace(final)
        result[label]["redacted_export_sha256"]=digest(final)
    atomic_json(root/"PHASE_II_INDEPENDENT_READBACK.json",result)


def preflight(root, checkout, commit):
    from scipy.spatial.transform import Rotation
    from phase_ii.common import PROTOCOL
    from ocamo.full_method.core import project
    reference=ROOT/"project-archives/2026-11-27-cloud-migration-v1/.manifest.json"
    if not os.path.ismount(ROOT) or digest(reference)!=INPUT_MANIFEST or digest(PROTOCOL/"population.json")!=POPULATION:
        raise ValueError("required original volume or frozen input manifest mismatch")
    stat=os.statvfs(root)
    if stat.f_bavail*stat.f_frsize < 2*1024**3:
        raise ValueError("insufficient original-volume capacity for frame assets and receipts")
    if (root/"INPUT_IDENTITY.json").exists():
        current=json.loads((root/"INPUT_IDENTITY.json").read_bytes())
        if current["commit"]!=commit:
            raise ValueError("refusing to attach a different executable to an existing result root")
    else:
        atomic_json(root/"INPUT_IDENTITY.json",dict(commit=commit,input_manifest=INPUT_MANIFEST,
                    population=POPULATION,volume_free_bytes=stat.f_bavail*stat.f_frsize))
    inventory=inspect_m()
    atomic_json(root/"M_WEIGHT_INVENTORY.json",inventory)
    phase_ii_readback(root)
    track=RealTrack("train",0,checkout)
    frame=track.frame(0)
    evaluator,camera=frame["evaluator"],frame["camera"]
    errors=[]
    t0=time.monotonic()
    costs=[]
    for angle in (np.zeros(3),frame["gt"],np.deg2rad([3,-1,1]),np.deg2rad([-9,9,-9])):
        start=time.monotonic()
        visible,loss,_,_=evaluator.terms(camera,angle)
        costs.append(time.monotonic()-start)
        uv,expected=project(Rotation.from_rotvec(angle).inv().apply(camera.points),camera.intrinsic,*camera.image_size)
        d=camera.tree.query(uv[expected],k=10)[0]
        scalar=float(-frame["teacher"][expected] @ np.exp(-d**2/162).sum(1))
        np.testing.assert_array_equal(visible,expected)
        errors.append(abs(scalar-loss @ frame["teacher"]))
        np.testing.assert_allclose(scalar,loss @ frame["teacher"],atol=1e-9,rtol=2e-12)
    archived=frame["packet"]["gt_loss"]
    actual=evaluator.terms(camera,frame["gt"])[1]
    np.testing.assert_allclose(actual,archived,atol=1e-5,rtol=1e-5)
    atomic_json(root/"REAL_PREFLIGHT.json",dict(status="ACCEPTED",features=len(actual),
       maximum_scalar_delta=max(errors),max_gt_row_difference=float(max(abs(actual-archived))),
       candidate_seconds=costs,elapsed=time.monotonic()-t0,
       original_m_census=Counter(r["state"] for r in inventory.values())))


def command(root,checkout,stage,i,deadline,selected=None):
    argv=[sys.executable,"-B","-m","phase_iii.execution",str(root),str(checkout),stage,str(i),str(int(deadline))]
    return [*argv,"--selected",selected] if selected else argv


def interruption(root, checkout, deadline):
    existing=root/"REAL_RESTART.json"
    if existing.exists():
        data=json.loads(existing.read_bytes())
        if data.get("status")=="ACCEPTED":
            return
    first=root/"queues/core/00/00/checkpoint.json"
    asset=first.parent/"weights.npz"
    log=root/"interruption.log"
    with log.open("ab") as out:
        runner=subprocess.Popen(command(root,checkout,"core",0,deadline),stdout=out,stderr=out,start_new_session=True)
        try:
            wait=min(time.time()+140,deadline-120)
            while time.time()<wait and runner.poll() is None and not first.exists():
                time.sleep(.035)
            if runner.poll() is not None or not first.is_file():
                raise RuntimeError("actual worker never produced its first checkpoint")
            rows=checkpoints(root,"core",0)
            if rows[0]["status"]!="accepted":
                raise RuntimeError("first real frame failed")
            before, weight=digest(first),digest(asset)
            count_before=sum(r["status"]=="accepted" for r in rows.values())
            runner.terminate()
            runner.wait(timeout=15)
            resumed=subprocess.Popen(command(root,checkout,"core",0,deadline),stdout=out,stderr=out,start_new_session=True)
            try:
                wait=min(time.time()+140,deadline-90)
                while time.time()<wait:
                    current=checkpoints(root,"core",0)
                    count=sum(r["status"]=="accepted" for r in current.values())
                    if count > count_before:
                        break
                    if resumed.poll() is not None:
                        raise RuntimeError("resumed worker failed before a new accepted frame")
                    time.sleep(.20)
                else:
                    raise RuntimeError("no new accepted frame after restart")
                if (digest(first),digest(asset))!=(before,weight):
                    raise ValueError("restart changed original checkpoint or weight bytes")
                atomic_json(existing,dict(status="ACCEPTED",before=count_before,after=count,
                          prior_checkpoint_sha256=before,prior_weight_sha256=weight,
                          original_process_exit=runner.returncode))
            finally:
                if resumed.poll() is None:
                    resumed.terminate()
                    resumed.wait(timeout=15)
        finally:
            if runner.poll() is None:
                runner.kill()
                runner.wait()


def finite_summary(root, stage, population):
    observations=defaultdict(list)
    coverage=Counter()
    features=[]
    size=0
    resource_rss=[]
    for i in range(population):
        rows=checkpoints(root,stage,i)
        for s in rows.values():
            coverage[s["status"]]+=1
            if s["status"]!="accepted":
                continue
            o=s["output"]
            observations["frame_wall"].append(s["wall_seconds"])
            observations["frame_cpu"].append(s["cpu_seconds"])
            if "features" in o:features.append(o["features"])
            observations["feature_frame"].append(o["frame_load_seconds"])
            for k,v in o.get("timings",{}).items():
                if isinstance(v,dict):
                    for component,duration in v.items():observations[component].append(duration)
                else:observations[k].append(v)
            if o.get("landscape"):
                bank=o["landscape"]
                observations["bank_wall"].append(bank["wall"])
                observations["per_candidate_bank_wall"].append(bank["wall"]/bank["new_candidates"])
        progress=root/"progress"/f"{stage}-{i:02}.json"
        if progress.exists():resource_rss.append(json.loads(progress.read_bytes())["peak_rss_kib"])
    for p in (root/"queues"/stage).glob("*/*/*"):
        if p.is_file():size+=p.stat().st_size
    return dict(coverage=dict(coverage), timings={k:dict(n=len(v),p50=float(np.median(v)),
            p95=float(np.quantile(v,.95)),maximum=float(max(v))) for k,v in observations.items()},
            file_bytes=size,largest_frame_features=max(features,default=None),
            largest_worker_peak_rss_kib=max(resource_rss,default=None))


def batch(root,checkout,stage,deadline,workers,selected=None):
    n=PARTITIONS[stage][1]
    expected=len(FRAMES) if stage=="landscape" else 40
    def process(i):
        begin=time.monotonic()
        log=root/f"log-{stage}-{i:02}.txt"
        for attempt in range(2):
            if time.time()+10>=deadline or (root/"BUDGET_STOP").exists():return
            rows=checkpoints(root,stage,i)
            if len(rows)==expected and all(r["status"]=="accepted" for r in rows.values()):return
            with log.open("ab") as out:
                try:
                    subprocess.run(command(root,checkout,stage,i,deadline,selected),
                                   timeout=min(1200,max(2,deadline-time.time())),stdout=out,stderr=out)
                except subprocess.TimeoutExpired:
                    pass
            atomic_json(root/"progress"/f"{stage}-{i:02}-attempt.json",
                        dict(attempts=attempt+1,elapsed=time.monotonic()-begin))
    with ThreadPoolExecutor(max_workers=workers) as threads:
        list(threads.map(process,range(n)))
    return finite_summary(root,stage,n)


def select_discrete(root, validation=False):
    stage="validation" if validation else "landscape"
    n=24 if validation else 12
    rows=[r["output"]["landscape"]["per_method"] for i in range(n)
          for r in checkpoints(root,stage,i).values()
          if r["status"]=="accepted" and r["output"].get("landscape")]
    if len(rows)!=n*5:
        raise ValueError("incomplete landscape population")
    names=["M","Oracle","Uniform"]+([x for x in ("D2","D3","D4") if x in rows[0]])
    def metrics(name):
        v=[r[name] for r in rows]
        return dict(success=float(np.mean([r["success"]["0.5"] for r in v])),
                    error=float(np.mean([r["so3_deg"] for r in v])),
                    far_competitors=float(np.mean([r["competitive_far"] for r in v])),
                    tie_max=float(np.mean([r["max_tie_error"] for r in v])))
    result={name:metrics(name) for name in names}
    if validation:return result
    return min(names[3:],key=lambda x:(result[x]["far_competitors"],-result[x]["success"],
                                       result[x]["error"],x)),result


def real_benchmark(root,checkout,deadline):
    import resource
    import torch
    from phase_ii.line_a.cloud import frozen_module,load_track
    from phase_ii.line_a.runner import train_module_scales
    from .networks import DeepSets, ResponsePredictor, SetTransformer, weights, response_loss
    from .teacher import Domain,max_margin,discrete_controls,response_teacher
    torch.set_num_threads(1)
    torch.manual_seed(20261127)
    from phase_ii.line_a.training import standardize
    frozen_data=frozen_module(checkout,"data")
    tracks=[RealTrack("train",i,checkout) for i in (0,4,8)]
    materialized=[]
    readings=defaultdict(list)
    models={"N0":DeepSets(194,"N0"),"N1-medium":DeepSets(194,"N1-medium"),
            "N1-large":DeepSets(194,"N1-large"),"N2":SetTransformer(194),"N3":ResponsePredictor(194)}
    for tr in tracks:
        start=time.monotonic()
        metadata=tr.archive.camera_metadata([tr.source])
        current=load_track(tr.archive,tr.source,metadata,frozen_data,"Xnew",held_out=False)
        materialized.append(current)
        readings["full_track_descriptor_read"].append(time.monotonic()-start)
    scales=train_module_scales(materialized)
    for idx,(tr,data) in enumerate(zip(tracks,materialized,strict=True)):
        for i in (0,19,39):
            if time.time()+150>=deadline or (root/"BUDGET_STOP").exists():
                raise RuntimeError("real benchmark deadline")
            frame=tr.frame(i); b,p=frame["b"],frame["p"]
            begin=time.monotonic()
            w,proof=max_margin(b,Domain(frame["v"]),seconds=20)
            readings["core_m_lp"].append(time.monotonic()-begin)
            if proof["status"]!="ACCEPTED":raise RuntimeError("benchmark M solve did not certify")
            begin=time.monotonic()
            d=discrete_controls(b,w,Domain(frame["v"]),proof["lambda_"])
            readings["core_discrete"].append(time.monotonic()-begin)
            cat=np.column_stack([w,frame["teacher"],d["D2"]])
            for deg in (-10,0,10):
                t0=time.monotonic()
                value=frame["evaluator"].terms(frame["camera"],np.deg2rad([deg,deg/2,0]))[1]
                readings["physical_candidate"].append(time.monotonic()-t0)
                t0=time.monotonic(); _=value@cat
                readings["shared_three_columns"].append(time.monotonic()-t0)
            # Measure the expensive quantitative-gate queue on three real frames only.
            if i==19:
                for beta in (.25,.5,.75):
                    domain=Domain.effective(frame["v"],beta)
                    start=time.monotonic()
                    wv,cert=max_margin(b,domain,seconds=20)
                    readings["effective_m_lp"].append(time.monotonic()-start)
                    start=time.monotonic()
                    _,qp=response_teacher(p,b,p@frame["teacher"],domain,wv,cap=25)
                    readings["effective_qp"].append(time.monotonic()-start)
            sl=slice(tr.offsets[i],tr.offsets[i+1])
            x0=data.x0[sl]
            observed=np.concatenate([np.nan_to_num(x0),~np.isfinite(x0)]
              +[standardize(data.modules[k][sl],*scales[k]).numpy() for k in ("XS","XJ","XV")],axis=1)
            x=torch.tensor(observed,dtype=torch.float32)
            pp=torch.from_numpy(p)
            target=torch.tensor(p@w)
            for name,model in models.items():
                model.zero_grad(set_to_none=True)
                start=time.monotonic()
                predicted=model(x)
                if name=="N3":
                    loss=response_loss(predicted,torch.tensor(p.T*len(x),dtype=torch.float32))
                else:
                    loss=(pp@weights(predicted)-target).square().mean()
                loss.backward()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite real benchmark forward/backward")
                readings["whole_frame_"+name].append(time.monotonic()-start)
    out={k:dict(samples=len(v),p50=float(np.median(v)),p95=float(np.quantile(v,.95)))
         for k,v in readings.items()}
    atomic_json(root/"BENCHMARK.json",dict(status="ACCEPTED",population="three original Train pilot tracks, nine fixed frames",
        measurements=out,worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        compute_ceiling_before_io_seconds=dict(core=480*sum(out[k]["p95"] for k in ("core_m_lp","core_discrete")),
            effective=480*6*(out["effective_m_lp"]["p95"]+out["effective_qp"]["p95"])),
        scope="Throughput only. No teacher or architecture choice."))


def controller(root,checkout,commit,deadline,workers,guard_ack):
    root.mkdir(parents=True,exist_ok=True)
    if not guard_ack.is_file() or json.loads(guard_ack.read_bytes()).get("status")!="ARMED":
        raise RuntimeError("independent provider guard not acknowledged")
    preflight(root,checkout,commit)
    interruption(root,checkout,deadline)
    if not (root/"BENCHMARK.json").exists():
        real_benchmark(root,checkout,deadline)
    results={"stage":"core","scientific_closure":False,"historical_test":False}
    def state(stage):
        results["stage"]=stage
        atomic_json(root/"LIVE_PHASE_III.json",results)
    state("core")
    results["core"]=batch(root,checkout,"core",deadline,workers)
    if results["core"]["coverage"].get("accepted")!=480:
        state("CORE_INCOMPLETE")
        return
    state("landscape")
    results["landscape"]=batch(root,checkout,"landscape",deadline,workers)
    if results["landscape"]["coverage"].get("accepted")!=60:
        state("CORE_LANDSCAPE_INCOMPLETE")
        return
    selected, ranking=select_discrete(root)
    results["pilot_screen"]=dict(selection=selected,metrics=ranking,
                                 scope="Train pilot screening only; no formal teacher freeze")
    state("validation")
    results["validation"]=batch(root,checkout,"validation",deadline,workers,selected)
    if results["validation"]["coverage"].get("accepted")==960:
        results["validation_landscape"]=select_discrete(root,validation=True)
    state("effective")
    results["effective"]=batch(root,checkout,"effective",deadline,workers)
    state("A_I_MEASURED_SCOPE_REVIEW")
    # Formal freeze, A-II and Historical Test require their complete per-stage artifacts.
    # The executor never treats partial benchmark results as a teacher freeze.


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("checkout",type=Path)
    p.add_argument("commit")
    p.add_argument("deadline",type=int)
    p.add_argument("guard_ack",type=Path)
    p.add_argument("--workers", type=int, default=2,choices=(1,2))
    a=p.parse_args()
    try:
        controller(a.root,a.checkout,a.commit,a.deadline,a.workers,a.guard_ack)
    except BaseException as err:
        atomic_json(a.root/"END_PHASE_III.json",dict(status="FAILED",kind=type(err).__name__,
                    message=str(err)[:500],phase_iii_closed=False))
        raise
    else:
        atomic_json(a.root/"END_PHASE_III.json",dict(status="SCOPE_ENDED",phase_iii_closed=False))


if __name__=="__main__":
    main()
