"""Finish the frozen Stage V, Stage X and seed gates on an independently bounded A lease."""
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import monotonic, time

import numpy as np
import torch

from phase_ii.common import WorkLimitExceeded, population
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_ii.line_a.responses import Response
from phase_iii.diagnostics import descriptors
from phase_iii.execution import RealTrack, atomic_json, digest
from phase_iii.networks import SetTransformer, weights


training, prior, runtime, root = map(Path,sys.argv[1:5])
deadline = int(sys.argv[5])
frozen = runtime/"freeze.json"
state = json.loads(frozen.read_bytes())
normalization = {k:tuple(np.asarray(a) for a in v) for k,v in
                 json.loads((training/"A_FORMAL_NORMALIZATION.json").read_bytes()).items()}
names=("odd","even","counts","radii","scale_a","scale_c","gt_feature_loss")
threads=sorted(os.sched_getaffinity(0))
price=.112778
torch.set_num_threads(1)


def load(path):
    return json.loads(path.read_bytes())


def within(reserve):
    return time()+reserve < deadline and not (root/"BUDGET_STOP").exists()


def check():
    if not within(100):
        raise WorkLimitExceeded("bounded A downstream deadline")


def benchmark_cost():
    return load(root/"STAGE_V_MEASURED_BUDGET.json")["forecast"]


def make_condition(source, descriptor):
    value=source.copy()
    value.update(id=f'N2-{source["domain"]}-{source["projection"]}-{descriptor}',input=descriptor,action="matched_training")
    return value


def shortlist(directory, condition):
    rows={}
    for epoch in range(1,31):
        p=directory/f"epoch-{epoch:02}.json"
        if not p.is_file() or digest(p.with_suffix(".pt"))!=load(p)["checkpoint_sha256"]:
            raise ValueError(f"invalid epoch {epoch} for {directory.name}")
        train=sorted((directory/"train"/f"{epoch:02}").glob("*.json"))
        val=sorted((directory/"validation"/f"{epoch:02}").glob("*.json"))
        if (len(train),len(val))!=(84,24):
            raise ValueError("nonmatching frozen training or Validation population")
        train_error=mean(mean(z["loss"] for z in load(x)["frames"]) for x in train)
        probes=[p for x in val for p in load(x)["frames"]]
        if len(probes)!=960:
            raise ValueError("incomplete Validation probe bank")
        rows[epoch]={
            "invalid":sum(p["mass_residual"]>1e-7 for p in probes),
            "flat":sum(p["true_effective_mass"]==0 or p["held_out"]["unresolved"]==1 for p in probes),
            "accuracy":mean(p["held_out"]["correct"] for p in probes),
            "margin":mean(p["held_out"]["hard_minimum"] for p in probes),
            "p05":mean(p["held_out"]["p05"] for p in probes),
            "train":train_error,
        }
    def key(epoch):
        p=rows[epoch]
        return p["invalid"],p["flat"],-p["accuracy"],-p["margin"],-p["p05"],epoch
    roles={"best":min(rows,key=key),"latest":30,"lowest_training_loss":min(rows,key=lambda e:(rows[e]["train"],e))}
    result=[]
    for epoch in sorted(set(roles.values())):
        d=load(directory/f"epoch-{epoch:02}.json")
        result.append({"id":f"{condition['id']}/{epoch:02}","condition":condition,"epoch":epoch,
                       "sha256":d["checkpoint_sha256"],"checkpoint":str(directory/f"epoch-{epoch:02}.pt"),
                       "temperature":d["temperature"],"probes":rows[epoch]})
    return roles,result


def evaluate(label,candidates):
    if (root/f"{label}_FREEZE.json").exists():
        return load(root/f"{label}_FREEZE.json")
    # Re-score all shortlisted weights on one set of rotations per frame.
    identity={x["id"]:x["sha256"] for x in candidates}
    models=[]
    for c in candidates:
        path=Path(c["checkpoint"])
        if digest(path)!=c["sha256"]:
            raise ValueError("changed shortlisted checkpoint")
        model=SetTransformer(194 if c["condition"]["input"]=="Xnew" else 88)
        model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["model"])
        models.append(model.eval())
    cache=ExactTrackCache(prior/"stage-s/exact-cache","Xnew",{
          "phase_ii_module":digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
          "phase_iii_candidate":digest(runtime/"stage_s.py")})
    def missing():
        raise ValueError("expected accepted exact Validation cache")
    items=population("validation")
    assert len(items)==24
    banks=[]
    begin=monotonic()
    for i,item in enumerate(items):
        check()
        target=root/"banks"/label/f"{i:03}.json"
        if target.exists():
            receipt=load(target)
            if receipt["models"]!=identity or len(receipt["frames"])!=5:
                raise ValueError("incompatible shared bank checkpoint")
            banks.extend(receipt["frames"])
            continue
        core=cache.get(item,missing)
        with np.load(prior/"formal-heldout-cache"/f"{i:03}.npz",allow_pickle=False) as data:
            np.testing.assert_array_equal(data["feature_ids"],np.concatenate(core.feature_ids))
            core=replace(core,held_out=Response(*(data[k] for k in names)))
        track=RealTrack("validation",i,runtime/"base",loaded_track=core)
        inputs={kind:torch.from_numpy(descriptors({"X0":core.x0,**core.modules},kind,normalization).astype("float32"))
                for kind in set(c["condition"]["input"] for c in candidates)}
        frames=[]
        for f in (0,9,19,29,39):
            check()
            obj=track.frame(f)
            left,right=track.offsets[f:f+2]
            values={"Uniform":np.ones(right-left),"Numerical Oracle":obj["teacher"]}
            for c,m in zip(candidates,models,strict=True):
                cc=c["condition"]
                valid=torch.from_numpy(obj["v"]) if cc["domain"]=="Wv" else None
                with torch.no_grad():
                    w=weights(m(inputs[cc["input"]][left:right]),valid,
                              beta=.5 if valid is not None else 0.,temperature=c["temperature"]).numpy()
                if not np.isfinite(w).all() or abs(w.sum()-len(w))>1e-7:
                    raise ArithmeticError("invalid evaluation weights")
                values[c["id"]]=w
            landscape=track.landscape(obj,values,check)
            frames.append({"track":i,"frame":f,"landscape":landscape,
                           "probes":{k:track.probes(obj,w) for k,w in values.items()}})
        atomic_json(target,{"models":identity,"frames":frames})
        banks.extend(frames)
    if len(banks)!=120:
        raise ValueError("incomplete shared landscape population")
    scores={}
    for k in banks[0]["landscape"]["per_method"]:
        rows=[r["landscape"]["per_method"][k] for r in banks]
        scores[k]={"success_0p5":sum(r["success"]["0.5"] for r in rows),
                   "mean_so3":mean(r["so3_deg"] for r in rows),
                   "far_competitors":mean(r["competitive_far"] for r in rows),
                   "far_gap_median":median(r["far_minus_near"] for r in rows),
                   "held_probe_correct":mean(r["probes"][k]["held_out"]["correct"] for r in banks)}
    def rank(c):
        p=c["probes"]
        s=scores[c["id"]]
        return (p["invalid"],p["flat"],-s["success_0p5"],s["far_competitors"],-s["far_gap_median"],
                -s["held_probe_correct"],-p["margin"],-p["p05"],c["id"])
    eligible=[c for c in candidates if not c["probes"]["invalid"] and c["probes"]["flat"]<960]
    if not eligible:raise ValueError("no geometry-admissible checkpoint")
    ordered=sorted(eligible,key=rank)
    outcome={"status":label+"_SCIENTIFIC_ACCEPTED","banks":120,"historical_test_used":False,
             "winner":ordered[0],"ranked":[c["id"] for c in ordered],"scores":scores,"candidates":candidates,"wall_s":monotonic()-begin}
    atomic_json(root/f"{label}_FREEZE.json",outcome)
    return outcome


def train(config, output, seed, slot):
    condition=config["conditions"][0]
    manifest=output/"conditions"/(condition["id"]+".json")
    if manifest.exists() and load(manifest)!=config:
        raise ValueError("changed locked condition")
    if not manifest.exists():atomic_json(manifest,config)
    cmd=["taskset","-c",str(threads[slot]),sys.executable,"-B",str(Path(__file__).with_name("stage_vx_condition.py")),
         str(training),str(prior),str(runtime/"stage_s.py"),str(runtime/"base"),
         str(manifest),str(output),condition["id"],str(deadline),"--seed",str(seed),"--mask-cache",str(root/"observable-mask")]
    logpath=output/("training-"+condition["id"]+".log")
    with logpath.open("ab") as log:
        return subprocess.Popen(cmd,stdout=log,stderr=log)


def advance_jobs(jobs):
    import time as clock
    pending=list(jobs)
    running={}
    failures=[]
    while pending or running:
        while pending and len(running)<2 and within(180):
            slot=next(i for i in range(2) if i not in running)
            config,path,seed=pending.pop(0)
            marker=path/config["conditions"][0]["id"]/"STAGE_COMPLETE.json"
            if marker.is_file():continue
            running[slot]=(config,path,seed,train(config,path,seed,slot))
        if not running:break
        for slot,(config,path,seed,p) in list(running.items()):
            code=p.poll()
            if code is None:continue
            del running[slot]
            if code!=0:failures.append((config,path,seed,code))
        atomic_json(root/"LIVE_DOWNSTREAM.json",{"pending":len(pending),"running":len(running),
            "isolated":[{"cell":x[0]["conditions"][0]["id"],"seed":x[2],"exit":x[3]} for x in failures],"at":time()})
        if running:clock.sleep(20)
    if failures:
        atomic_json(root/"DOWNSTREAM_FAILURES.json",{"at":time(),"failures":[
          {"cell":x[0]["conditions"][0]["id"],"seed":x[2],"exit":x[3]} for x in failures]})
    return not (pending or failures)


stage_v=[]
baseline=next(c for c in state["conditions"] if c["action"]=="reuse_stage_a")
checkpoint=training/"N2"/"epoch-21.pt"
existing=load(checkpoint.with_suffix(".json"))
original_hash=existing["checkpoint_sha256"]
assert digest(checkpoint)==original_hash
frozen_probes={k:v for k,v in state["scores"]["N2/21"].items()}
stage_v.append({"id":baseline["id"]+"/21","condition":baseline,"epoch":21,"sha256":original_hash,
                "checkpoint":str(checkpoint),"temperature":0.,"probes":{"invalid":0,"flat":0,
                "accuracy":frozen_probes["held_out"],"margin":frozen_probes["hard_minimum"],"p05":frozen_probes["p05"]}})
for cell in state["conditions"]:
    if cell["action"]=="reuse_stage_a":continue
    roles,models=shortlist(root/cell["id"],cell)
    atomic_json(root/cell["id"]/"VALIDATION_SHORTLIST.json",{"roles":roles,"models":models})
    stage_v+=models
v=evaluate("STAGE_V",stage_v)
winner=v["winner"]["condition"]
x=make_condition(winner,"Xphysics")
current=benchmark_cost()
mode=winner["id"] if winner["id"] in current else "N2-W0-smooth-Xnew"
budget=current[mode]
atomic_json(root/"STAGE_X_PREPARED.json",{"input_matched":"Xnew/Xphysics","reference":v["winner"]["id"],
            "baseline_hours":30*budget["baseline_epoch_s"]/3600,"conservative_hours":30*budget["conservative_epoch_s"]/3600,
            "maximum_active_lease_usd":max(0,deadline-time()+240)*price/3600,"test_used":False})
xroot=root/"stage-x"
xconfig={"conditions":[x],"source_sha256":digest(root/"STAGE_V_FREEZE.json"),"historical_test_used":False}
if not advance_jobs([(xconfig,xroot,20261127)]):raise SystemExit(75)
_,models=shortlist(xroot/x["id"],x)
res=evaluate("STAGE_X",[v["winner"],*models])
winner_id=res["winner"]["condition"]["input"]
options={model["id"]:model for model in [v["winner"],*models] if model["condition"]["input"]!=winner_id}
other=next(options[k] for k in res["ranked"] if k in options)
seed_config={"historical_test_used":False,"source_sha256":digest(root/"STAGE_X_FREEZE.json")}
jobs=[]
for model in (res["winner"],other):
    cell=make_condition(model["condition"],model["condition"]["input"])
    for seed in (20261128,20261129):
        jobs.append((dict(seed_config,conditions=[cell]),root/"stage-r"/str(seed),seed))
if not advance_jobs(jobs):raise SystemExit(75)
seed_candidates=[]
for cfg,loc,seed in jobs:
    c=cfg["conditions"][0]
    _, shortlisted=shortlist(loc/c["id"],c)
    for model in shortlisted:
        model.update(id=model["id"]+f"/seed-{seed}",seed=seed)
    seed_candidates.extend(shortlisted)
evaluate("STAGE_R",[res["winner"],other,*seed_candidates])
atomic_json(root/"STAGE_R_TRAINING_COMPLETE.json",{"jobs":4,"seeds":[20261127,20261128,20261129],
            "paired_reference":"same Stage V setup with other frozen descriptor","historical_test_used":False})
final=root/"control"/"a_final_evaluate.py"
if final.exists():
    raise SystemExit(subprocess.call([sys.executable,"-B",str(final),*sys.argv[1:]]))
raise SystemExit(75)
