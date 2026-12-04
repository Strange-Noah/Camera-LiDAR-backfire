"""Phase IV Module I serial replay and fixed-geometry candidate worker."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from dataclasses import asdict
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from phase_ii.archive import Archive
from phase_ii.common import PROTOCOL, WorkLimitExceeded, population
from phase_ii.line_a.cloud import X0_FIELDS, frozen_module, load_track
from phase_ii.line_a.descriptors import conservative_certificate, physical_descriptors
from phase_ii.line_a.online import ObservedFrame, measured_so3
from phase_ii.line_a.responses import validate_weights
from phase_ii.line_b.derivatives import feature_derivatives
from phase_iii.diagnostics import descriptors
from phase_iii.execution import RealTrack, array_save, atomic_json, digest
from phase_iii.geometry import Bank, right_probe, signed_matrix
from phase_iii.pilot import RADII
from phase_iii.networks import ResponsePredictor, SetTransformer, weights
from phase_iii.teacher import Domain, mirror
from ocamo.full_method import core
from pretest import FIXED_BANK_FRAMES, STAGE_R_STATUS, authorize
from paired import paired_scene_interval


training,phase_iii_results,runtime,root=(Path(arg).resolve() for arg in sys.argv[1:5])
if root == phase_iii_results or phase_iii_results in root.parents or root in phase_iii_results.parents:
    raise ValueError("Phase IV outputs must be isolated from Phase III")
control = Path(__file__).resolve().parent
deadline=int(sys.argv[5])
torch.set_num_threads(1)


def read(path):
    return json.loads(path.read_bytes())


def check():
    if time.time()+100>=deadline or (root/"BUDGET_STOP").exists():
        raise WorkLimitExceeded("bounded final evaluation deadline")


def load_model(path, sha, model):
    if digest(path)!=sha:
        raise ValueError("final checkpoint identity changed")
    package=torch.load(path,weights_only=True,map_location="cpu")
    model.load_state_dict(package["model"])
    return model.eval()


def causal(frames, prediction, truth, original_scalar=False, capture=None):
    tracker=core.PaperTracker()
    trace=[]
    time_origin=None
    previous_finish=0.
    for i,frame in enumerate(frames):
        check()
        started=time.perf_counter()
        before=tracker.theta.copy()
        w,details=prediction(frame,before,i)
        validate_weights(w,np.asarray([len(frame.point_xyz)]))
        calls=0
        loss_seconds=0.
        def loss(x):
            nonlocal calls,loss_seconds
            if calls>=7:
                raise ValueError("unfrozen online stencil")
            t=time.perf_counter()
            if original_scalar:
                width,height=frame.sensors["image_size"]
                val=core.loss(frame.tree,frame.point_xyz,frame.pose,frame.sensors["intrinsics"],(height,width),x)
            else:
                val=float(w@frame.feature_terms(x,core.camera_points,core.project))
            loss_seconds+=time.perf_counter()-t
            calls+=1
            return val
        tracker_step=tracker.update(loss)
        wall=time.perf_counter()-started
        if time_origin is None:time_origin=frame.observation_micros
        available=(frame.observation_micros-time_origin)*1e-6
        started_at=max(available,previous_finish)
        previous_finish=started_at+wall
        if capture is not None:
            capture(i, frame, before, w, tracker.theta)
        trace.append({"observation":i+1,"theta":tracker.theta.tolist(),"theta_before":before.tolist(),
                      "optimizer_step":tracker_step,"available_s":available,"output_s":previous_finish,
                      "logical_frame_requests":calls,"loss_s":loss_seconds,"end_to_end_s":wall,
                      "nonzero_fraction":float(np.mean(w>1e-9)),**details})
    if len(trace)!=40 or sum(x["logical_frame_requests"] for x in trace)!=280:
        raise ValueError("full 40-frame frozen online comparison required")
    return measured_so3(trace,truth)


def model_dynamic(track, models, data, norms, n3_step, conditional,edge_radius):
    t=track.track
    response=t.response
    def predictor(frame,theta,i,arm):
        begin=time.perf_counter()
        points,vis,extra=frame.observable(theta,core.camera_points,core.project,edge_radius)
        x0=data.inputs(frame.static_x0,dynamic=extra)[0]
        from phase_ii.line_a.training import standardize
        if arm=="Conditional v1":
            x=standardize(x0,*conditional["normalization"])
            took=time.perf_counter()-begin
            start=time.perf_counter()
            with torch.no_grad():
                w=conditional["model"](x,torch.as_tensor([len(x)])).detach().numpy()
            return w,{"descriptor_s":took,"network_s":time.perf_counter()-start,
                      "solver_and_projection_s":0.,"visible_fraction":float(vis.mean())}
        physical=physical_descriptors(dict(frame.sensors,points_camera=points),
                                      conservative_certificate,b1_certificates=True)
        config, model=models[arm]
        x=torch.from_numpy(descriptors({"X0":x0,**physical},config["input"],norms).astype("float32"))
        valid=None
        if config["domain"]=="Wv":
            k=frame.sensors["intrinsics"]; _,near=frame.tree.query(extra["pre_uv"][vis],k=10)
            _,g,h=feature_derivatives(points[vis],k,frame.tree.data[near])
            axes=np.tile(track.axes,(3,1))
            coeff=np.column_stack(((g@axes.T)/response.scale_a,
                                   np.einsum("ja,nab,jb->nj",axes,h,axes)/response.scale_c))
            obs=np.zeros(len(x),dtype=bool)
            obs[vis]=np.isfinite(coeff).all(1)&(np.linalg.norm(coeff,axis=1)>1e-8)
            valid=torch.from_numpy(obs)
        took=time.perf_counter()-begin
        start=time.perf_counter()
        with torch.no_grad(): raw=model(x)
        model_s=time.perf_counter()-start
        start=time.perf_counter()
        if arm=="N3":
            q=signed_matrix(raw.double().numpy(),response.radii,response.scale_a,response.scale_c)
            value,cert=mirror(q,Domain(np.zeros(len(x),dtype=bool)),16,n3_step)
        else:
            with torch.no_grad():
                value=weights(raw,valid,beta=.5 if valid is not None else 0.,
                              temperature=config["temperature"]).numpy()
            cert=None
        shift=float(np.nanmean(np.abs(x0-frame.reference_x0))) if hasattr(frame,"reference_x0") else None
        return value,{"descriptor_s":took,"network_s":model_s,"solver_and_projection_s":time.perf_counter()-start,
                      "visible_fraction":float(vis.mean()),"x0_dynamic_mean_abs_shift":shift,"solver":cert}
    return predictor


stage_x_path = phase_iii_results / "STAGE_X_FREEZE.json"
stage_v_path = phase_iii_results / "STAGE_V_FREEZE.json"
stage_x = read(stage_x_path)
chosen = stage_x["winner"]
if (chosen["epoch"], chosen["condition"]["input"], chosen["condition"]["domain"],
        Path(chosen["checkpoint"]).resolve()) != (21, "Xnew", "W0", training / "N2" / "epoch-21.pt"):
    raise ValueError("Phase IV N2 winner identity changed")
if chosen["temperature"] != 0:
    raise ValueError("Phase IV requires the frozen hard projection")
conditional_lock = control / "conditional-v1.json"
cond_lock = read(conditional_lock)
n3_path = training / "N3" / "epoch-08.pt"
n3_sha = read(n3_path.with_suffix(".json"))["checkpoint_sha256"]
identities = {
    "code": {name: digest(control/name) for name in
             ("a_final_evaluate.py", "pretest.py", "ceilings.py", "paired.py", "response_neighbors.py",
              "approximate_groups.py", "online_ablation.py", "descriptor_frame.py", "matched_bank.py",
              "cumulative.py", "PROTOCOL.md")},
    "population_sha256": digest(PROTOCOL / "population.json"),
    "stage_v_sha256": digest(stage_v_path), "stage_x_sha256": digest(stage_x_path),
    "conditional_v1_definition_sha256": digest(conditional_lock),
    "models": {"Conditional v1": cond_lock["sha256"], "N2": chosen["sha256"], "N3": n3_sha},
    "train_normalization_sha256": digest(training / "A_FORMAL_NORMALIZATION.json"),
    "n3_mirror_sha256": digest(training / "A_FORMAL_N3_MIRROR.json"),
}
path = root / "PRETEST_FREEZE.json"
authorize(path, control/"PROTOCOL_AMENDMENT.md", stage_x, identities)
freeze_sha = digest(path)
archive=Archive()
c_path=archive.checked(cond_lock["member"])
if digest(c_path)!=cond_lock["sha256"]:
    raise ValueError("unverified original Conditional v1 checkpoint")
model_code=frozen_module(runtime/"base","model")
data=frozen_module(runtime/"base","data")
conditional_model=load_model(c_path,cond_lock["sha256"],model_code.Predictor("M2",106))
norms={k:tuple(np.asarray(a) for a in v) for k,v in read(training/"A_FORMAL_NORMALIZATION.json").items()}
conditional_package=torch.load(c_path,weights_only=True,map_location="cpu")
scales=tuple(np.asarray(conditional_package["preprocessing"][key]) for key in ("mean","std"))
if any(s.shape!=(53,) for s in scales) or not np.all(scales[1]>0):
    raise ValueError("original checkpoint preprocessing mismatch")
conditional={"model":conditional_model,"normalization":scales}
model_n3=load_model(n3_path,n3_sha,ResponsePredictor(194))
model_n2=load_model(Path(chosen["checkpoint"]),chosen["sha256"],
                     SetTransformer(194 if chosen["condition"]["input"]=="Xnew" else 88))
n3_step=read(training/"A_FORMAL_N3_MIRROR.json")["selected"]
models={"N2":(dict(chosen["condition"],temperature=chosen["temperature"]),model_n2),
        "N3":({"input":"Xnew","domain":"W0","temperature":0.},model_n3)}
def fixed_landscape(track, obj, fixed_weights, track_index, frame_index):
    receipt_path = root / "fixed-matrices" / f"{track_index:03}-{frame_index:02}.json"
    if receipt_path.exists():
        saved = read(receipt_path)
        if (saved["freeze_sha256"] != freeze_sha
                or digest(root/saved["matrix"]["path"]) != saved["matrix"]["sha256"]):
            raise ValueError("published fixed-matrix checkpoint failed identity readback")
        return saved
    # Store the exact matrix drawn from Bank's original per-feature evaluations.
    camera = obj["camera"]
    evaluator = obj["evaluator"]
    rows = []

    def evaluate(theta):
        check()
        terms = np.asarray(evaluator.terms(camera, theta)[1], dtype=np.float64)
        rows.append(terms.copy())
        return terms

    bank = Bank(np.column_stack(list(fixed_weights.values())), evaluate)
    targets = [right_probe(track.gt, delta) for delta in obj["packet"]["candidate_bank_rad"]]
    radial = [right_probe(track.gt, axis*np.deg2rad(radius)*side)
              for axis in track.directions for radius in RADII for side in (1, -1)]
    phases = bank.refine(np.zeros(3), track.gt, (("archive", targets), ("frozen probes", radial)))
    matrix = np.stack(rows)
    rotations = np.asarray(bank.candidates)
    feature_ids = np.asarray(obj["id"])
    scores = np.asarray(bank.losses)
    if matrix.shape != (len(rotations), len(feature_ids)):
        raise ValueError("shared Loss matrix does not match candidates and ordered features")
    np.testing.assert_allclose(matrix @ bank.weights, scores, rtol=1e-12, atol=1e-10)
    matrix_path = root / "fixed-matrices" / f"{track_index:03}-{frame_index:02}.npz"
    if matrix_path.exists():
        with np.load(matrix_path, allow_pickle=False) as old:
            if (str(old["freeze_sha256"]) != freeze_sha or not np.array_equal(old["rotations_rad"], rotations)
                    or not np.array_equal(old["feature_ids"], feature_ids)
                    or not np.array_equal(old["feature_losses"], matrix)):
                raise ValueError("existing matrix identity or contents changed")
    else:
        array_save(matrix_path, rotations_rad=rotations, feature_ids=feature_ids,
                   feature_losses=matrix, freeze_sha256=np.asarray(freeze_sha))
    metrics = bank.metrics(track.gt, track.tolerance["absolute"] * len(feature_ids),
                           track.tolerance["relative"], 0)
    result = {"freeze_sha256": freeze_sha, "candidates": rotations.tolist(), "phases": phases, "sources": [sorted(x) for x in bank.sources],
            "methods": list(fixed_weights), "losses": scores.tolist(),
            "per_method": dict(zip(fixed_weights, metrics, strict=True)),
            "matrix": {"path": str(matrix_path.relative_to(root)), "sha256": digest(matrix_path),
                       "shape": list(matrix.shape), "dtype": str(matrix.dtype)},
            "duplicate_candidates": bank.reuse, "rejected": bank.rejected,
            "accounting": asdict(evaluator.accounting)}
    atomic_json(receipt_path, result)
    return result


items=population("test")
if len(items)!=108:raise ValueError("frozen Historical Test population changed")
metadata=archive.camera_metadata(items)
for i,item in enumerate(items):
    check()
    target=root/"final"/f"{i:03}.json"
    if target.exists():
        restored = read(target)
        if restored["freeze"] != freeze_sha or restored["track"] != i:
            raise ValueError("recovered Test changed identity")
        banks = [f["bank"]["matrix"] for f in restored["probes"] if "bank" in f]
        if len(banks) != len(FIXED_BANK_FRAMES) or any(digest(root / b["path"]) != b["sha256"] for b in banks):
            raise ValueError("recovered Test matrix failed independent checksum")
        states = [f["online_state"] for f in restored["probes"] if "online_state" in f]
        if len(states) != len(FIXED_BANK_FRAMES) or any(digest(root / a["path"]) != a["sha256"] for a in states):
            raise ValueError("recovered N2 state snapshot failed independent checksum")
        continue
    started=time.monotonic()
    t=load_track(archive,item,metadata,data,"Xnew",held_out=True)
    tr=RealTrack("test",i,runtime/"base",loaded_track=t)
    predict=model_dynamic(tr,models,data,norms,n3_step,conditional,cond_lock["edge_support_px"])
    archive_descriptors={"X0":t.x0,**t.modules}
    matrices={c:torch.from_numpy(descriptors(archive_descriptors,c,norms).astype("float32"))
              for c in ("Xnew","Xphysics")}
    from phase_ii.line_a.training import standardize
    cond_matrix=standardize(t.x0,*scales)
    probes=[]
    for f in range(40):
        check()
        obj=tr.frame(f)
        left,right=tr.offsets[f:f+2]
        values={"Uniform":np.ones(right-left),"Numerical Oracle":obj["teacher"]}
        with torch.no_grad():
            values["Conditional v1"]=conditional["model"](cond_matrix[left:right],torch.as_tensor([right-left])).numpy()
            for name,(c,model) in models.items():
                output=model(matrices[c["input"]][left:right])
                if name=="N3":
                    resp=t.response
                    q=signed_matrix(output.double().numpy(),resp.radii,resp.scale_a,resp.scale_c)
                    values[name],_=mirror(q,Domain(np.zeros(len(output),dtype=bool)),16,n3_step)
                else:
                    valid=torch.from_numpy(obj["v"]) if c["domain"]=="Wv" else None
                    values[name]=weights(output,valid,beta=.5 if valid is not None else 0.,temperature=c["temperature"]).numpy()
        row={"frame":f,"probes":{name:tr.probes(obj,w) for name,w in values.items()}}
        if f in FIXED_BANK_FRAMES:
            row["bank"] = fixed_landscape(tr, obj, values, i, f)
        probes.append(row)
    def frames():
        for f,(pose,k,size,timestamp) in enumerate(tr.geometry):
            packet=archive.packet(item,f,keys=(*X0_FIELDS,"image_edge_xy"))
            frame=ObservedFrame(item.tokens[f],{n:packet[n] for n in X0_FIELDS},
                    dict(intrinsics=k,image_size=size,image_edges=packet["image_edge_xy"]),
                    pose,packet["xyz"],cKDTree(packet["image_edge_xy"]))
            frame.observation_micros=timestamp
            frame.reference_x0=t.x0[tr.offsets[f]:tr.offsets[f+1]]
            yield frame
    def capture(f, frame, before, w, after):
        if f not in FIXED_BANK_FRAMES:
            return
        state_path = root / "online-state" / f"{i:03}-{f:02}.npz"
        array_save(state_path, theta_before_rad=before, theta_after_rad=after, weights=w,
                   feature_ids=np.asarray(t.feature_ids[f]), freeze_sha256=np.asarray(freeze_sha))
        probes[f]["online_state"] = {"path": str(state_path.relative_to(root)), "sha256": digest(state_path)}

    online={}
    for arm in ("Original OCaMo","Uniform","Numerical Oracle","Conditional v1","N2","N3"):
        def weights_at(frame,theta,f):
            if arm in ("Original OCaMo","Uniform"):return np.ones(len(frame.point_xyz)),{}
            if arm=="Numerical Oracle":return t.teacher[tr.offsets[f]:tr.offsets[f+1]],{}
            return predict(frame,theta,f,arm)
        online[arm]=causal(frames(),weights_at,tr.gt,original_scalar=arm=="Original OCaMo",
                           capture=capture if arm=="N2" else None)
    atomic_json(target,{"freeze":digest(path),"track":i,"scene":hashlib.sha256(item.scene.encode()).hexdigest()[:16],
                        "probes":probes,"online":online,"runtime_s":time.monotonic()-started})
def stable(trace,threshold):
    streak=0
    for i,row in enumerate(trace):
        streak=streak+1 if row["so3_degrees"]<=threshold else 0
        if streak==5:return row["output_s"]
    return None

values=defaultdict(lambda:defaultdict(list))
bank_metrics=defaultdict(list)
last_weights=defaultdict(list)
arm_metrics={}
for i in range(108):
    check()
    data=read(root/"final"/f"{i:03}.json")
    if len(data["probes"])!=40 or sum("bank" in f for f in data["probes"])!=5:
        raise ValueError("invalid final fixed-weight Historical Test coverage")
    for method,trace in data["online"].items():
        if len(trace)!=40:raise ValueError("invalid final online population")
        row={"final_so3":trace[-1]["so3_degrees"],"p50_e2e_s":median(f["end_to_end_s"] for f in trace)}
        for name in (.5,1.,2.):
            t=stable(trace,name)
            row[f"stable_{name}"]=float(t is not None)
            row[f"legacy_time_to_last_output_{name}"]=t if t is not None else trace[-1]["output_s"]
        values[method][data["scene"]].append(row)
        if arm_metrics.get(method) is None:
            arm_metrics[method] = {}
        arm_metrics[method][(data["scene"], i)] = row
    for f in data["probes"]:
        for method,p in f["probes"].items():
            last_weights[method].append((p["held_out"]["correct"],p["held_out"]["hard_minimum"]))
        if "bank" in f:
            for method,b in f["bank"]["per_method"].items():
                bank_metrics[method].append((b["success"]["0.5"],b["so3_deg"],b["competitive_far"]))
scores={}
for arm,scene in values.items():
    if len(scene)!=18 or any(len(x)!=6 for x in scene.values()):
        raise ValueError("frozen 18-scene matched population violated")
    samples=[x for group in scene.values() for x in group]
    scores[arm]={"online":{key:mean(x[key] for x in samples) for key in samples[0]},
      "online_final_median":median(x["final_so3"] for x in samples),
      "online_final_p90_p95":np.quantile([x["final_so3"] for x in samples], [0.9, 0.95]).tolist()}
    if arm=="Original OCaMo":
        scores[arm]["fixed_geometry_reference"]="Uniform on the same frozen feature population"
    else:
        scores[arm]["fixed_bank"]={"count":len(bank_metrics[arm]),"success_0p5":sum(x[0] for x in bank_metrics[arm]),
            "mean_so3_deg":mean(x[1] for x in bank_metrics[arm]),"far_competitors":mean(x[2] for x in bank_metrics[arm])}
        scores[arm]["fixed_probes"]={"frames":len(last_weights[arm]),"held_correct":mean(x[0] for x in last_weights[arm]),
            "held_hard_minimum":mean(x[1] for x in last_weights[arm])}
metrics = ("final_so3", "stable_0.5", "stable_1.0", "stable_2.0",
           "legacy_time_to_last_output_0.5")
pairs = {}
for reference in ("Uniform", "Conditional v1", "Numerical Oracle", "Original OCaMo"):
    pairs[reference] = {}
    for method in arm_metrics:
        if method == reference:
            continue
        pairs[reference][method] = {
            key: paired_scene_interval(
                {identity: row[key] for identity, row in arm_metrics[reference].items()},
                {identity: row[key] for identity, row in arm_metrics[method].items()},
                seed=20261130, draws=2000,
            ) for key in metrics
        }
atomic_json(root/"FINAL_SCIENTIFIC_SUMMARY.json",{"population":108,"scenes":18,"banks":540,"per_method":scores,
    "paired_by_reference":pairs,"timing":"causal serialized output from observed timestamps and measured per-update time",
    "freeze":digest(path),"stage_v_sha256":digest(stage_v_path),
    "stage_x_sha256":digest(stage_x_path),"stage_r_status":STAGE_R_STATUS})
atomic_json(root / "MODULE_I_SERIAL_WORKER_COMPLETE.json", {
    "status": "STAGE_COMPLETE", "tracks": 108, "banks": 540, "pretest_freeze_sha256": freeze_sha,
    "summary_sha256": digest(root / "FINAL_SCIENTIFIC_SUMMARY.json"),
})
