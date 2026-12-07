"""Cloud-only entry point for one declared Line A job on the frozen population."""
from __future__ import annotations

import argparse
import os
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from ..archive import Archive, BASE
from ..common import PROTOCOL, Job, atomic_json, file_digest, identity, population
from .data import ArchiveProvider, LazyTrack
from .runner import run, train_module_scales
from .training import features, key
from .descriptors import History

X0_FIELDS = tuple("mechanism source_strength scan_az_gaps scan_ring scan_support xyz range_m azimuth_deg elevation_deg cov_eigenvalues cov_principal cov_normal geometry geometry_degenerate neighbor_distance neighborhood_support pre_visibility pre_edge_distance pre_edge_count pre_edge_direction pre_edge_direction_consistency pre_border_distance pre_uv".split())
BASE_COMMIT = "1c8191b73eedd34561733a2536c5ff2b463bbba8"
V1_PATH = "docs/ocamo/studies/conditional-ocamo-training-2026-11-27"


def read_protocol(name):
    return json.loads((PROTOCOL/name).read_bytes())


def require_checkout(checkout):
    head = subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
    if head != BASE_COMMIT:
        raise ValueError("source checkout must be the pinned base")


def frozen_module(checkout, name):
    path = checkout/V1_PATH/f"{name}.py"
    payload = subprocess.check_output(["git","-C",str(checkout),"show",f"{BASE_COMMIT}:{V1_PATH}/{name}.py"])
    if payload != path.read_bytes():
        raise ValueError(f"frozen source changed: {path}")
    spec = importlib.util.spec_from_file_location(f"_phase_ii_frozen_{name}",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_track(archive, track, metadata, frozen_data, descriptor, history=None, held_out=False):
    geometry = None
    if descriptor != "X0":
        geometry, _ = archive.geometry(track,metadata)
    def observed(_, __, ___, token, packet):
        pose,k,size,_ = geometry[track.tokens.index(token)]
        points = (packet["xyz"]-pose[:3,3])@pose[:3,:3]
        return packet["feature_id"], dict(points_camera=points,intrinsics=k,
                                          image_edges=packet["image_edge_xy"],image_size=size)
    keys = ("conditions","feature_id","delta","weights","gt_loss",*X0_FIELDS)
    if descriptor != "X0":
        keys += ("image_edge_xy",)
    provider = ArchiveProvider(archive.root/"oracle/archive/nuScenes",frozen_data,
                               read_protocol("v1_response_scales.json"),
                               read_protocol("oracle_design.json")["radii_deg"], observed if geometry else None,
                               lambda index:archive.packet(track,index,keys=keys), held_out=held_out)
    row = dict(scene=track.scene,camera=track.camera,condition=track.condition,partition=track.partition,
               observations=track.tokens)
    result = provider.track(row)
    if history:
        from .runner import history_track

        states = []
        offsets = np.r_[0, np.cumsum(result.response.counts)]
        for index, (pose, _, _, _) in enumerate(geometry):
            rows = slice(offsets[index],offsets[index+1])
            jac_and_loss = result.modules["XJ"][rows]
            visible = result.modules["XV"][rows,8] == 0
            derivatives = np.where(np.isfinite(jac_and_loss[:,6:]),jac_and_loss[:,6:],0.)
            state = np.r_[derivatives.mean(0),visible.mean(),np.isfinite(jac_and_loss[:,6]).mean()]
            states.append((pose[:3,:3],state))
        result = history_track(result,{(result.scene,result.camera):states},history)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["A0","A1","A2","A3","A4","A5"])
    parser.add_argument("--checkout",type=Path)
    parser.add_argument("--archive",type=Path,default=BASE)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--loss",choices=["G0","R","M","C"],default="R")
    parser.add_argument("--descriptor",default="X0")
    parser.add_argument("--schedule",default="Tmix")
    parser.add_argument("--epoch-budget",type=int)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--original-checkpoint-member")
    parser.add_argument("--diagnostic-pairs",type=int,choices=range(1,25),metavar="1..24",default=1)
    parser.add_argument("--cpu-threads",type=int,default=2)
    parser.add_argument("--tau",type=float,choices=[.01,.1],default=None)
    parser.add_argument("--mu",type=float,choices=[1.,10.],default=1.)
    parser.add_argument("--a4-validation-receipt",type=Path)
    parser.add_argument("--history",choices=["H5","H10","Hexp"])
    parser.add_argument("--seed",type=int,choices=[20261127,20261128,20261129],default=20261127)
    args = parser.parse_args()
    if args.stage == "A1":
        result = run("A1",{}, {})
    else:
        if not args.execute or args.checkout is None:
            parser.error("real workloads require --execute and --checkout")
        if not 1 <= args.cpu_threads <= 8:
            parser.error("CPU threads must be between 1 and 8")
        torch.set_num_threads(args.cpu_threads)
        require_checkout(args.checkout)
        frozen, data = (frozen_module(args.checkout,n) for n in ("model","data"))
        archive = Archive(args.archive)
        design = read_protocol("oracle_design.json")
        preprocessing = read_protocol("v1_descriptor_preprocessing.json")
        scales = {"X0":(preprocessing["mean"],preprocessing["std"])}
        pilot = population("train",pilot=True)
        permitted = population("train") if args.stage!="A0" else pilot
        validation = population("validation")
        if args.pilot:
            permitted, validation = pilot[:1],validation[:1]
        receipt_id = None
        if args.stage == "A5":
            if not args.a4_validation_receipt or not args.history or args.descriptor=="X0":
                parser.error("A5 requires an approved A4 validation receipt, a history mode and Xnew")
            receipt = json.loads(args.a4_validation_receipt.read_bytes())
            if (receipt.get("stage") != "A4" or receipt.get("partition") != "validation"
                    or receipt.get("phase_ii_history_gate") != "ACCEPTED"
                    or receipt.get("baseline_commit") != BASE_COMMIT
                    or receipt.get("population_sha256") != file_digest(PROTOCOL/"population.json")):
                parser.error("A4 receipt does not match the frozen Validation history gate")
            receipt_id = file_digest(args.a4_validation_receipt)
        need_extended = args.descriptor!="X0" or args.stage=="A2"
        do_bank = not args.pilot and args.stage in {"A0","A3","A4","A5"}
        geometry_tracks = (permitted + validation if need_extended else
                           permitted if do_bank and args.stage=="A0" else
                           validation if do_bank else ())
        metadata = archive.camera_metadata(geometry_tracks) if geometry_tracks else None
        variant = "Xnew" if need_extended else "X0"
        cache=None
        cache_path=os.environ.get("OCAMO_EXACT_TRAIN_CACHE")
        if cache_path and args.stage in {"A3","A4"}:
            from .exact_cache import ExactTrackCache

            manifest=PROTOCOL.parents[1]/"DEPLOYMENT_MANIFEST.json"
            cache=ExactTrackCache(cache_path,variant,{"deployment":file_digest(manifest)})
        def proxy(t):
            def load():
                return load_track(archive,t,metadata,data,variant,args.history if receipt_id else None,
                                  held_out=args.stage=="A0")
            return LazyTrack(t.scene,t.camera,t.condition,t.partition,
                             load if cache is None else lambda:cache.get(t,load))
        train_tracks = [proxy(t) for t in permitted]
        val_tracks = [proxy(t) for t in validation] if args.stage!="A0" else []
        if need_extended:
            scales.update(train_module_scales(train_tracks))
        ctx = dict(frozen_model=frozen,train_tracks=train_tracks,validation_tracks=val_tracks,
                   scales=scales,checkpoint=args.output.with_suffix(".pt"),
                   identity=identity(dict(base=BASE_COMMIT,stage=args.stage,archive=str(args.archive),
                                          population=file_digest(PROTOCOL/"population.json"),
                                          responses=file_digest(PROTOCOL/"v1_response_scales.json"),
                                          pilot=args.pilot, history=args.history, a4_receipt=receipt_id)))
        if do_bank:
            from importlib import import_module
            from .bank import bank_metrics

            sys.path.insert(0,str(args.checkout.resolve()))
            core = import_module("ocamo.full_method.core")
            lookup = {(t.scene,t.camera):t for t in geometry_tracks}
            def evaluate_bank(t, weights):
                return bank_metrics(archive,lookup[t.scene,t.camera],metadata,core,t.response.counts,weights)
            ctx["bank_evaluator"] = evaluate_bank
        options = dict(loss=args.loss,descriptor=args.descriptor,schedule=args.schedule,
                       seed=args.seed,tau=args.tau,mu=args.mu,
                       signed_tolerance=design["probe_loss_tie"],residual_tolerance=1e-8,
                       lp_timeout_seconds=30.,qp_iterations=150)
        if args.epoch_budget is not None:
            if not args.pilot and args.epoch_budget != 30:
                parser.error("the formal matched training budget is 30 epochs")
            options["epochs"]=args.epoch_budget
        elif args.pilot:
            options["epochs"]=1
        if args.stage == "A0":
            if args.pilot:
                from .runner import _weights_at_window
                from .weight_space import max_margin, constrained_response

                from time import perf_counter
                from .evaluation import evaluate

                specification = permitted[0]
                job = Job(args.output.parent / f"{args.output.stem}-windows",
                          {"frozen_context": ctx["identity"], "scene": specification.scene,
                           "camera": specification.camera}, options)

                def audit(previous):
                    stage_start = perf_counter()
                    t = train_tracks[0].load()
                    measurements = {
                        "descriptor_and_archive_load_seconds": perf_counter() - stage_start,
                        "feature_counts": t.response.counts.tolist(),
                        "descriptor_shapes": {k: list(v.shape) for k, v in t.modules.items()},
                        "descriptor_missing_counts": {
                            k: np.count_nonzero(~np.isfinite(v), axis=0).tolist()
                            for k, v in t.modules.items()
                        },
                        "X0_shape": list(t.x0.shape),
                        "descriptor_bytes_in_memory": t.x0.nbytes + sum(v.nbytes for v in t.modules.values()),
                        "construction": evaluate(t.response,t.teacher,t.teacher,options["signed_tolerance"]),
                        "held_out": evaluate(t.held_out,t.teacher,t.teacher,options["signed_tolerance"]),
                        "joint_constraint_witness": "same archived oracle weights for all windows",
                    }
                    completed = (previous or {}).get("windows", [])
                    windows = list(completed)
                    for end in (1, 5, 10, 20, 40):
                        if any(window["prefix"] == end for window in windows):
                            continue
                        ns, q, z, y = _weights_at_window(t,0,end)
                        w, lp = max_margin(z,ns,options["lp_timeout_seconds"])
                        qp = None
                        if lp["status"] == "ACCEPTED":
                            oracle_floor = float(min(z @ y))
                            gamma = oracle_floor + .5 * (lp["gamma"] - oracle_floor)
                            _, qp = constrained_response(q,z,y,ns,gamma,(y+w)*.5,options["qp_iterations"],
                                                         timeout_seconds=60.)
                        windows.append(dict(prefix=end, lp=lp, qp=qp, features=len(y),
                                            lp_variables=len(y)+1, qp_variables=len(y)+len(q),
                                            lp_constraints=len(ns)+len(z),
                                            qp_constraints=len(ns)+len(q)+len(z),
                                            lp_matrix_nonzeros=int(np.count_nonzero(z)+len(y)+len(z)),
                                            qp_matrix_nonzeros=int(np.count_nonzero(q)+np.count_nonzero(z)+len(y)+len(q))))
                        job.save(dict(status="running", windows=windows))
                    return dict(track=key(t), windows=windows, **measurements)

                result = job.execute(audit)
            else:
                if not args.original_checkpoint_member:
                    parser.error("real A0-G needs the exact v1 M2-G checkpoint manifest member")
                p = archive.checked(args.original_checkpoint_member)
                snapshot = torch.load(p,weights_only=True)
                def with_original(spec):
                    def advance():
                        t = spec.load()
                        with torch.no_grad():
                            x = features(t,"X0",scales)
                            m = frozen.Predictor("M2",x.shape[1])
                            m.load_state_dict(snapshot["model"])
                            t.m2_g = m(x,torch.as_tensor(t.response.counts)).numpy()
                        return t
                    return LazyTrack(spec.scene,spec.camera,spec.condition,spec.partition,advance)
                results = []
                for specification in train_tracks:
                    job = Job(args.output.parent/f"{args.output.stem}-tracks"/f"{specification.scene}-{specification.camera}",
                              {"frozen_context":ctx["identity"],"original_checkpoint_hash":file_digest(p),
                               "scene":specification.scene,"camera":specification.camera}, options)
                    results.append(job.execute(lambda _:run(args.stage,dict(ctx,pilot_tracks=[with_original(specification)]),options)[0]))
                result = dict(tracks=results)
        elif args.stage == "A2":
            from importlib import import_module
            from .diagnostic import at_online_estimates
            from .runner import descriptor_audit

            sys.path.insert(0,str(args.checkout.resolve()))
            core = import_module("ocamo.full_method.core")
            records = []
            for index, (train_spec, val_spec) in enumerate(zip(permitted, validation)):
                if index >= args.diagnostic_pairs:
                    break
                train_fixed = train_tracks[index].load()
                val_fixed = val_tracks[index].load()
                fixed = descriptor_audit(train_fixed, val_fixed, scales)
                train_dynamic, train_trace = at_online_estimates(
                    archive,train_spec,metadata,train_fixed,core,data,X0_FIELDS,20)
                val_dynamic, val_trace = at_online_estimates(
                    archive,val_spec,metadata,val_fixed,core,data,X0_FIELDS,20)
                dynamic = descriptor_audit(train_dynamic,val_dynamic,scales)
                records.append(dict(train=key(train_fixed),validation=key(val_fixed),
                                    fixed=fixed,dynamic=dynamic,
                                    train_visibility_changes=float(np.mean([r["visible_status_changes"] for r in train_trace])),
                                    validation_visibility_changes=float(np.mean([r["visible_status_changes"] for r in val_trace]))))
            result = dict(status="ACCEPTED",matched_pairs=records,anchor="original_sgdschaul_uniform")
        else:
            job = Job(args.output.parent/f"{args.output.stem}-job",{"frozen_context":ctx["identity"]},options)
            execution = job.execute(lambda _:run("A4" if args.stage=="A5" else args.stage,ctx,options))
            result = dict(status=execution["status"], result=execution)
            if args.stage == "A5":
                result.update(stage="A5", a4_receipt_sha256=receipt_id, history=args.history)
    atomic_json(args.output,result)


if __name__ == "__main__":
    main()
