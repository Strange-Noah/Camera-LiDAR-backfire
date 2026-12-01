"""Bounded A-I real Train pilot. The caller supplies an approved mounted root and inventory."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import os
from time import time, perf_counter

import numpy as np

from .geometry import Bank, response_matrix, right_probe, signed_metrics
from .teacher import Domain, boundary_contribution, discrete_controls, discretization_error, max_margin, response_teacher

FRAMES = (0, 9, 19, 29, 39)
RADII = (.005, .01, .05, .1, .25, .5, 1, 2, 5, 10)


def matrix(obj, sl):
    return response_matrix(obj.odd[sl], obj.even[sl], obj.radii, obj.scale_a, obj.scale_c)


def interior_reports(b, w, cert):
    return {str(t): boundary_contribution(b, w, cert["lambda_"], t) for t in (1e-8, 1e-6, 1e-4)}


def frame_identity(feature_ids, p, b):
    digest = sha256()
    for row in (feature_ids, p, b):
        a = np.ascontiguousarray(row)
        digest.update(repr((a.shape, a.dtype.str)).encode())
        digest.update(a.view(np.uint8))
    return digest.hexdigest()


def pilot_track(index, output, checkout, inventory, deadline, provenance):
    from phase_ii.archive import Archive, prepare_frame
    from phase_ii.common import Job, WorkLimitExceeded, file_digest, population
    from phase_ii.line_a.cloud import frozen_module, load_track, read_protocol
    from phase_ii.line_b.derivatives import feature_derivatives
    from phase_ii.line_b.exact import RAEE

    tracks = population("train", pilot=True)
    if len(tracks) != 12 or not 0 <= index < 12:
        raise ValueError("only the original Train pilot population is admitted")
    source = tracks[index]
    if provenance.get("candidate_commit") is None or not provenance.get("input_manifest_sha256"):
        raise ValueError("candidate and input source identity required")
    archive = Archive()
    meta = archive.camera_metadata([source])
    previous = frozen_module(checkout, "data")
    t = load_track(archive, source, meta, previous, "Xnew", held_out=True)
    poses, gt = archive.geometry(source, meta)
    directions = read_protocol("directions.json")
    a, ob = np.asarray(directions["A"])[::2], np.asarray(directions["B"])[::2]
    dirs = np.concatenate((a, ob))
    target = output / f"train-{index:02}"
    edges = np.r_[0, np.cumsum(t.response.counts)]
    summary = []
    def save_asset(path, **arrays):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)

    for frame in range(40):
        if time() + 90 >= deadline or (output / "BUDGET_STOP").exists():
            break
        key = f"{index}-{frame}-{frame + 1}"
        record = inventory[key]
        if record["weight_recovery"] not in {"no_weight_found", "verified_weight"}:
            raise ValueError("original M receipt must be checked before an LP is admitted")
        sl = slice(edges[frame], edges[frame+1])
        ids = t.feature_ids[frame]
        p, b = matrix(t.response, sl)
        p_out, b_out = matrix(t.held_out, sl)
        identity = frame_identity(ids, p, b)
        expected = dict(source=provenance, frame_identity=identity, teacher_inventory=record)
        job = Job(target / f"{frame:02}", expected, dict(run="A-I Train pilot", landscape=frame in FRAMES))

        def execute(_):
            start = perf_counter()
            weights = {"Uniform": np.ones(len(ids)), "Oracle": t.teacher[sl]}
            domain = Domain(np.zeros(len(ids), dtype=bool))
            if record["weight_recovery"] == "verified_weight":
                source_path = Path(record["weight_path"])
                if file_digest(source_path) != record["weight_sha256"]:
                    raise ValueError("original M weight hash mismatch")
                with np.load(source_path, allow_pickle=False) as state:
                    np.testing.assert_array_equal(state["feature_ids"], ids)
                    if str(state["frame_identity"]) != identity:
                        raise ValueError("original M matrix mismatch")
                    w = state["weight"]
                    cert = json.loads(str(state["certificate"]))
                if domain.residual(w) > 1e-7 or abs(min(b @ w) - cert["lower"]) > 1e-7:
                    raise ValueError("original M weight certificate mismatch")
            else:
                w, cert = max_margin(b, domain, seconds=min(45, max(1, deadline-time()-30)))
            weights["M"] = w
            if cert["status"] != "ACCEPTED":
                evidence = target / f"{frame:02}" / "m-unaccepted.npz"
                save_asset(evidence, feature_ids=ids, frame_identity=identity,
                           certificate=json.dumps(cert), M=w)
                return dict(scientific_status="M_UNCERTIFIED", frame_identity=identity, M=cert,
                            weight_sha256=file_digest(evidence), elapsed_seconds=perf_counter()-start)
            evaluator = RAEE()
            packet = archive.packet(source, frame, keys=("xyz","feature_id","weights","gt_loss",
                                                          "image_edge_xy","candidate_bank_rad"))
            np.testing.assert_array_equal(packet["feature_id"], ids)
            geometry = prepare_frame(evaluator, packet, poses[frame])
            visible, _, _, neighbors = evaluator.terms(geometry, np.zeros(3))
            _, grad, hess = feature_derivatives(geometry.points[visible], geometry.intrinsic,
                                               geometry.tree.data[neighbors[visible]])
            construction = np.tile(a, (3,1))
            a0 = grad @ construction.T
            c0 = np.einsum("ja,nab,jb->nj", construction, hess, construction)
            observed = np.zeros(len(ids), dtype=bool)
            observed[visible] = np.isfinite(t.modules["XJ"][sl][visible]).all(1) & (
                np.linalg.norm(np.column_stack((a0 / t.response.scale_a, c0 / t.response.scale_c)), axis=1) > 1e-8)
            privileged = np.any(b != 0, axis=0)
            constraints = {}
            for label, mask in (("observable", observed), ("privileged", privileged)):
                for beta in (.25,.5,.75):
                    if time()+45 >= deadline or (output/"BUDGET_STOP").exists():
                        raise WorkLimitExceeded("deadline or stop marker")
                    d = Domain.effective(mask, beta)
                    candidate, proof = max_margin(b, d, seconds=min(30, max(1, deadline-time()-15)))
                    response, qproof = response_teacher(p,b,p @ weights["Oracle"],d,candidate,cap=30)
                    constraints[f"{label}/{beta}"] = dict(M=proof,R=qproof,observations=int(mask.sum()),floor=d.floor)
                    if beta==.5:
                        weights[f"{label}-M"] = candidate
                        weights[f"{label}-R"] = response
            weights.update(discrete_controls(b, w, Domain(observed), cert["lambda_"]))
            orig_tol = read_protocol("oracle_design.json")["probe_loss_tie"]
            probes = {}
            for label, candidate in weights.items():
                reference = abs(packet["gt_loss"] @ candidate) / len(ids)
                tol = orig_tol["absolute"] + orig_tol["relative"] * reference
                probes[label] = dict(
                    construction=signed_metrics(b @ candidate, t.response.radii, t.response.scale_c, tol, len(ids)),
                    held_out=signed_metrics(b_out @ candidate, t.held_out.radii, t.held_out.scale_c, tol, len(ids)),
                    observable_mass=float(candidate[observed].sum()),
                    privileged_mass=float(candidate[privileged].sum()),
                    total_mass=float(candidate.sum()))
            landscape = None
            if frame in FRAMES:
                # Privileged and mass-dropping controls remain explicit in the bank.
                def term(theta):
                    if time()+25 >= deadline or (output/"BUDGET_STOP").exists():
                        raise WorkLimitExceeded("bounded landscape stopped")
                    return evaluator.terms(geometry, theta)[1]
                bank = Bank(np.column_stack(list(weights.values())), term)
                archived = [right_probe(gt, delta) for delta in packet["candidate_bank_rad"]]
                extensions = [right_probe(gt, v*np.deg2rad(r)*side)
                              for v in dirs for r in RADII for side in (1,-1)]
                phases = bank.refine(np.zeros(3), gt, (("archived",archived),("radial-probes",extensions)))
                view = bank.metrics(gt, orig_tol["absolute"]*len(ids), orig_tol["relative"], 0)
                landscape = dict(methods=list(weights), candidates=np.asarray(bank.candidates).tolist(),
                                 sources=[sorted(x) for x in bank.sources], losses=np.asarray(bank.losses).tolist(),
                                 phases=phases, metrics=view, duplicates=bank.reuse, rejected=bank.rejected,
                                 evaluator_accounting=asdict(evaluator.accounting))
            durable = target / f"{frame:02}" / "weights.npz"
            save_asset(durable, feature_ids=ids, frame_identity=identity,
                       certificate=json.dumps(cert), **weights)
            return dict(scientific_status="PILOT_FRAME_MEASURED",feature_count=len(ids), frame_identity=identity, M=cert, constraints=constraints,
                        boundary=interior_reports(b,w,cert),
                        discretization={k:discretization_error(b,w,v) for k,v in weights.items() if k.startswith("D")},
                        probes=probes, landscape=landscape, weight_sha256=file_digest(durable),
                        elapsed_seconds=perf_counter()-start)
        state = job.execute(execute)
        reported_status = state["status"]
        if state["status"] == "accepted":
            reported_status = state["output"]["scientific_status"]
            artifact = "weights.npz" if reported_status=="PILOT_FRAME_MEASURED" else "m-unaccepted.npz"
            if state["output"]["weight_sha256"] != file_digest(target/f"{frame:02}"/artifact):
                raise ValueError("accepted weight asset checksum mismatch")
        summary.append({"frame":frame,"status":reported_status,"error":state.get("error")})
    return summary


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--track", required=True,type=int,choices=range(12))
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--phase-ii-checkout",required=True,type=Path)
    cli.add_argument("--verified-m-weight-inventory",required=True,type=Path)
    cli.add_argument("--approved-execution-receipt",required=True,type=Path)
    args=cli.parse_args()
    approval=json.loads(args.approved_execution_receipt.read_bytes())
    if approval.get("stage")!="a_i_pilot" or approval.get("status")!="accepted":
        cli.error("expected a Phase III A-I pilot admission receipt")
    lease_deadline=int(approval["deadline_epoch"])
    if not 90 < lease_deadline-time() <= 86400:
        cli.error("a fresh bounded lease is required")
    output=args.output.resolve()
    if not output.is_relative_to(Path("/workspace/results/phase-iii")):
        cli.error("output must use the isolated Phase III durable root")
    if len(json.loads(args.verified_m_weight_inventory.read_bytes()))!=480:
        cli.error("the original 480 single-frame weight dispositions must be present")
    payload=pilot_track(args.track,output,args.phase_ii_checkout,
                        json.loads(args.verified_m_weight_inventory.read_bytes()),
                        lease_deadline,approval["provenance"])
    print(json.dumps(payload,indent=2))
    if len(payload)!=40 or any(row["status"]!="PILOT_FRAME_MEASURED" for row in payload):
        raise SystemExit(2)
