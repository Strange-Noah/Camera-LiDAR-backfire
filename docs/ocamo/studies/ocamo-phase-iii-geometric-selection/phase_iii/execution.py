"""Run Phase III A-I as isolated, atomic frame-level queues."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

import numpy as np

from .geometry import Bank, right_probe, signed_metrics
from .pilot import FRAMES, RADII, frame_identity, matrix, interior_reports
from .teacher import Domain, discrete_controls, discretization_error, max_margin, response_teacher

FORMAL = Path("/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877")
PRIOR = FORMAL / "efficiency-v11/ocamo-formal-a-1796069896"
PARTITIONS = {"core": ("train", 12), "landscape": ("train", 12),
              "effective": ("train", 12), "validation": ("validation", 24)}


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("w") as out:
        json.dump(payload, out, sort_keys=True, allow_nan=False, separators=(",", ":"))
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def array_save(path, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.savez_compressed(out, **payload)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def stop_handler(*_):
    from phase_ii.common import WorkLimitExceeded
    raise WorkLimitExceeded("controlled real worker interruption")


def inspect_m():
    """Use signed Phase II pointers, inspecting each original payload for recoverable vectors."""
    index = json.loads((PRIOR / "A_M_FREEZE.json").read_bytes())["windows"]
    from .volume_audit import find_weight_values
    dispositions = {}
    for key, row in index.items():
        _, begin, end = map(int, key.split("-"))
        if begin + 1 != end:
            continue
        path = Path(row["path"])
        if digest(path) != row["sha256"]:
            raise ValueError("original M receipt checksum mismatch")
        candidates = [x for x in path.parent.iterdir() if x.suffix in (".npy", ".npz", ".pt", ".safetensors")]
        possible = find_weight_values(json.loads(path.read_bytes()))
        dispositions[key] = dict(source_sha256=row["sha256"], source_margin=row["certificate"]["lower"],
            source_gap=row["certificate"]["gap"], possible_fields=possible, candidate_count=len(candidates),
            state="PENDING_ALIGNMENT" if possible or candidates else "NO_WEIGHT_IN_OR_ADJACENT_TO_RECEIPT")
    if len(dispositions) != 480:
        raise ValueError("incomplete historical M T1 census")
    return dispositions


class RealTrack:
    def __init__(self, split, index, checkout, loaded_track=None, source=None):
        from phase_ii.archive import Archive
        from phase_ii.common import population
        from phase_ii.line_a.cloud import frozen_module, load_track, read_protocol
        if source is None:
            source = population(split, pilot=split=="train")[index]
        self.source = source
        self.archive = Archive()
        meta = self.archive.camera_metadata([source])
        self.track = loaded_track
        if self.track is None:
            frozen = frozen_module(checkout, "data")
            self.track = load_track(self.archive, source, meta, frozen, "X0", held_out=True)
        self.geometry, self.gt = self.archive.geometry(source, meta)
        self.offsets = np.r_[0, np.cumsum(self.track.response.counts)]
        self.tolerance = read_protocol("oracle_design.json")["probe_loss_tie"]
        directions = read_protocol("directions.json")
        self.axes = np.asarray(directions["A"])[::2]
        self.directions = np.concatenate((self.axes, np.asarray(directions["B"])[::2]))

    def _prepare_camera(self, i, keys):
        from phase_ii.archive import prepare_frame
        from phase_ii.line_b.exact import RAEE

        packet = self.archive.packet(self.source, i, keys=keys)
        np.testing.assert_array_equal(packet["feature_id"], self.track.feature_ids[i])
        evaluator = RAEE()
        return packet, evaluator, prepare_frame(evaluator, packet, self.geometry[i])

    def _observable(self, evaluator, camera, feature_count):
        from phase_ii.line_b.derivatives import feature_derivatives

        t = self.track
        visible,_,_,neighbors = evaluator.terms(camera,np.zeros(3))
        _, grad, hess = feature_derivatives(camera.points[visible],camera.intrinsic,camera.tree.data[neighbors[visible]])
        ax = np.tile(self.axes,(3,1))
        odd=grad @ ax.T
        even=np.einsum("ja,nab,jb->nj",ax,hess,ax)
        v = np.zeros(feature_count,dtype=bool)
        v[visible] = np.isfinite(np.column_stack((odd,even))).all(1) & (
            np.linalg.norm(np.column_stack((odd/t.response.scale_a,even/t.response.scale_c)),axis=1)>1e-8)
        return v

    def observable(self, i):
        _, evaluator, camera = self._prepare_camera(i, ("xyz","feature_id","weights","image_edge_xy"))
        return self._observable(evaluator, camera, len(self.track.feature_ids[i]))

    def frame(self, i):
        subset = slice(self.offsets[i], self.offsets[i+1])
        t = self.track
        feature_ids = t.feature_ids[i]
        p,b = matrix(t.response, subset)
        _,bh = matrix(t.held_out, subset)
        packet, evaluator, camera = self._prepare_camera(i, ("xyz","feature_id","weights","gt_loss",
                                                             "image_edge_xy","candidate_bank_rad"))
        valid = self._observable(evaluator, camera, len(feature_ids))
        return dict(id=feature_ids,p=p,b=b,bh=bh,packet=packet,camera=camera,evaluator=evaluator,
                    v=valid,teacher=t.teacher[subset],gt=self.gt)

    def probes(self, frame, weight):
        n = len(weight)
        tol = self.tolerance["absolute"] + self.tolerance["relative"] * abs(frame["packet"]["gt_loss"] @ weight)/n
        t = self.track
        return dict(construction=signed_metrics(frame["b"]@weight,t.response.radii,t.response.scale_c,tol,n),
                    held_out=signed_metrics(frame["bh"]@weight,t.held_out.radii,t.held_out.scale_c,tol,n),
                    mass=float(sum(weight)), observable_mass=float(sum(weight[frame["v"]])),
                    true_effective_mass=float(sum(weight[np.any(frame["b"]!=0,axis=0)])))

    def landscape(self, frame, weights, should_stop):
        targets = [right_probe(self.gt, delta) for delta in frame["packet"]["candidate_bank_rad"]]
        radial = [right_probe(self.gt, v*np.deg2rad(r)*side)
                  for v in self.directions for r in RADII for side in (1,-1)]
        evaluator, camera = frame["evaluator"],frame["camera"]
        def term(theta):
            should_stop()
            return evaluator.terms(camera,theta)[1]
        bank = Bank(np.column_stack(list(weights.values())), term)
        before=time.monotonic()
        phases=bank.refine(np.zeros(3),self.gt,(("archive",targets),("frozen probes",radial)))
        results=bank.metrics(self.gt,self.tolerance["absolute"]*len(frame["id"]),self.tolerance["relative"],0)
        return dict(candidates=np.asarray(bank.candidates).tolist(),phases=phases,
                    sources=[sorted(x) for x in bank.sources], methods=list(weights),
                    losses=np.asarray(bank.losses).tolist(), per_method=dict(zip(weights,results,strict=True)),
                    new_candidates=len(bank.candidates),duplicate_candidates=bank.reuse,
                    rejected=bank.rejected, accounting=asdict(evaluator.accounting),
                    wall=time.monotonic()-before)


def queue(root, checkout, queue_name, index, deadline, selected=None):
    from phase_ii.common import Job, WorkLimitExceeded
    signal.signal(signal.SIGTERM,stop_handler)
    split,n = PARTITIONS[queue_name]
    if not 0<=index<n:
        raise ValueError("track outside frozen population")
    global_fingerprint=(root/"INPUT_IDENTITY.json").read_text()
    inventory=json.loads((root/"M_WEIGHT_INVENTORY.json").read_bytes())
    started=time.monotonic()
    obj=RealTrack(split,index,checkout)
    atomic_json(root/"progress"/f"{queue_name}-{index:02}-track-load.json",
                {"seconds":time.monotonic()-started,"tracks":1})
    head=root/"queues"/queue_name/f"{index:02}"
    ids=FRAMES if queue_name=="landscape" else range(40)
    def check():
        if time.time()+4>=deadline or (root/"BUDGET_STOP").exists():
            raise WorkLimitExceeded("lease or stop marker")
    for i in ids:
        check()
        item=head/f"{i:02}"
        identity=dict(inputs=global_fingerprint,queue=queue_name,track=index,frame=i,selected=selected)
        job=Job(item,identity,{"partition":split})
        def run(_previous):
            check()
            since=time.monotonic()
            frame=obj.frame(i)
            frame_seconds=time.monotonic()-since
            fid=frame_identity(frame["id"],frame["p"],frame["b"])
            b,p=frame["b"],frame["p"]
            domain=Domain(frame["v"])
            dpath=item/"weights.npz"
            if queue_name in ("landscape","effective"):
                source=root/"queues/core"/f"{index:02}"/f"{i:02}"
                ck=json.loads((source/"checkpoint.json").read_bytes())["state"]
                src=source/"weights.npz"
                if ck["status"]!="accepted" or ck["output"]["weight_sha256"]!=digest(src):
                    raise ValueError("unverified core source")
                with np.load(src, allow_pickle=False) as stored:
                    np.testing.assert_array_equal(stored["feature_ids"],frame["id"])
                    if str(stored["matrix_id"])!=fid:
                        raise ValueError("core matrix identity changed")
                    w={k:stored[k] for k in stored.files if k not in ("feature_ids","matrix_id")}
                if queue_name=="landscape":
                    score={label:value for label,value in w.items() if label!="D1"}
                    return dict(frame_identity=fid,frame_load_seconds=frame_seconds,
                                landscape=obj.landscape(frame,score,check))
            timings={}
            if queue_name=="effective":
                masks={"observable":frame["v"],"privileged":np.any(b!=0,axis=0)}
                constrained={}
                all_weights={}
                for name,mask in masks.items():
                    for beta in (.25,.5,.75):
                        check()
                        d=Domain.effective(mask,beta)
                        t0=time.monotonic()
                        candidate, lp=max_margin(b,d,seconds=min(45,max(1,deadline-time.time()-5)))
                        t1=time.monotonic()
                        check()
                        r, qp=response_teacher(p,b,p @ w["Oracle"],d,candidate,cap=25)
                        key=f"{name}-{beta}"
                        timings[key]={"lp":t1-t0,"qp":time.monotonic()-t1}
                        all_weights[key+"-M"]=candidate
                        all_weights[key+"-R"]=r
                        constrained[key]=dict(lp=lp,qp=qp,observable_count=int(mask.sum()),floor=d.floor,
                                              m_probes=obj.probes(frame,candidate),r_probes=obj.probes(frame,r))
                array_save(dpath,feature_ids=frame["id"],matrix_id=fid,**all_weights)
                return dict(frame_identity=fid,frame_load_seconds=frame_seconds,timings=timings,
                            constrained=constrained,weight_sha256=digest(dpath))
            old=inventory.get(f"{index}-{i}-{i+1}") if split=="train" else None
            t0=time.monotonic()
            if old is not None and old["state"]=="PENDING_ALIGNMENT":
                raise ValueError("an existing M weight candidate requires feature-ID alignment")
            optimum, proof=max_margin(b,domain,seconds=min(55,max(1,deadline-time.time()-5)))
            timings["m_lp"]=time.monotonic()-t0
            if proof["status"]!="ACCEPTED":
                atomic_json(item/"uncertified.json",proof)
                array_save(item/"uncertified-weights.npz",feature_ids=frame["id"],matrix_id=fid,M=optimum)
                raise WorkLimitExceeded("uncertified M checked and preserved")
            if old and abs(proof["lower"]-old["source_margin"])>max(1e-7,old["source_gap"]+2e-8):
                raise ValueError("new M differs from historical certified value")
            t0=time.monotonic()
            w={"Uniform":np.ones(len(optimum)),"Oracle":frame["teacher"],"M":optimum}
            d0=discrete_controls(b,optimum,domain,proof["lambda_"])
            w.update(d0 if selected is None else {selected:d0[selected]})
            timings["discretize"]=time.monotonic()-t0
            t0=time.monotonic()
            probes={k:obj.probes(frame,candidate) for k,candidate in w.items()}
            timings["probe"]=time.monotonic()-t0
            array_save(dpath,feature_ids=frame["id"],matrix_id=fid,**w)
            landscape=obj.landscape(frame,w,check) if queue_name=="validation" and i in FRAMES else None
            return dict(frame_identity=fid,frame_load_seconds=frame_seconds,timings=timings,
                        lp=proof,existing_certificate=old,features=len(optimum),probes=probes,
                        interior=interior_reports(b,optimum,proof),
                        binary_delta={k:discretization_error(b,optimum,w[k]) for k in d0 if k in w},
                        landscape=landscape,weight_sha256=digest(dpath))
        state=job.execute(run)
        if state["status"]=="accepted" and "weight_sha256" in state["output"]:
            if digest(item/"weights.npz")!=state["output"]["weight_sha256"]:
                raise ValueError("accepted weight asset checksum mismatch")
        atomic_json(root/"progress"/f"{queue_name}-{index:02}.json",
                    dict(queue=queue_name,track=index,last_frame=i,status=state["status"],
                         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,heartbeat=time.time()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("checkout",type=Path)
    parser.add_argument("queue",choices=PARTITIONS)
    parser.add_argument("track",type=int)
    parser.add_argument("deadline",type=int)
    parser.add_argument("--selected",choices=("D2","D3","D4"))
    args=parser.parse_args()
    queue(args.root,args.checkout,args.queue,args.track,args.deadline,args.selected)


if __name__=="__main__":
    main()
