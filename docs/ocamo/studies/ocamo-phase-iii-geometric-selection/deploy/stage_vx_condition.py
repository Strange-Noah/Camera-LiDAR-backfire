"""One resumable matched Stage V or Stage X condition with the frozen Oracle target."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from time import monotonic, time

import numpy as np
import torch

from phase_ii.common import WorkLimitExceeded, population
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_ii.line_a.responses import Response
from phase_iii.diagnostics import descriptors
from phase_iii.execution import RealTrack, array_save, atomic_json, digest
from phase_iii.geometry import signed_metrics
from phase_iii.networks import DeepSets, SetTransformer, weights
from phase_iii.pilot import matrix


SEED = 20261127
HELD = ("odd", "even", "counts", "radii", "scale_a", "scale_c", "gt_feature_loss")


def read(path):
    return json.loads(path.read_bytes())


def save_checkpoint(path, value):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def require_admission(args):
    freeze = read(args.freeze)
    conditions = freeze.get("conditions", [])
    cell = next((item for item in conditions if item["id"] == args.condition), None)
    if cell is None or cell["action"] != "matched_training":
        raise ValueError("unadmitted condition or a baseline already supplied by Stage A")
    if (freeze.get("historical_test_used") is not False or cell["architecture"] not in ("N0","N1-medium","N2")
            or cell["response_target"] != "Numerical Oracle Pw_Oracle"):
        raise ValueError("unfrozen architecture, teacher or Historical Test access")
    if cell["input"] not in ("Xnew","Xphysics") or cell["domain"] not in ("W0","Wv"):
        raise ValueError("invalid frozen descriptor or feasible set")
    if cell["projection"] not in ("hard","smooth"):
        raise ValueError("invalid frozen projection")
    return cell


def run(args):
    cell = require_admission(args)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    arch, descriptor = cell["architecture"], cell["input"]
    in_dim = 194 if descriptor == "Xnew" else 88
    model = SetTransformer(in_dim) if arch == "N2" else DeepSets(in_dim, arch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    condition = args.output / cell["id"]
    condition.mkdir(parents=True, exist_ok=True)
    identity = {"freeze_sha256": digest(args.freeze), "condition": cell, "seed": args.seed}
    lock = condition / "INPUT_IDENTITY.json"
    if lock.is_file():
        if read(lock) != identity:
            raise ValueError("condition input identity changed")
    else:
        atomic_json(lock, identity)
    norm = {k: tuple(np.asarray(v) for v in stats)
            for k, stats in read(args.training_root / "A_FORMAL_NORMALIZATION.json").items()}
    cache = ExactTrackCache(args.prior / "stage-s/exact-cache", "Xnew", {
        "phase_ii_module": digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
        "phase_iii_candidate": digest(args.stage_s),
    })
    tracks = {name: population(name) for name in ("train","validation")}
    if [len(tracks[k]) for k in tracks] != [84,24]:
        raise ValueError("population differs from the frozen Stage A split")

    def check():
        if time() + 65 >= args.deadline or (args.output / "BUDGET_STOP").exists():
            raise WorkLimitExceeded("work lease exhausted")

    def missing():
        raise ValueError("missing frozen hot descriptor cache for the formal population")

    def load(split, index):
        track = cache.get(tracks[split][index], missing)
        if split == "validation":
            with np.load(args.prior / "formal-heldout-cache" / f"{index:03}.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(np.concatenate(track.feature_ids), f["feature_ids"])
                track = replace(track, held_out=Response(*(f[k] for k in HELD)))
        return track

    def observable(split, index, track):
        target = (args.mask_cache or args.output / "observable-mask") / split / f"{index:03}.npz"
        feature_ids = np.concatenate(track.feature_ids)
        if not target.is_file():
            obj = RealTrack(split, index, args.checkout, loaded_track=track, source=tracks[split][index])
            masks = []
            for i in range(40):
                check()
                masks.append(obj.observable(i))
            array_save(target, feature_ids=feature_ids, masks=np.concatenate(masks))
        with np.load(target, allow_pickle=False) as stored:
            np.testing.assert_array_equal(feature_ids, stored["feature_ids"])
            return stored["masks"]

    def frames(split, index, temp, training):
        check()
        t = load(split,index)
        x = torch.from_numpy(descriptors({"X0": t.x0, **t.modules}, descriptor, norm).astype("float32"))
        observe = observable(split, index, t) if cell["domain"] == "Wv" else None
        offsets = np.r_[0,np.cumsum(t.response.counts)]
        items = []
        for i in range(40):
            check()
            selected = slice(offsets[i],offsets[i+1])
            p,b = matrix(t.response,selected)
            p = torch.from_numpy(p)
            mask = torch.from_numpy(observe[selected]) if observe is not None else None
            score = model(x[selected])
            w = weights(score,mask,beta=.5 if mask is not None else 0.,temperature=temp)
            teach = torch.from_numpy(t.teacher[selected]).to(p)
            loss = (p@w-p@teach).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite frozen Oracle imitation objective")
            if training:
                (loss/40).backward()
            a = w.detach().numpy()
            eff = np.any(b!=0,axis=0)
            residual = float(abs(a.sum()-len(a)))
            observed = float(a[mask.numpy()].sum()) if mask is not None else None
            required = .5 * min(len(a),4 * int(mask.sum())) if mask is not None else 0
            if residual > 1e-7 or (observed is not None and required-observed > 1e-7):
                raise ArithmeticError("frame weights violate the frozen feasible domain")
            entry = {"frame":i,"loss":float(loss.detach()),"mass_residual":residual,
                     "true_effective_mass":float(a[eff].sum()),"observable_mass":observed,
                     "observable_mass_floor":required,
                     "saturated_fraction":float(np.mean((a<=1e-9)|(a>=4-1e-9))),
                     "construction_hard_minimum":float(min(b@a))}
            if not training:
                _,bh = matrix(t.held_out,selected)
                tol = 1e-7 + 1e-8 * abs(t.response.gt_feature_loss[selected] @ a) / len(a)
                entry["construction"] = signed_metrics(b@a,t.response.radii,t.response.scale_c,tol,len(a))
                entry["held_out"] = signed_metrics(bh@a,t.held_out.radii,t.held_out.scale_c,tol,len(a))
            items.append(entry)
        return items

    checkpoint = condition / "latest.pt"
    for epoch in range(1,args.through_epoch+1):
        check()
        marker = condition / f"epoch-{epoch:02}.json"
        if marker.is_file():
            if digest(marker.with_suffix(".pt")) != read(marker)["checkpoint_sha256"]:
                raise ArithmeticError("accepted checkpoint hash mismatch")
            continue
        offset = 0
        if checkpoint.is_file():
            state = torch.load(checkpoint,weights_only=True)
            if state["epoch"] not in (epoch-1,epoch):
                raise ArithmeticError("checkpoint does not precede the active epoch")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            offset = state["offset"] if state["epoch"] == epoch else 0
        temperature = (1.-.8*min(epoch-1,19)/19) if cell["projection"]=="smooth" else 0.
        order = np.random.default_rng(args.seed+epoch).permutation(84)
        limit = args.through_updates if args.through_updates is not None else 84
        for position in range(offset,limit):
            check()
            started = monotonic()
            optimizer.zero_grad(set_to_none=True)
            rows = frames("train",int(order[position]),temperature,True)
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise FloatingPointError("missing or nonfinite gradients")
            norm_grad = float(sum(g.double().square().sum() for g in gradients).sqrt())
            optimizer.step()
            target = condition / "train" / f"{epoch:02}" / f"{position+1:03}.json"
            atomic_json(target,{"track":int(order[position]),"frames":rows,"temperature":temperature,
                                "grad_l2":norm_grad,"seconds":monotonic()-started})
            save_checkpoint(checkpoint,{"epoch":epoch,"offset":position+1,"model":model.state_dict(),
                                        "optimizer":optimizer.state_dict()})
        if args.through_updates is not None and args.through_updates < 84:
            return
        with torch.no_grad():
            for index in range(24):
                check()
                target = condition / "validation" / f"{epoch:02}" / f"{index:03}.json"
                if not target.is_file():
                    started = monotonic()
                    rows = frames("validation",index,temperature,False)
                    atomic_json(target,{"track":index,"frames":rows,"seconds":monotonic()-started})
        save_checkpoint(marker.with_suffix(".pt"),torch.load(checkpoint,weights_only=True))
        atomic_json(marker,{"checkpoint_sha256":digest(marker.with_suffix(".pt")),"epoch":epoch,
                             "train":84,"validation":24,"temperature":temperature})
    if args.through_epoch != 30:
        return
    atomic_json(condition / "STAGE_COMPLETE.json",
                {"status":"STAGE_COMPLETE","condition":cell["id"],"matched_epochs":30,
                 "shared_bank_acceptance_required":True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training_root","prior","stage_s","checkout","freeze","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("condition")
    parser.add_argument("deadline",type=int)
    parser.add_argument("--mask-cache",type=Path)
    parser.add_argument("--seed", type=int, choices=(20261127,20261128,20261129), default=SEED)
    parser.add_argument("--through-epoch", type=int, choices=range(1,31), default=30)
    parser.add_argument("--through-updates",type=int,choices=range(1,85))
    opts=parser.parse_args()
    if opts.through_updates is not None and opts.through_epoch!=1:
        parser.error("prefix limit applies to the first formal epoch only")
    run(opts)
