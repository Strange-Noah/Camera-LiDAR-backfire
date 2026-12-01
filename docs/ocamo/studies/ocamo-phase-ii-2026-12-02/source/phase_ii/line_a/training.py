"""Deterministic bounded M2 training, validation and restart."""
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .evaluation import evaluate
from .data import materialize
from .responses import tensor_objective, windows

EPOCHS = 30
SEEDS = (20261127, 20261128, 20261129)
MODULES = ("XS", "XJ", "XV")


def standardize(values, mean, std):
    x = torch.as_tensor(values, dtype=torch.float32)
    seen = torch.isfinite(x)
    mu, sigma = (torch.as_tensor(q, dtype=torch.float32) for q in (mean,std))
    if x.shape[1] != len(mu) or mu.shape != sigma.shape or not torch.all(sigma > 0):
        raise ValueError("invalid frozen Train descriptor scales")
    return torch.cat((torch.where(seen, (x-mu)/sigma, 0), (~seen).float()), dim=1)


def features(track, descriptor, scales):
    values = [standardize(track.x0, *scales["X0"])]
    if descriptor not in ("X0","Xnew","X0-matched",*(f"Xnew-{k}" for k in MODULES)):
        raise ValueError("descriptor is not a frozen variant")
    if descriptor == "X0":
        return values[0]
    if not all(k in track.modules and k in scales for k in MODULES):
        raise ValueError("Xnew requires all three observable modules and their Train scales")
    for module in MODULES:
        x = standardize(track.modules[module], *scales[module])
        values.append(torch.zeros_like(x) if descriptor in (f"Xnew-{module}","X0-matched") else x)
    return torch.cat(values, dim=1)


def key(track):
    return f"{track.scene}/{track.camera}/{track.condition}"


def _selection(metrics, tolerance):
    t = np.array([[m["T40"]["correct"],m["T40"]["low"],m["T40"]["curvature_mean_abs"],
                   -np.std(np.asarray(m["T40"]["windows"][0]["margin"])),
                   -m.get("bank_best",{}).get("so3_degrees",0.)] for m in metrics]).mean(0)
    return tuple((np.rint(t/tolerance)*tolerance).tolist())


def train(train_tracks, validation_tracks, frozen, scales, loss, descriptor, schedule, config, save_path, identity, bank_evaluator=None):
    if not train_tracks or not validation_tracks or any(t.partition != "train" for t in train_tracks) or any(t.partition != "validation" for t in validation_tracks):
        raise ValueError("checkpoint selection requires Train and Validation only")
    epochs, seed = config.get("epochs", EPOCHS), config.get("seed",SEEDS[0])
    if not 1 <= epochs <= EPOCHS or seed not in SEEDS:
        raise ValueError("training budget or seed does not match protocol")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    chosen = windows(schedule)
    feature_dim = features(materialize(train_tracks[0]),descriptor,scales).shape[1]
    model = frozen.Predictor("M2", feature_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    multipliers, history, best_state, best, start = {}, [], None, (), 0
    v1_best, v1_stale, v1_stop = float("inf"), 0, None
    order = sorted(train_tracks,key=lambda x:key(x))
    validation = sorted(validation_tracks,key=lambda x:key(x))
    fingerprint = hashlib.sha256(json.dumps([identity, descriptor, loss, schedule, config,
                                             [key(t) for t in order], [key(t) for t in validation]], sort_keys=True).encode()).hexdigest()
    path = Path(save_path)
    if path.exists():
        checkpoint = torch.load(path, weights_only=True)
        if checkpoint["identity"] != fingerprint:
            raise ValueError("immutable checkpoint configuration or population changed")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        multipliers, history, best_state, best = (checkpoint[k] for k in ("multipliers","history","best_state","best"))
        v1_best, v1_stale, v1_stop = (checkpoint[k] for k in ("v1_best","v1_stale","v1_stop"))
        start = len(history)
    for epoch in range(start, epochs):
        record = []
        epoch_start = time.perf_counter()
        for index in np.random.default_rng(seed+epoch).permutation(len(order)):
            t = materialize(order[index])
            x, y, counts = features(t, descriptor, scales), torch.as_tensor(t.teacher), torch.as_tensor(t.response.counts)
            multipliers.setdefault(key(t), torch.zeros(len(chosen), dtype=torch.float64))
            started = time.perf_counter()
            weights = model(x,counts)
            output, violation = tensor_objective(loss, weights, y, t.response, chosen, multipliers[key(t)],
                                                 config.get("mu",1.), config.get("tau"), frozen)
            optimizer.zero_grad()
            output.backward()
            if not torch.isfinite(output) or any(not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError(f"nonfinite model at {key(t)}")
            optimizer.step()
            if loss == "C":
                multipliers[key(t)] = (multipliers[key(t)]+config.get("mu",1.)*violation.detach()).clamp_min(0)
            record.append(dict(track=key(t), features=len(weights), loss=float(output.detach()), prediction_and_update_s=time.perf_counter()-started,
                               constraint_violations=None if violation is None else violation.clamp_min(0).detach().tolist()))
        with torch.no_grad():
            results, g0_values = [], []
            for spec in validation:
                t = materialize(spec)
                weights = model(features(t,descriptor,scales),torch.as_tensor(t.response.counts)).numpy()
                results.append(evaluate(t.response,t.teacher,weights,config["signed_tolerance"]))
                if t.response.odd.shape[1] == 39 and hasattr(frozen,"components"):
                    old, _ = tensor_objective("G0",torch.as_tensor(weights),torch.as_tensor(t.teacher),t.response,windows("Tmix"),frozen_g0=frozen)
                    g0_values.append(float(old))
                del t
        score = _selection(results, config.get("selection_tolerance",1e-8))
        bank_tiebreak = None
        better = score > tuple(best)
        if not better and score == tuple(best) and bank_evaluator is not None:
            current = {k:v.detach().clone() for k,v in model.state_dict().items()}
            gaps = []
            with torch.no_grad():
                for spec in validation:
                    t = materialize(spec)
                    x = features(t,descriptor,scales)
                    counts = torch.as_tensor(t.response.counts)
                    model.load_state_dict(best_state)
                    old = model(x, counts).numpy()
                    model.load_state_dict(current)
                    new = model(x, counts).numpy()
                    bank = bank_evaluator(t, {"current": new, "incumbent": old})
                    gaps.append(bank["current"]["so3_degrees"] - bank["incumbent"]["so3_degrees"])
            bank_tiebreak = float(np.mean(gaps))
            better = bank_tiebreak < -config.get("selection_tolerance",1e-8)
        if better:
            best = score
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        g0_value = float(np.mean(g0_values)) if g0_values else None
        if g0_value is not None and v1_stop is None:
            if g0_value < v1_best:
                v1_best, v1_stale = g0_value, 0
            else:
                v1_stale += 1
                if v1_stale >= 5:
                    v1_stop = epoch+1
        history.append(dict(epoch=epoch+1, train=record, validation_selection=list(score), finite_bank_tiebreak_degrees=bank_tiebreak,
                            historical_g0_validation=g0_value, wall_seconds=time.perf_counter()-epoch_start,
                            peak_rss_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        path.parent.mkdir(parents=True,exist_ok=True)
        temp = path.with_suffix(".tmp")
        torch.save(dict(identity=fingerprint,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        multipliers=multipliers,history=history,best_state=best_state,best=list(best),
                        v1_best=v1_best,v1_stale=v1_stale,v1_stop=v1_stop,descriptor=descriptor,loss=loss,
                        signed_tolerance=config["signed_tolerance"], input_scales={k:[np.asarray(x).tolist() for x in v] for k,v in scales.items()}), temp)
        temp.replace(path)
    with path.open("rb") as receipt:
        checksum = hashlib.file_digest(receipt,"sha256").hexdigest()
    return dict(status="ACCEPTED", history=history, checkpoint=str(path), parameters=sum(p.numel() for p in model.parameters()),
                input_dim=feature_dim, checkpoint_sha256=checksum,
                historical_early_stop_epoch=v1_stop)
