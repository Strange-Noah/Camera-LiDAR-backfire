"""Full-frame real-data fitting with atomic per-condition restart and a bounded lease."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic, time

import numpy as np
import torch

from phase_ii.archive import Archive
from phase_ii.common import population
from phase_ii.line_a.cloud import frozen_module, load_track
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_iii.diagnostics import descriptors
from phase_iii.execution import atomic_json, digest
from phase_iii.geometry import signed_matrix
from phase_iii.networks import DeepSets, ResponsePredictor, SetTransformer, response_loss, weights
from phase_iii.pilot import matrix
from phase_iii.teacher import Domain, max_margin

root, checkout, prior = map(Path, sys.argv[1:4])
deadline = int(sys.argv[4])
torch.set_num_threads(1)
architecture = ("N0", "N1-medium", "N1-large", "N2", "free", "N3")
seed = 20261127


def budget(seconds=25):
    if time() + seconds >= deadline or (root / "BUDGET_STOP").exists():
        raise SystemExit("controlled Stage S lease bound")


def save(path, value):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


archive = Archive()
source = frozen_module(checkout, "data")
population_pilot = population("train", pilot=True)
scenes = {}
for index, item in enumerate(population_pilot):
    token = sha256(f"{seed}:{item.scene}:{item.camera}:{item.condition}".encode()).hexdigest()
    scenes.setdefault(item.scene, []).append((token, index))
chosen = sorted(min(group) for group in scenes.values())[:3]
assert len(chosen) == 3
cache_path = root / "exact-cache"
cache = ExactTrackCache(cache_path, "Xnew", {"phase_ii_module": digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
                                          "phase_iii_candidate": digest(Path(__file__))})
tracks = {}
cache_times = {}
for _, index in chosen:
    budget(90)
    item = population_pilot[index]
    meta = archive.camera_metadata([item])
    before = monotonic()
    track = cache.get(item, lambda: load_track(archive, item, meta, source, "Xnew", held_out=False))
    cold = monotonic() - before
    before = monotonic()
    hot = cache.get(item, lambda: (_ for _ in ()).throw(RuntimeError("expected materialized exact cache")))
    warm = monotonic() - before
    for left, right in [(track.x0, hot.x0), (track.teacher, hot.teacher), (track.response.odd, hot.response.odd),
                        (track.response.even, hot.response.even), *[(v, hot.modules[k]) for k, v in track.modules.items()]]:
        np.testing.assert_array_equal(left, right)
    for left, right in zip(track.feature_ids, hot.feature_ids, strict=True):
        np.testing.assert_array_equal(left, right)
    tracks[index] = hot
    cache_times[str(index)] = {"first_access_s":cold, "verified_hot_s":warm}
atomic_json(root / "S_CACHE_RECEIPT.json", {"tracks":cache_times, "bytes":sum(p.stat().st_size for p in cache_path.glob("*.npz")),
                                           "configuration":cache.configuration, "parity":"exact with loaded tensors"})
base = chosen[0][1]
single = [(index, [int(sha256(f"{seed}:{population_pilot[index].scene}:{population_pilot[index].camera}:frame".encode())
                            .hexdigest(), 16) % 40]) for _, index in chosen]
cases = [*single, (base, list(range(5))), (base, list(range(40)))]
for job, (idx, indices) in enumerate(cases):
    budget()
    track = tracks[idx]
    raw = {"X0":track.x0, **track.modules}
    offsets = np.r_[0,np.cumsum(track.response.counts)]
    norm = {}
    for name, entries in raw.items():
        entries = np.concatenate([entries[offsets[i]:offsets[i+1]] for i in indices])
        entries = np.where(np.isfinite(entries), entries, np.nan)
        scale = np.nan_to_num(np.nanstd(entries, axis=0), nan=1.)
        norm[name] = np.nan_to_num(np.nanmean(entries, axis=0)), np.where(scale > 1e-6, scale, 1.)
    x = descriptors(raw, "Xnew", norm)
    prepared = []
    for frame in indices:
        sl = slice(offsets[frame], offsets[frame+1])
        p, b = matrix(track.response, sl)
        # A-I's archived M certificate is the exact true-response control on Train pilot.
        cert = prior / "core" / f"train-{idx:02}" / f"{frame:02}" / "result.json"
        control = None
        if cert.exists():
            row = json.loads(cert.read_text())
            control = row.get("result", row).get("M")
        if control is None:
            candidates = sorted((prior / "core" / f"train-{idx:02}" / f"{frame:02}").glob("*.json"))
            for candidate in candidates:
                row = json.loads(candidate.read_text())
                if isinstance(row, dict):
                    control = row.get("result", row).get("M")
                    if control is not None:
                        break
        prepared.append((torch.as_tensor(x[sl], dtype=torch.float), torch.from_numpy(p), b,
                         torch.from_numpy(p @ track.teacher[sl]), control))
    for model_type in architecture:
        budget()
        case = root / f"{job:02}-{model_type}"
        case.mkdir(exist_ok=True, parents=True)
        receipt = case / "result.json"
        if receipt.exists():
            continue
        checkpoint = case / "checkpoint.pt"
        torch.manual_seed(seed)
        if model_type == "free":
            model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(len(xi))) for xi, *_ in prepared])
        elif model_type == "N2":
            model = SetTransformer(x.shape[1])
        elif model_type == "N3":
            model = ResponsePredictor(x.shape[1])
        else:
            model = DeepSets(x.shape[1], model_type)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        trace = []
        start = 0
        if checkpoint.exists():
            saved = torch.load(checkpoint, weights_only=True)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            start, trace = saved["step"], saved["trace"]
        for step in range(start, 500):
            budget()
            t0 = monotonic()
            optimizer.zero_grad(set_to_none=True)
            losses, margins = [], []
            for i,(xi,p,b,target,_) in enumerate(prepared):
                out = model[i] if model_type == "free" else model(xi)
                if model_type == "N3":
                    value = response_loss(out, (p.T * len(xi)).to(out))
                else:
                    w = weights(out)
                    value = (p @ w - target).square().mean()
                    margins.append(float((b @ w.detach().numpy()).min()))
                if not torch.isfinite(value):
                    raise FloatingPointError("nonfinite real fit")
                (value / len(prepared)).backward()
                losses.append(float(value.detach()))
            optimizer.step()
            trace.append({"loss":float(np.mean(losses)), "margin":float(np.mean(margins)) if margins else None,
                          "wall_s":monotonic()-t0})
            if (step+1)%10 == 0:
                save(checkpoint, {"step":step+1,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"trace":trace})
                atomic_json(root / "LIVE_S.json", {"case":case.name,"step":step+1,"track":idx,"frames":indices,
                                                    "last_step_s":trace[-1]["wall_s"]})
        projected = []
        if model_type == "N3":
            for xi,p,b,target,control in prepared:
                budget(50)
                with torch.no_grad():
                    pred = model(xi).double().numpy()
                estimated = signed_matrix(pred, track.response.radii, track.response.scale_a, track.response.scale_c)
                w, certificate = max_margin(estimated, Domain(np.zeros(len(xi), dtype=bool)), seconds=30)
                projected.append({"actual_margin":float((b@w).min()),"predicted_certificate":certificate,
                                  "true_control":control,"R_error":float((p.numpy() @ w - target.numpy()).dot(
                                      p.numpy() @ w - target.numpy())/len(target))})
        atomic_json(receipt, {"track":idx,"frames":indices,"architecture":model_type,"seed":seed,
                              "parameter_count":sum(p.numel() for p in model.parameters()),"steps":500,
                              "stop":"fixed update cap","trace":trace,"N3_exact_predicted_LP":projected})
atomic_json(root / "S_DONE.json", {"conditions":len(cases)*len(architecture),"cases":cases})
