"""Resumable shared Validation landscape evaluation for frozen Stage A checkpoint IDs."""
import argparse
from dataclasses import replace
import json
import time
from pathlib import Path

import numpy as np
import torch

from phase_ii.common import WorkLimitExceeded, population
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_ii.line_a.responses import Response
from phase_iii.diagnostics import descriptors
from phase_iii.execution import RealTrack, atomic_json, digest
from phase_iii.geometry import signed_matrix
from phase_iii.networks import DeepSets, ResponsePredictor, SetTransformer, weights
from phase_iii.teacher import Domain, mirror


ARMS = ("N0", "N1-medium", "N2", "N3")
FRAMES = (0, 9, 19, 29, 39)


def load_json(path):
    return json.loads(path.read_bytes())


def load_models(training_root, manifest):
    if set(ARMS) != set(manifest):
        raise ValueError("the four Stage A architecture identities are required")
    models = {}
    for arch in ARMS:
        if set(manifest[arch]) != {"best", "latest", "lowest_training_loss"}:
            raise ValueError(f"missing checkpoint role for {arch}")
        seen = set()
        for role, epoch in manifest[arch].items():
            if not isinstance(epoch, int) or not 1 <= epoch <= 30:
                raise ValueError(f"invalid epoch for {arch}/{role}")
            if epoch in seen:
                continue
            seen.add(epoch)
            path = training_root / arch / f"epoch-{epoch:02}.pt"
            expected = load_json(path.with_suffix(".json"))["checkpoint_sha256"]
            if digest(path) != expected:
                raise ValueError(f"checkpoint hash mismatch for {arch}/{role}")
            if arch == "N2":
                model = SetTransformer(194)
            elif arch == "N3":
                model = ResponsePredictor(194)
            else:
                model = DeepSets(194, arch)
            checkpoint = torch.load(path, weights_only=True, map_location="cpu")
            if checkpoint["epoch"] != epoch or checkpoint["offset"] != 84:
                raise ValueError(f"incomplete checkpoint for {arch}/{role}")
            model.load_state_dict(checkpoint["model"])
            models[f"{arch}/{epoch:02}"] = (arch, model.eval(), expected)
    return models


def evaluate(args):
    torch.set_num_threads(1)
    manifest = load_json(args.selection)
    models = load_models(args.training_root, manifest)
    identity = {label: item[2] for label, item in models.items()}
    normalization = {
        name: tuple(np.asarray(stat) for stat in stats)
        for name, stats in load_json(args.training_root / "A_FORMAL_NORMALIZATION.json").items()
    }
    step = load_json(args.training_root / "A_FORMAL_N3_MIRROR.json")["selected"]

    def check_deadline():
        if time.time() + 30 >= args.deadline or (args.output / "BUDGET_STOP").exists():
            raise WorkLimitExceeded("shared Validation work deadline")

    cache = ExactTrackCache(args.prior / "stage-s/exact-cache", "Xnew", {
        "phase_ii_module": digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
        "phase_iii_candidate": digest(args.stage_s),
    })
    sources = population("validation")

    def cache_miss():
        raise ValueError("matching frozen Validation descriptor cache receipt is missing")

    started = time.monotonic()
    benchmarks = []
    for i in range(args.first_track, args.last_track):
        check_deadline()
        track_dir = args.output / f"{i:02}"
        missing = []
        for f in FRAMES:
            target = track_dir / f"{f:02}.json"
            if target.exists():
                if load_json(target)["checkpoint_hashes"] != identity:
                    raise ValueError(f"input identity changed for {target}")
            else:
                missing.append(f)
        if not missing:
            continue
        begin = time.monotonic()
        core = cache.get(sources[i], cache_miss)
        names = ("odd", "even", "counts", "radii", "scale_a", "scale_c", "gt_feature_loss")
        with np.load(args.prior / "formal-heldout-cache" / f"{i:03}.npz", allow_pickle=False) as held:
            np.testing.assert_array_equal(held["feature_ids"], np.concatenate(core.feature_ids))
            loaded = replace(core, held_out=Response(*(held[name] for name in names)))
        track = RealTrack("validation", i, args.checkout, loaded_track=loaded)
        loader_seconds = time.monotonic() - begin
        values = {"X0": track.track.x0, **track.track.modules}
        inputs = descriptors(values, "Xnew", normalization).astype("float32")
        for f in missing:
            check_deadline()
            frame = track.frame(f)
            first, last = track.offsets[f : f + 2]
            x = torch.from_numpy(inputs[first:last])
            comparators = {"Uniform": np.ones(len(x)), "Numerical Oracle": frame["teacher"]}
            solver = {}
            inference = time.monotonic()
            with torch.no_grad():
                for label, (arch, model, _) in models.items():
                    raw = model(x)
                    if arch == "N3":
                        response = track.track.response
                        response_pred = signed_matrix(
                            raw.double().numpy(), response.radii, response.scale_a, response.scale_c
                        )
                        weight, solver[label] = mirror(
                            response_pred, Domain(np.zeros(len(x), dtype=bool)), 16, step
                        )
                    else:
                        weight = weights(raw).numpy()
                    if not np.isfinite(weight).all() or abs(weight.sum() - len(x)) > 1e-7:
                        raise ArithmeticError(f"invalid W0 weights for {label}")
                    if weight.min() < -1e-7 or weight.max() > 4 + 1e-7:
                        raise ArithmeticError(f"weights outside W0 for {label}")
                    comparators[label] = weight
            inference = time.monotonic() - inference
            result = track.landscape(frame, comparators, check_deadline)
            atomic_json(track_dir / f"{f:02}.json", {
                "architecture": "matched Stage A",
                "track": i,
                "frame": f,
                "checkpoint_hashes": identity,
                "track_prepare_s": loader_seconds,
                "inference_s": inference,
                "landscape": result,
                "solver": solver,
                "probes": {name: track.probes(frame, weight) for name, weight in comparators.items()},
            })
            benchmarks.append(result["wall"])
    return {"new_banks": len(benchmarks), "total_seconds": time.monotonic() - started,
            "landscape_wall_s": benchmarks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_root", type=Path)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("deadline", type=int)
    parser.add_argument("prior", type=Path)
    parser.add_argument("stage_s", type=Path)
    parser.add_argument("--first-track", type=int, default=0)
    parser.add_argument("--last-track", type=int, default=24)
    options = parser.parse_args()
    if not 0 <= options.first_track < options.last_track <= 24:
        parser.error("track range must be within the frozen Validation population")
    print(json.dumps(evaluate(options), allow_nan=False))
