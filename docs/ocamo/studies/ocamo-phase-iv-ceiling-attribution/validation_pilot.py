"""One frozen Validation trajectory for Phase IV engineering measurements."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic, time

import numpy as np
import torch

from ceilings import aggregate_groups, exact_descriptor_groups, geometric_ceiling, grouped_response_approximation
from phase_ii.common import population
from phase_ii.line_a.exact_cache import ExactTrackCache
from phase_ii.line_a.responses import Response
from phase_iii.diagnostics import descriptors
from phase_iii.execution import RealTrack, array_save, atomic_json, digest
from phase_iii.geometry import rotation_error
from phase_iii.networks import SetTransformer, weights
from pretest import FIXED_BANK_FRAMES


def run(checkout, training, stage_x, output, hard_deadline):
    torch.set_num_threads(1)
    begin = monotonic()
    eligibility = json.loads(stage_x.read_bytes())
    model = eligibility["winner"]
    if (eligibility["historical_test_used"] is not False or model["epoch"] != 21
            or model["condition"]["input"] != "Xnew" or model["condition"]["domain"] != "W0"
            or model["temperature"] != 0):
        raise ValueError("frozen N2 mismatch")
    checkpoint = training / "N2" / "epoch-21.pt"
    if digest(checkpoint) != model["sha256"]:
        raise ValueError("N2 checkpoint SHA-256 mismatch")
    network = SetTransformer(194).eval()
    network.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
    norms = {key: tuple(np.asarray(part) for part in value) for key, value in
             json.loads((training / "A_FORMAL_NORMALIZATION.json").read_bytes()).items()}
    before = monotonic()
    prior = training.parent / "ocamo-phase-iii-a-ii-1796187406"
    item = population("validation")[0]
    cache = ExactTrackCache(prior / "stage-s/exact-cache", "Xnew", {
        "phase_ii_module": digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
        "phase_iii_candidate": digest(Path(__file__).with_name("frozen_stage_s.py")),
    })

    def missing():
        raise ValueError("approved Validation exact cache is unavailable")

    archived_track = cache.get(item, missing)
    with np.load(prior / "formal-heldout-cache" / "000.npz", allow_pickle=False) as held:
        np.testing.assert_array_equal(np.concatenate(archived_track.feature_ids), held["feature_ids"])
        archived_track = replace(archived_track, held_out=Response(
            *(held[key] for key in ("odd", "even", "counts", "radii", "scale_a", "scale_c", "gt_feature_loss"))))
    track = RealTrack("validation", 0, checkout, loaded_track=archived_track, source=item)
    load_s = monotonic() - before
    datum = {"X0": track.track.x0, **track.track.modules}
    inputs = {name: np.asarray(descriptors(datum, name, norms), dtype=np.float32)
              for name in ("X0", "Xphysics", "Xnew")}
    sample_hash = {"checkpoint": model["sha256"], "stage_x": digest(stage_x),
                   "pilot": digest(Path(__file__))}
    resume_count = 0

    def check():
        if time() + 25 >= hard_deadline or (output / "BUDGET_STOP").exists():
            raise TimeoutError("engineering lease deadline")

    results = []
    for frame in FIXED_BANK_FRAMES:
        check()
        target = output / f"pilot-frame-{frame:02}.json"
        matrix_path = output / f"pilot-matrix-{frame:02}.npz"
        if target.exists():
            saved = json.loads(target.read_bytes())
            if saved["identity"] != sample_hash or saved["matrix_sha256"] != digest(matrix_path):
                raise ValueError("invalid pilot resume artifact")
            results.append(saved)
            resume_count += 1
            continue
        started = monotonic()
        row = track.frame(frame)
        left, right = track.offsets[frame:frame+2]
        n = int(right-left)
        inference = monotonic()
        with torch.no_grad():
            w = weights(network(torch.from_numpy(inputs["Xnew"][left:right])), None, beta=0,
                        temperature=0.0).numpy().astype(np.float64)
        inference_s = monotonic() - inference
        # Pilot uses a small fixed stencil to measure the same original evaluator.
        lattice = np.stack(np.meshgrid(*([[-18, -9, 0, 9, 18]] * 3), indexing="ij"), axis=-1).reshape(-1, 3)
        candidates = np.vstack([np.deg2rad(lattice), track.gt])
        costs = []
        evaluations = []
        for candidate in candidates:
            check()
            first = monotonic()
            costs.append(row["evaluator"].terms(row["camera"], candidate)[1])
            evaluations.append(monotonic()-first)
        matrix = np.asarray(costs, dtype=np.float64)
        near = np.rad2deg(rotation_error(track.gt, candidates)) <= 0.5
        candidates_near = np.flatnonzero(near)
        far = np.flatnonzero(~near)
        m_start = monotonic()
        array_save(matrix_path, candidates_rad=candidates, feature_losses=matrix, feature_ids=row["id"])
        store_s = monotonic()-m_start
        courses = {}
        for name, groups in {"free": np.arange(n),
                             **{key: exact_descriptor_groups(values[left:right]) for key, values in inputs.items()}}.items():
            check()
            t = monotonic()
            aggregated, _, counts = aggregate_groups(row["p"], groups)
            qp = grouped_response_approximation(aggregated, counts, row["p"] @ row["teacher"],
                                                max_steps=20, tolerance=1e-7, check=check)
            qp_s = monotonic()-t
            t = monotonic()
            lp = geometric_ceiling(matrix, near, groups, candidates_near[-1:],
                                   tolerance=track.tolerance["absolute"] * n, seconds=1, check=check)
            courses[name] = {"n_groups": len(counts), "qp_s": qp_s, "lp_s": monotonic()-t,
                             "qp_gap": qp["gap"], "lp_status": lp["status"],
                             "lp_witness_lower": lp["lower"], "lp_upper": lp["upper"]}
        payload = {"frame": frame, "identity": sample_hash, "features": n,
                   "candidates": len(candidates), "far_candidates": len(far),
                   "original_candidate_s": evaluations, "n2_forward_projection_s": inference_s,
                   "n2_weight_sum": float(w.sum()), "matrix_sha256": digest(matrix_path),
                   "matrix_bytes": matrix_path.stat().st_size, "matrix_store_s": store_s,
                   "elapsed_s": monotonic()-started, "domains": courses,
                   "feature_id_sha256": sha256(np.asarray(row["id"]).tobytes()).hexdigest()}
        atomic_json(target, payload)
        results.append(payload)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    atomic_json(output / "VALIDATION_PILOT.json", {
        "status": "ENGINEERING_COMPONENT_SAMPLE", "historical_test_opened": False, "split": "validation",
        "trajectory": 0, "frames": results, "resumed_frames": resume_count, "load_s": load_s,
        "wall_s": monotonic()-begin, "rss_kib": usage.ru_maxrss, "workspace_free_bytes": os.statvfs(output).f_bavail
        * os.statvfs(output).f_frsize,
    })


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:5]), int(sys.argv[5]))
