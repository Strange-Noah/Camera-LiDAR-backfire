"""Run a bounded frozen-Validation fixed-slot causal smoke comparison."""
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import monotonic, time

import numpy as np
import torch

from phase_ii.archive import Archive
from phase_ii.common import WorkLimitExceeded, population
from phase_ii.line_a.cloud import frozen_module
from phase_iii.execution import RealTrack, atomic_json, digest
from phase_iii.networks import SetTransformer

from observation_source import exact_original_loss, online_source
from online_ablation import ARMS, dynamic_replay, offline_geometry
from online_policy import model_dynamic
from paired import stable_fresh_time


def run(checkout, training, stage_x, output, hard_end):
    torch.set_num_threads(1)
    winner = json.loads(stage_x.read_bytes())["winner"]
    checkpoint = training / "N2" / "epoch-21.pt"
    identity = {"checkpoint": digest(checkpoint), "stage_x": digest(stage_x),
                "replay": digest(Path(__file__).with_name("online_ablation.py"))}
    if (winner["sha256"] != identity["checkpoint"] or winner["condition"]["input"] != "Xnew"
            or winner["temperature"] != 0 or winner["condition"]["domain"] != "W0"):
        raise ValueError("frozen N2 identity changed")
    model = SetTransformer(194).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
    norm = {key: tuple(np.asarray(x) for x in value) for key, value in
            json.loads((training/"A_FORMAL_NORMALIZATION.json").read_bytes()).items()}
    conditional = json.loads(Path(__file__).with_name("conditional-v1.json").read_bytes())
    data = frozen_module(checkout, "data")
    archive = Archive()
    item = population("validation")[0]
    track = RealTrack("validation", 0, checkout, source=item)
    def check():
        if time() + 25 >= hard_end or (output/"BUDGET_STOP").exists():
            raise WorkLimitExceeded("Validation smoke deadline")

    model_map = {"N2": (dict(winner["condition"], temperature=winner["temperature"]), model)}
    predictor = model_dynamic(track, model_map, data, norm, None, None, conditional["edge_support_px"])
    timestamps, load = online_source(track, archive, item, before_open=lambda _index: check())
    records = []
    for mode in ("end_to_end", "optimizer_only"):
        for method in ARMS:
            check()
            target = output / "online-validation" / f"{mode}-{method}.json"
            if target.exists():
                saved = json.loads(target.read_bytes())
                if saved["identity"] != identity:
                    raise ValueError("mismatched online pilot archive")
                records.append(saved)
                continue
            started = monotonic()
            def predict(frame, state, index):
                return predictor(frame, state, index, "N2")

            trace = offline_geometry(dynamic_replay(timestamps, load, predict, exact_original_loss,
                                     arm_name=method, share=None, mode=mode, check=check), track.gt)
            if len(trace) != 40:
                raise ValueError("pilot should emit all physical observations")
            row = {"identity": identity, "mode": mode, "method": method,
                   "scene": sha256(item.scene.encode()).hexdigest()[:16],
                   "fresh_outputs": sum(f["fresh_output"] for f in trace),
                   "next_arrival_misses": sum(f["deadline_miss"] for f in trace),
                   "slot_exceeded": sum(f["budget_expired"] for f in trace),
                   "stable_0p5_time": stable_fresh_time([dict(f, output_s=f["output_time"]) for f in trace], .5),
                   "runtime_s": monotonic()-started, "trace": trace}
            atomic_json(target, row)
            records.append(row)
    atomic_json(output/"ONLINE_VALIDATION_SMOKE.json",
                {"status":"ENGINEERING_COMPONENT_SAMPLE", "test_used":False, "scenes":1, "tracks":1,
                 "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "records":records})


if __name__ == "__main__":
    try:
        run(*(Path(arg) for arg in sys.argv[1:5]), int(sys.argv[5]))
    except WorkLimitExceeded:
        raise SystemExit(75) from None
