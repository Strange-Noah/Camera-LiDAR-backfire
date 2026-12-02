"""Resolve the revised Stage V cell IDs from a frozen direct-architecture choice."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("best_direct", choices=("N0","N1-medium","N2"))
args = parser.parse_args()
study = Path(__file__).resolve().parents[1]
matrix = json.loads((study / "STAGE_V_MATRIX.json").read_text())
training = json.loads((study / "CONFIG.json").read_text())["formal_training"]
reference = args.best_direct
archs = list(dict.fromkeys([reference, *matrix["always_include"]]))
conditions = [
    {
        "id": f"{arch}-{domain}-{projection}-Xnew",
        "architecture": arch,
        "domain": domain,
        "projection": projection,
        "action": "reuse_stage_a" if [domain, projection] == matrix["reuse_stage_a"] else "matched_training",
        "input": matrix["input"],
        "response_target": matrix["fixed_response_target"],
        "observable_mass_beta": matrix["observability"]["beta"] if domain == "Wv" else 0,
        "temperature_schedule": (
            {key: training[key] for key in ("smooth_start_temperature","smooth_final_temperature","anneal_epochs")}
            if projection == "smooth" else None
        ),
    }
    for arch in archs
    for domain, projection in [
        *matrix["shared_conditions"],
        *(matrix["best_direct_additional_conditions"] if arch == reference else []),
    ]
]
print(json.dumps({
    "revision": matrix["revision"],
    "reference": reference,
    "conditions": conditions,
    "prerequisites": matrix["stage_a_prerequisites"],
    "training": {**training, "initialization": "same_architecture_and_seed_as_stage_a",
                 "optimizer_initial_state": "fresh", "track_order": "stage_a", "frames_per_track": 40},
    "selection": matrix["selection"],
    "stage_x": matrix["stage_x"],
}, indent=2))
