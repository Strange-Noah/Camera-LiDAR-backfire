"""Frozen development matrix descriptions. No experiment is launched here."""
from itertools import product


def matrix():
    return {
        "A0": {
            "track_set": "a0_pilot", "starts": 7, "single_frames": list(range(1, 41)),
            "prefixes": [5, 10, 20, 40], "variants": ["G", "M", "C"],
            "frontier_alpha": [0, 0.5, 1],
        },
        "A1": {"objectives": ["G0", "R", "M", "C"],
               "margin_candidates": ["hard", "tau0.1", "tau0.01"], "constraint_mu": [1, 10]},
        "A2": {"controls": ["X0", "Xnew", "permuted"], "poses": ["pre-repair", "dynamic"]},
        "A3": [{"id": f"A-{loss}-{descriptor}", "loss": loss, "descriptor": descriptor,
                "seed": 20261127, "schedule": "Tmix", "epochs": 30}
               for loss, descriptor in product(("G0", "R", "M", "C"), ("X0", "Xnew"))],
        "A3_after_selection": {
            "repeats": [20261128, 20261129],
            "module_controls": ["X0", "X0-matched", "Xnew", "Xnew-XS", "Xnew-XJ", "Xnew-XV"],
        },
        "A4": {"selected_loss_and_g0": ["T1", "T5", "T10", "T20", "T40", "Tmulti", "Tmix"]},
        "A5": {"validation_gate": "A4", "histories": ["H5", "H10", "Hexp"]},
        "B1": {"track_set": "a0_pilot", "radius_deg": [0.1, 0.5, 1, 3, 5, 10, 18],
               "query_counts": [1, 7, 16, 32, 64],
               "strategies": ["original", "visibility", "tile", "feature", "fixed"]},
        "B1-d": {"models": ["D-FD7", "D-AN", "D-Hybrid"],
                 "coordinate_comparison": "native additive and camera-right"},
        "B2-fixed": [
            {"experiment": name, "prefix": prefix, "calls": calls, "global_share": fraction}
            for name, prefix, calls in product(
                ("B00", "B01-P", "B01-Q", "B02", "B03", "B04", "B05"),
                (5, 10, 20, 40), (8, 16, 32, 64, 128))
            for fraction in ((0.25, 0.5, 0.75) if name in {"B03", "B04", "B05"} else (0.5,))
        ],
        "B2-online": {
            "scopes": ["current", "prefix"], "budget_multipliers": [0.5, 1, 2, 4],
            "explore_lengths": [5, 10, 20], "retained": [1, 3, 5],
            "revisit": [False, True], "switch": ["fixed", "certified"],
            "controls": ["original_tracker", "global_only", "local_only", "retained_global_local"],
        },
        "reference": {"prefixes": [5, 10, 20, 40], "new_queries_per_prefix": 128,
                      "population": "frozen matched tracks", "online_access": False},
        "B12": {"evaluators": ["Original", "RAEE"], "search": [
            "SGDSchaul", "selected broad + local", "region-adaptive"],
            "comparison": ["candidate parity", "matched logical budget", "matched CPU budget"]},
    }
