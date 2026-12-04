import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ceilings import (aggregate_groups, exact_descriptor_groups, geometric_ceiling,
                      grouped_response_approximation, search_attribution)
from paired import paired_scene_interval, stable_fresh_time
from response_neighbors import module_balanced, response_neighbors
from pretest import CUMULATIVE_FRAMES, FIXED_BANK_FRAMES, MODULES, STAGE_R_STATUS, authorize


class CeilingTests(unittest.TestCase):
    def test_four_landscapes_and_search_harm(self):
        degrees = np.array([0.1, 3.0])
        rotations = np.deg2rad(np.column_stack((degrees, np.zeros((2, 2)))))
        cases = (([0, 1], 0, "S0"), ([0, 1], 1, "S1"), ([1, 0], 0, "S2"),
                 ([1, 0], 1, "S3"), ([0, 0], 1, "S4"))
        for loss, local, label in cases:
            with self.subTest(label=label):
                row = search_attribution(loss, degrees, rotations, local, 0.5, 1e-9, 2)
                self.assertEqual(row["classification"], label)
                self.assertGreaterEqual(row["G"], 0)
                self.assertGreaterEqual(row["C_deg"] + 1e-12, abs(row["A_deg"] - row["B_deg"]))
                self.assertLessEqual(row["C_deg"], row["A_deg"] + row["B_deg"] + 1e-12)

    def test_equal_inputs_can_remove_geometric_feasibility(self):
        feature_losses = [[0, 2], [2, 0]]
        near = [True, False]
        check = lambda: None
        free = geometric_ceiling(feature_losses, near, [0, 1], [0], tolerance=1e-8, seconds=1, check=check)
        groups = exact_descriptor_groups([[0.0, 1.0], [-0.0, 1.0]])
        tied = geometric_ceiling(feature_losses, near, groups, [0], tolerance=1e-8, seconds=1, check=check)
        self.assertEqual(free["status"], "FEASIBLE")
        self.assertAlmostEqual(free["lower"], 4)
        self.assertEqual(tied["status"], "RULED_OUT")
        self.assertAlmostEqual(tied["upper"], 0)

    def test_grouped_response_primal_dual_bounds(self):
        target = np.array([2.0, 0.0])
        for labels, expected in (([0, 1], 0.0), ([0, 0], 1.0)):
            matrix, _, counts = aggregate_groups(np.eye(2), labels)
            result = grouped_response_approximation(matrix, counts, target, max_steps=10,
                                                    tolerance=1e-9, check=lambda: None)
            self.assertAlmostEqual(result["upper"], expected)
            self.assertAlmostEqual(result["lower"], expected)
            self.assertTrue(result["achieved_tolerance"])
            self.assertLess(result["primal_residual"], 1e-10)

    def test_scene_pairing_and_five_fresh_outputs(self):
        a = {("s1", 0): 0.0, ("s1", 1): 1.0, ("s2", 2): 0.0, ("s2", 3): None}
        b = {("s1", 0): 1.0, ("s1", 1): 2.0, ("s2", 2): 3.0, ("s2", 3): 3.0}
        pair = paired_scene_interval(a, b, seed=123)
        self.assertEqual(pair["difference"], 2.0)
        self.assertEqual(pair["pairs"], 3)
        self.assertEqual(pair["missing_trajectories"], [("s2", 3)])
        trace = [{"fresh_output": i != 2, "so3_degrees": 0.4, "output_s": i+0.01} for i in range(8)]
        self.assertIsNone(stable_fresh_time(trace[:7], 0.5))
        self.assertEqual(stable_fresh_time(trace, 0.5), 7.01)

    def test_neighbors_keep_split_and_missingness_coverage(self):
        x = module_balanced([[0, 0], [1, 0], [2, 1]], (2,))
        q = np.ones((3, 78))
        q[1] = -1
        opts = dict(train_identity=[1, 2, 3], query_identity=[4, 5],
                    train_missing=[[False], [False], [True]], query_missing=[[False], [True]],
                    counts=(1, 2))
        out = response_neighbors(x, q, x[[0, 2]], **opts)
        self.assertEqual(out[1]["covered"].tolist(), [True, True])
        self.assertEqual(out[2]["covered"].tolist(), [True, False])
        self.assertEqual(out[2]["signed_conflict_rate"][0], 1)
        self.assertTrue(np.isnan(out[2]["conditional_variance_proxy"][1]))
        with self.assertRaises(ValueError):
            response_neighbors(x, q, x[[0, 2]], **(opts | {"query_identity": [3, 5]}))

    def test_pretest_requires_exact_amendment_and_modules(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            amendment = path / "amendment.md"
            amendment.write_text(STAGE_R_STATUS)
            freeze = path / "freeze.json"
            stage_x, actual = {"historical_test_used": False}, {"code": "synthetic-code-id"}
            with self.assertRaises(ValueError):
                authorize(freeze, amendment, stage_x, actual)
            lock = {"status": "FROZEN", "stage_r_status": STAGE_R_STATUS,
                    "amendment_sha256": hashlib.sha256(amendment.read_bytes()).hexdigest(),
                    "population": {"tracks": 108, "scenes": 18, "frames_per_track": 40,
                                   "shared_bank_frames": FIXED_BANK_FRAMES, "cumulative_frames": CUMULATIVE_FRAMES},
                    "modules": {module: {"synthetic_fixture": True} for module in MODULES}, "identities": actual}
            freeze.write_text(json.dumps(lock))
            self.assertEqual(authorize(freeze, amendment, stage_x, actual), lock)
            del lock["modules"]["search_ceiling"]
            freeze.write_text(json.dumps(lock))
            with self.assertRaises(ValueError):
                authorize(freeze, amendment, stage_x, actual)


if __name__ == "__main__":
    unittest.main()
