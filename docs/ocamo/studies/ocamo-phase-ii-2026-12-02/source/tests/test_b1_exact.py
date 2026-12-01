import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from phase_ii.line_b.benchmark import measured_strategy_table, run_derivatives, run_exact
from phase_ii.line_b.derivatives import finite_difference, hybrid_right, native_response, right_derivatives
from phase_ii.line_b.exact import RAEE, rotvec_box_ball, _project, _visible


class ExactTests(unittest.TestCase):
    def fixture(self, weights=None):
        rng = np.random.default_rng(127)
        # Near-boundary, invisible, behind-camera and interior features.
        points = np.vstack([rng.uniform((-2, -2, 1), (2, 2, 7), size=(40, 3)),
                            [[-5, 0, 5], [5, 0, 5], [0, -5, 5], [0, 5, 5],
                             [0, 0, 0], [0, 0, -5], [0, 0, 4]]])
        intrinsic = np.array([[130, 9, 130], [0, 130, 130], [0, 0, 1]])
        edges = rng.uniform(0, 260, (1100, 2))
        edges[:4] = [[130, 129], [130, 131], [129, 130], [131, 130]]
        if weights is None:
            weights = np.ones(len(points))
        evaluator = RAEE()
        frame = evaluator.prepare_frame(points, intrinsic, edges, (260, 260), weights, np.arange(len(points)))
        return evaluator, frame

    def test_strict_and_nonstrict_projection(self):
        evaluator, frame = self.fixture()
        original = evaluator.terms(frame, [0, 0, 0])
        np.testing.assert_array_equal(original[0][-7:], [True, False, True, False, False, False, True])
        region = evaluator.prepare_region(frame, [0, 0, 0], 0.)
        np.testing.assert_array_equal(evaluator.terms(frame, [0, 0, 0], region)[0], original[0])
        self.assertTrue(region.invisible[-2])
        self.assertTrue(region.visible[-1])
        self.assertFalse(region.visible[-7])

    def test_box_and_in_region_certificates(self):
        center, radius = rotvec_box_ball([-0.31] * 3, [0.31] * 3)
        self.assertGreater(radius, .31)
        evaluator, frame = self.fixture()
        rng = np.random.default_rng(28)
        for degrees in [.1, 1., 10., 18.]:
            rho = np.deg2rad(degrees)
            region = evaluator.prepare_region(frame, center, rho)
            base_points = frame.points
            base_pixels = _project(base_points, frame.intrinsic)
            for _ in range(30):
                axis = rng.normal(size=3)
                theta = .999999 * rho * axis / np.linalg.norm(axis)
                points = Rotation.from_rotvec(theta).inv().apply(frame.points)
                self.assertTrue(np.all(np.linalg.norm(points - base_points, axis=1)
                                       <= 2 * frame.norms * np.sin(rho / 2) + 1e-14))
                valid = np.isfinite(region.eta)
                pixels = _project(points, frame.intrinsic)
                self.assertTrue(np.all(np.linalg.norm((pixels - base_pixels)[valid], axis=1)
                                       <= region.eta[valid]))
                visible = _visible(points, pixels, frame.image_size)
                self.assertTrue(np.all(visible[region.visible]))
                self.assertTrue(np.all(~visible[region.invisible]))
                _, _, _, ids = evaluator.terms(frame, theta)
                for i, members in region.candidates.items():
                    if visible[i]:
                        self.assertLessEqual(set(ids[i]), set(members))
                for i, members in region.stable.items():
                    if visible[i]:
                        self.assertEqual(set(ids[i]), set(members))
        with self.assertRaises(ValueError):
            evaluator.exact_evaluate(frame, [1, 0, 0], region)

    def test_exact_and_lower_bound_with_roundoff(self):
        weights = np.ones(47)
        weights[0], weights[1] = -1e-9, 2 + 1e-9
        evaluator, frame = self.fixture(weights)
        self.assertEqual(frame.weights[0], -1e-9)
        settings = dict(radii_degrees=[.1, 5, 18], query_counts=[1, 7, 16])
        rows = run_exact(evaluator, frame, np.zeros(3), settings)
        self.assertEqual(len(rows), 36)
        self.assertTrue(all(max(row["absolute_error"]) < 2e-8 for row in rows))
        self.assertTrue(any(row["fixed_neighbor"] > .3 for row in rows))
        self.assertTrue(any(row["tile_candidate_sizes"] for row in rows))
        table = measured_strategy_table(rows)
        self.assertEqual(len(table), 3)
        self.assertEqual(set(table[0]["break_even_queries"]), {"visibility", "feature", "tile", "fixed"})

    def test_hessian_and_coordinates_nonzero_rotvec(self):
        evaluator, frame = self.fixture()
        theta = np.array([.08, -.04, .07])
        objective = lambda candidate: evaluator.exact_evaluate(frame, candidate)
        h = 2e-6
        right = right_derivatives(evaluator, frame, theta)
        native = native_response(theta, right)
        for analytic, local in [(right, True), (native, False)]:
            fd = finite_difference(objective, theta, h=h, full=True, right=local)
            np.testing.assert_allclose(analytic.gradient, fd.gradient, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(analytic.hessian, fd.hessian, atol=.2, rtol=3e-5)
        self.assertGreater(np.linalg.norm(native.hessian - right.hessian), 100)
        self.assertEqual(hybrid_right(evaluator, frame, theta, .001).method, "D-Hybrid/FD")
        self.assertEqual(run_derivatives(evaluator, frame, theta, {"steps": [1e-5]})[0]["h"], 1e-5)

    def test_stable_neighbors_and_hybrid_approval(self):
        evaluator = RAEE()
        frame = evaluator.prepare_frame([[0., 0, 5]], [[100, 0, 50], [0, 100, 50], [0, 0, 1]],
                                        [[50, 50 + i] for i in range(10)], (100, 100),
                                        [1.], ["frozen-0"])
        region = evaluator.prepare_region(frame, [0, 0, 0], .001, "fixed")
        self.assertEqual(len(region.stable[0]), 10)
        self.assertEqual(hybrid_right(evaluator, frame, [0, 0, 0], .001, True).method, "D-Hybrid/AN")
        self.assertEqual(RAEE.choose_strategy(.1, 1, [{"radius": .1, "original": 1, "strategies": {"fixed": (2, .1)}}]), "original")
        self.assertEqual(RAEE.choose_strategy(.1, 10, [{"radius": .1, "original": 1, "strategies": {"fixed": (2, .1)}}]), "fixed")
