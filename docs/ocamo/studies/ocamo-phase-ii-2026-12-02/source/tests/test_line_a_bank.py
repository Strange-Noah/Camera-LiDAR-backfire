from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from phase_ii.line_a.bank import bank_metrics


class BankTests(unittest.TestCase):
    def test_historical_relative_candidate_is_translated_to_native(self):
        truth = np.array([0.0, 0.0, 0.2])
        shape = (200, 200)
        intrinsic = np.eye(3)
        geometry = [(np.eye(4), intrinsic, shape, i) for i in range(40)]
        points = np.array([[5.0, 0.0, 1.0]])
        # Identity in the archive is the truth correction. A 90° relative
        # candidate cannot belong to the legal native component box.
        data = dict(xyz=points, feature_id=[1], image_edge_xy=np.tile((50., 50.), (10, 1)),
                    candidate_bank_rad=np.array([[0, 0, 0], [0, 0, np.pi/2]]))
        archive = SimpleNamespace(geometry=lambda *args: (geometry, truth),
                                  packet=lambda *args, **kwargs: data)
        visited = []
        def camera_points(rows, pose, theta):
            visited.append(theta.copy())
            return Rotation.from_rotvec(theta).inv().apply(rows)
        core = SimpleNamespace(camera_points=camera_points,
                               project=lambda rows, *args: (rows[:, :2], rows[:, 2] > 0))
        scores = bank_metrics(archive, None, None, core, np.ones(40, dtype=int),
                              {"uniform": np.ones(40)})
        self.assertEqual(scores["uniform"]["candidates"], 1)
        self.assertLess(scores["uniform"]["so3_degrees"], 1e-12)
        self.assertEqual(len(visited), 40)
        np.testing.assert_allclose(visited, np.tile(truth, (40, 1)), atol=1e-15, rtol=0)
