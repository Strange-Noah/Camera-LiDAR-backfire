"""Synthetic geometry and archive tests. No profile, sensor data or network required."""
import gzip
from hashlib import sha256
import json
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation as R
from angles import bounds, VIEWS, CONFIGS
import bias as b


def pose(v):
    m = np.eye(4)
    m[:3, :3] = R.from_rotvec(v, degrees=True).as_matrix()
    return m


class Test(unittest.TestCase):
    def test_common_vs_flip(self):
        t = pose([0, 3, 0])[:3, :3]
        a = np.broadcast_to(t, (4, 20, 3, 3)).copy()
        z = a.copy()
        z[:, ::2] = t.T
        b.close(b.norm(b.log(a)), b.norm(b.log(z)))
        self.assertAlmostEqual(b.describe(a)["coherence"], 1.)
        self.assertAlmostEqual(b.describe(z)["coherence"], 0.)
        self.assertAlmostEqual(b.transfer(a, a)["after"]["mean_deg"], 0.)
        self.assertAlmostEqual(b.transfer(a, z)["after"]["mean_deg"], 3.)
        self.assertAlmostEqual(b.transfer(a, a.swapaxes(-1, -2))["after"]["mean_deg"], 6.)

    def test_intervals(self):
        a = np.array([[0, 1, 2, 0, 0], [3, 4, 5, 5, 4], [2, 2, 2, 2, 2], [4, 4, 4, 4, 7.]])
        got = bounds(a)
        self.assertEqual((got["tail_span_gt2"], got["stable_cap"]), (1, 2))
        self.assertEqual(got["hits_cap"], max(sum(abs(a.ravel()-x) <= 1) for x in range(8)))

    def test_slope(self):
        x = np.r_[np.eye(3), -np.eye(3)]
        K = np.array([[1, 0, .3], [0, .1, 0], [-.1, 0, -.5]])
        out = b.response(x, x @ K.T+[1, -2, 3])
        b.close(out["gain"], K)
        b.close(out["intercept_deg"], [1, -2, 3])
        self.assertLess(b.response(x[:2], x[:2])["rank"], 4)

    def test_panel(self):
        # Non-identity, non-commuting reference. 3° -> 0° -> 2° -> 3° every frame.
        G = pose([23, 12, 7])
        G[:3, 3] = [1, 2, 3]
        start = pose([3, 0, 0]) @ G
        steps = []
        X = start
        for val in (-3, 2, 1):
            D = pose([val, 0, 0])
            X = D @ X
            steps.append([[0.]*6, D.tolist(), X.tolist()])
        info = dict(frame_deg=[3.]*40, step_deg=[0., 2., 3.])
        scores, rows, xs = [{}, {}], [], {}
        for s in (1, 2):
            for v in VIEWS:
                for a, c in CONFIGS:
                    k = str(len(rows))
                    scores[s-1][k] = dict(camera=v, true=G.tolist(), arm=a, crop=c, cohort="T565")
                    rows.append(dict(scene=s, view=v, arm=a, crop=c, index=int(k), initial=3.,
                                     original=info, virtual=info, virtual_hash_changes=0))
                    xs[k] = dict(camera=v, arm=a, crop=c, status="OK", sample_hash="fixture",
                                 before=start.tolist(), after=X.tolist(), steps=steps)
        raw = gzip.compress(b"".join(json.dumps([k, dict(x, token=t)]).encode()+b"\n"
                            for t in range(40) for k, x in xs.items()))
        with patch.object(b, "parse", return_value=rows):
            _, traces = b.read_panel(lambda name: raw, scores)
        self.assertEqual(sum(len(u.reshape(-1, 3)) for e, u, drift in traces.values()), 11520)
        report = b.analyze_panel(rows, *traces["virtual"])
        json.dumps(report, allow_nan=False)
        p = report[VIEWS[1]]["3D_initial"]["scenes"][1]
        b.close(p["late"]["center_deg"], [3., 0., 0.])
        s = p["all_steps"]
        self.assertAlmostEqual(s[0]["gain_median"], 1.)
        self.assertEqual((s[0]["entered"], s[1]["lost"], s[2]["opposed"]), (40, 40, 40))
        self.assertEqual(p["other_scene_on_all"]["after"]["stable"], 1)
        damaged = [dict(xs["0"], token=i) for i in range(40)]
        damaged[19]["after"] = G.tolist()
        with self.assertRaises(ValueError):
            b.decode(damaged, G, rows[0], "virtual")

    def test_pressure(self):
        scores, frames = {}, []
        noise = np.vstack((np.eye(3), -np.eye(3), np.ones((4, 3)), np.zeros(3)))
        for v in VIEWS:
            for j, d in enumerate(noise):
                for a, crop in CONFIGS:
                    k = str(len(scores))
                    tags = dict(arm=a, crop=crop, camera=v)
                    scores[k] = dict(**tags, true=np.eye(4).tolist(), cohort="T565",
                                     condition="clean" if j == 10 else str(j))
                    D = pose([.1, .2, .3]-d)
                    x = dict(**tags, status="OK", before=pose(d).tolist(),
                             steps=[[[], D.tolist(), (D @ pose(d)).tolist()]])
                    frames.append(json.dumps([k, x]).encode()+b"\n")
        raw = gzip.compress(b"".join(json.dumps(dict(i=j)).encode()+b"\n"+b"".join(frames)
                                     for j in range(40)))
        digest = sha256(raw).hexdigest()
        rec = dict(output_sha256=digest, reopened=True, frames=40,
                   trajectories={k: sha256(row*40).hexdigest() for k, row in zip(scores, frames)})
        data = {"dev27a/receipt0": json.dumps(rec), "dev27a/rows0.gz": raw}
        with patch.dict(b.OBJECTS, {"dev27a/rows0.gz": (len(raw), digest)}):
            out = b.pressure(data.__getitem__, scores, 0)
        for v in VIEWS:
            b.close(out[v]["clean_increment_deg"], [.1, .2, .3])
            b.close(out[v]["noisy_fit"]["gain"], np.eye(3))
            self.assertEqual(out[v]["noisy_fit"]["n"], 10)


if __name__ == "__main__":
    unittest.main()
