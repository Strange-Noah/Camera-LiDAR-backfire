import json
import unittest
import numpy as np
from phase_ii.line_b.realtime import WorkMeter, causal_replay, timed_minimize


class Clock:
    def __init__(self):
        self.now=0.
    def __call__(self):
        return self.now
    def wait(self,seconds):
        self.now+=seconds


class ReplayTests(unittest.TestCase):
    def test_causal_budget_and_cross_frame_version(self):
        clock=Clock()
        for strict in (True,False):
            clock.now=0.
            seen=[]
            def load(i):
                self.assertGreaterEqual(clock.now,(0.,1.,3.)[i])
                return i
            def step(prefix,meter,publish):
                seen.append(prefix)
                if len(prefix)==1:
                    meter.operation(clock.wait,1.2)
                publish([0,0,len(prefix)])
            rows=causal_replay(np.array([0.,1.,3.]),load,step,
                  alpha=.5,initial_period=1.,strict=strict,clock=clock,wait=clock.wait)
            self.assertEqual(seen,[(0,),(0,1),(0,1,2)])
            json.dumps(rows,allow_nan=False)
            self.assertEqual([r["slot_allowance"] for r in rows],[.5,.5,1.])
            self.assertTrue(rows[0]["deadline_miss"])
            self.assertEqual(rows[0]["output_version"],None if strict else 1)
            self.assertEqual(rows[0]["operation_overruns"],1)
            self.assertEqual(rows[2]["output_version"],3)

    def test_optimizers_stop_at_callback_boundaries(self):
        for method in ("DIRECT","Powell","BOBYQA"):
            with self.subTest(method=method):
                clock=Clock()
                solver=WorkMeter(.055,clock)
                def loss(point):
                    clock.wait(.01)
                    return sum(x*x for x in point)
                result=timed_minimize(method,loss,[.1,.1,.1],[(-.3,.3)]*3,solver,
                                      lambda _:True,evaluation_estimate=.01)
                self.assertEqual(result["termination"],"wall-clock deadline")
                self.assertEqual(result["calls"],5)
                self.assertIsNotNone(result["incumbent"])
                self.assertEqual(result["wall_overruns"],0)
