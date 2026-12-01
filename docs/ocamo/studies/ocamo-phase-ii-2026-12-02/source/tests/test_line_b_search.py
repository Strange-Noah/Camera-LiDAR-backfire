import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from phase_ii.line_b.experiments import (
    ReferenceCandidate, b12_candidate_parity, build_reference, calibration_times, ceiling_metrics,
    check_reference, evaluator_frames, integrated, preparation_break_even, scene_paired_uncertainty,
)
from phase_ii.line_b.search import (
    BudgetStop, Frame, LIMIT, Objective, OnlineSearch, _trust_step, fixed_prefix, theta3,
)


def quadratic_frames(target=np.array([.055, -.031, .10])):
    def loss(theta):
        return float((theta-target)@(theta-target))

    def lower_bound(center,radius):
        return max(0,float(np.linalg.norm(center-target))-radius)**2

    def derivatives(theta):
        # Exact derivatives for F(theta(R exp(d))) at identity only. Tests
        # that exercise position updates use a true finite directional model below.
        h = 2e-5
        axes = np.eye(3)*h
        rot = Rotation.from_rotvec(theta)
        def value(step):
            return loss((rot*Rotation.from_rotvec(step)).as_rotvec())
        center = value(np.zeros(3))
        g = np.array([(value(d)-value(-d))/(2*h) for d in axes])
        H = np.diag([(value(d)+value(-d)-2*center)/h**2 for d in axes])
        for a in range(3):
            for b in range(a):
                x,y = axes[a], axes[b]
                H[a,b] = H[b,a] = (value(x+y)-value(x-y)-value(-x+y)+value(-x-y))/(4*h*h)
        return g,H
    return [Frame(str(i),loss,lower_bound,derivatives) for i in range(40)]


class TrackerFixture:
    """Small seven-query tracker test double, never used in a real runner."""
    def __init__(self, theta):
        self.theta = np.array(theta)
        self.accepted = 0

    def update(self, score):
        score(self.theta)
        diffs = np.eye(3)*.001
        plus = np.array([score(self.theta+d) for d in diffs])
        minus = np.array([score(self.theta-d) for d in diffs])
        self.accepted += 1
        if self.accepted>10:
            self.theta -= (plus-minus) / .002 * .001
        return {"status":"UPDATED" if self.accepted>10 else "BURN_IN"}


class SearchTests(unittest.TestCase):
    def test_budget_future_and_identity(self):
        frames = quadratic_frames()
        obj=Objective()
        obj.append(frames[0])
        with self.assertRaises(ValueError):
            obj.append(frames[0])
        with self.assertRaises(ValueError):
            obj.append({"gt": [0,0,0]})
        with self.assertRaises(ValueError):
            obj.query([0,0,0],2)
        with self.assertRaises(BudgetStop):
            obj.query([0,0,0],1)
        with self.assertRaises(ValueError):
            theta3([LIMIT+1e-12,0,0])
        obj.limit=2
        self.assertEqual(obj.query([0,0,0],1),obj.query([0,0,0],1))
        self.assertEqual(obj.account()["reused_exact_results"],1)

    def test_direct_grid_powell_and_bounded_budgets(self):
        frames = quadratic_frames()
        for experiment in ("B01-P","B03","B04","B05"):
            result=fixed_prefix(frames,experiment,5,32,tracker_factory=TrackerFixture)
            self.assertGreater(len(result["candidates"]),0)
            self.assertLessEqual(result["accounting"]["logical_frame_requests"],160)
            self.assertLessEqual(result["best_loss"],frames[0].loss(np.zeros(3)))
            for row in result["candidates"]:
                theta3(row[0])
        with self.assertRaises(ValueError):
            fixed_prefix(frames,"B04",6,32)

    def test_trust_validates_actual_descent_and_indefinite_hard_case(self):
        step = _trust_step(np.zeros(3), np.diag([-3.,2.,1.]), .04)
        self.assertAlmostEqual(abs(step[0]), .04)
        frames=quadratic_frames()
        outcome=fixed_prefix(frames,"B02",5,32)
        self.assertLess(outcome["best_loss"],1e-9)
        self.assertTrue(any(row["status"]=="accepted" for row in outcome["decisions"]))

    def test_online_causal_budget_and_resume(self):
        frames=quadratic_frames()
        search=OnlineSearch(tracker_factory=TrackerFixture)
        for frame in frames[:21]:
            row=search.push(frame)
            self.assertEqual(row["accounting"]["logical_frame_requests"],7*row["prefix"])
        payload=search.checkpoint(immutable_input_id="pinned")
        with self.assertRaises(ValueError):
            OnlineSearch.resume(payload,frames[:22], immutable_input_id="pinned",tracker_factory=TrackerFixture)
        resumed=OnlineSearch.resume(payload,frames[:21],immutable_input_id="pinned",tracker_factory=TrackerFixture)
        for frame in frames[21:]:
            one=search.push(frame)
            two=resumed.push(frame)
            self.assertEqual(one["theta"],two["theta"])
            self.assertEqual(one["accounting"]["logical_frame_requests"],two["accounting"]["logical_frame_requests"])
        self.assertEqual(search.finish()["status"], "unconfirmed")
        for multiplier in (.5,1,2,4):
            grid=OnlineSearch("B03",multiplier=multiplier,scope="prefix",tracker_factory=TrackerFixture)
            for frame in frames:
                row=grid.push(frame)
                self.assertLessEqual(row["accounting"]["logical_frame_requests"],row["budget"])

    def test_reference_versions_and_metrics(self):
        frames=quadratic_frames()
        bank=[ReferenceCandidate((0.,0.,0.), "historical",True)]
        ref=build_reference(frames,bank,immutable_input_id="a",extra_calls=4)
        check_reference(ref,"a")
        for p in ref["prefixes"].values():
            self.assertLessEqual(len(p["evaluated"]),5)
        met=ceiling_metrics(ref,{5: (np.array([.055,-.031,.1]),-1)},np.zeros(3),immutable_input_id="a")
        self.assertLess(met["5"]["G"],0)
        ref["prefixes"]["5"]["best"]["loss"]=17
        with self.assertRaises(ValueError):
            check_reference(ref,"a")
        trace=[dict(theta=np.zeros(3).tolist(),accounting={}) for _ in frames]
        result=calibration_times(trace,np.zeros(3),list(range(40)))
        self.assertEqual(result["thresholds"]["0.5"]["confirmation_index"],5)
        self.assertAlmostEqual(scene_paired_uncertainty(["s1","s2"],[2,3],[1,1])["estimate"],1.5)

    def test_adaptive_region_exact_fallback_and_integrated_controls(self):
        from phase_ii.line_b.exact import RAEE
        rng = np.random.default_rng(20261127)
        points = np.array([[.1,.2,10.],[.4,1.,6.]])
        intrinsic = np.array([[120.,0.,60.],[0.,120.,60.],[0.,0.,1.]])
        edges = rng.uniform(0,120,(120,2))
        raw, fixed, adaptive = RAEE(),RAEE(),RAEE()
        packets = [impl.prepare_frame(points,intrinsic,edges,(120,120),np.ones(2),[0,1])
                   for impl in (raw,fixed,adaptive)]
        ids = [str(i) for i in range(5)]
        original = evaluator_frames(raw,[packets[0]]*5,ids)
        standard = evaluator_frames(fixed,[packets[1]]*5,ids,fixed_strategies={"global":"tile","local":"fixed"})
        measured_costs = [dict(radius=.5,original=1.,strategies={"tile":(.1,.05)})]
        dynamic = evaluator_frames(adaptive,[packets[2]]*5,ids,adaptive_cost_table=measured_costs)
        result = integrated(original,standard,prefix=5,calls=16,selected_methods=("grid","schaul"),
                            tracker_factory=TrackerFixture,adaptive_frames=dynamic)
        self.assertTrue(result["parity"]["pass"])
        self.assertEqual(set(result["cells"]),{"baseline","b1_only","b2_only","b1_b2","bound_control","b12_integrated"})
        self.assertTrue(all(result["same_search_paths"].values()))
        work = result["cells"]["b12_integrated"]["accounting"]
        self.assertIn("tile", {row["strategy"] for row in work["region_preparations"]})
        self.assertLessEqual(work["logical_frame_requests"], 80)

    def test_candidate_sequence_accounting(self):
        frames=quadratic_frames()
        result=b12_candidate_parity(frames,frames,[(0,0,0),(.1,0,0)],5,atol=0,rtol=0)
        self.assertTrue(result["pass"])
        self.assertEqual(result["raee"]["accounting"]["logical_frame_requests"],10)
        self.assertTrue(preparation_break_even(4,3,2,5))
        self.assertFalse(preparation_break_even(4,2,3,5))


if __name__=="__main__":
    unittest.main()
