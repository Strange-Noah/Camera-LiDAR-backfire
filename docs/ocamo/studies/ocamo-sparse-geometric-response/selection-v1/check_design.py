"""Design checks only. Synthetic SO(3) and score arrays, no sensor input or jobs.
Run: python check_design.py ../unified_iii/ABC-v1.1/config.json
"""
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def bank(step, cutoff, shift):
    k = np.array(list(itertools.product(range(-7, 8), repeat=3)), float)
    x = step*(k+shift)
    n = np.linalg.norm(x, axis=1)
    x = x[(n > 0) & (n <= cutoff)]
    q = R.from_rotvec(37*np.array([1., 2., 3.])/np.sqrt(14), degrees=True)
    return q.apply(x)

def generate(shift):
    return bank(.45, 1., shift), bank(1.10, 6., shift)

def scores(x):
    # One feature per row and one distinct rotation per column.
    x = np.asarray(x, float)
    check(x.ndim == 2 and x.shape[1] > 1 and np.isfinite(x).all()
          and (x >= 0).all(), "insufficient or invalid scores")
    s = x.sum(axis=1, keepdims=True)
    p = np.divide(x, s, out=np.zeros_like(x), where=s>0)
    top = np.sort(x, axis=1)[:, -2:]
    entropy = -(p*np.log(np.where(p>0, p, 1))).sum(axis=1)
    discr = np.clip(1-entropy/np.log(x.shape[1]), 0, 1)
    out = np.stack((np.std(x, axis=1), np.ptp(x, axis=1),
                    top[:, 1]-top[:, 0], discr), axis=1)
    out[np.ptp(x, axis=1) == 0] = 0.
    return out

def medoid(rot):
    # Earlier observation wins an exact tie. Squared angular distances are not used.
    return rot[int(np.argmin([(q.inv()*rot).magnitude().sum() for q in rot]))]

def rolling(x, width, previous_only):
    out = []
    for i in range(len(x)):
        end = i+1-int(previous_only)
        first = max(0, end-width)
        out.append(None if first==end else medoid(x[first:end]).as_matrix())
    return out

def f4_example():
    # Center displacement along x in radians. Mean loss Hessian I, slope -0.75*delta.
    delta = np.deg2rad(.01)
    vec = np.array([v for v in itertools.product([-1, 0, 1], repeat=3)
                    if v != (0, 0, 0) and next(i for i in v if i)>0], float)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    check(len(vec)==13, "synthetic directions")
    out = []
    for mult in (1, 10, 50):
        r = mult*delta
        def diff(x):
            return .5*np.sum(x*x, axis=1)-.75*delta*x[:, 0]
        plus, minus = diff(r*vec), diff(-r*vec)
        c = (plus+minus)/r**2
        a = (plus-minus)/(2*r)
        check(np.allclose(c, 1) and np.max(abs(a)) < delta, "physical constraints")
        actual = np.minimum(plus, minus)
        formula = c*r**2/2-abs(a)*r
        check(np.allclose(actual, formula, rtol=1e-12, atol=1e-18), "finite differences")
        lower = r**2/2-delta*r
        check(actual.min() >= lower-1e-16, "bound")
        out.append(dict(probe_deg=.01*mult, min_loss_change_over_delta2=round(float(actual.min()/delta**2), 9),
                        bound_over_delta2=round(float(lower/delta**2), 9)))
    check(out[0]["min_loss_change_over_delta2"] < 0 < out[1]["min_loss_change_over_delta2"],
          "minimum radius counterexample")
    return out

def check_response():
    # Changing labels on duplicated evidence leaves every score unchanged.
    x = np.array([[9., 3., 1.], [9., 3., 1.], [2., 4., 7.]])
    a = np.array([1., 1., 1.])
    b = np.array([1.75, .25, 1.])
    check(np.allclose(a@x, b@x), "identical features")
    # A near-tie can flip under a small weight perturbation.
    h = np.array([[1., 0.], [0., .9999]])
    c = np.array([1., 1.])
    d = np.array([.9999, 1.0001])
    check(np.argmax(c@h) != np.argmax(d@h), "near tie")
    margin = h[:, 0] - h[:, 1]
    check(abs((d-c)@margin - (d@margin-c@margin)) < 1e-14, "margin change")
    # A feature that selects a wrong peak can have exactly the same disagreement.
    feats = scores([[1., 0., 0.], [0., 1., 0.]])
    check(np.allclose(feats[0], feats[1]), "direction-free disagreement")
    # One labelled alternative per point. Neither a setting nor a result of F4.
    return dict(identical_evidence_same_scores=True, near_tie_flip=True,
                opposite_choices_same_disagreement=True)

def check_holdout():
    j = np.arange(16)
    z = (j+.5)/16
    phi = np.pi*(3-np.sqrt(5))*j
    s = np.sqrt(1-z*z)
    v = np.column_stack((s*np.cos(phi), s*np.sin(phi), z))
    check(np.allclose(np.linalg.norm(v, axis=1), 1), "unit directions")
    probes = np.vstack([v*r for r in (.005, .05, .25, 1.)])
    both = np.vstack((probes, -probes))
    check(len(both) == 128 and cKDTree(both).query(both, k=2)[0][:, 1].min() > 1e-8,
          "held probe duplicates")
    check(not np.isclose(np.linalg.norm(both, axis=1)[:, None], [.01, .1, .5]).any(),
          "construction radius")
    return len(both)

def check_design(path):
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    check(cfg["version"]=="ABC-v1.1", "source configuration")
    check([len(cfg[k]) for k in ("fit", "inner", "validation")] == [72, 12, 24], "counts")
    check(cfg["events"]==["original", "zero"]+
          [r+s+a for r in ("0.5", "5") for a in "xyz" for s in "+-"], "starts")
    cases = [(split, track, event) for split in ("inner", "validation")
             for track in cfg[split] for event in cfg["events"]]
    check(len(cases)==len(set(cases))==504, "logical keys")
    # IDs from different split namespaces are never treated as physical identities.
    d, h = generate(.5), generate(0)
    check([len(x) for x in (*d, *h)]==[56,672,32,690], "bank size")
    allvec = np.concatenate((*d, *h, np.zeros((1, 3))))
    gap = float(cKDTree(allvec).query(allvec, k=2)[0][:, 1].min())
    check(gap>1e-6, "cross-library duplicate")
    ref = R.from_rotvec([1.3, -2.1, .9], degrees=True)
    rot = R.from_rotvec(np.vstack(h), degrees=True)
    geom = {}
    for r in (.5, 5.):
        nearest = []
        for v in np.vstack((np.eye(3), -np.eye(3))):
            x0 = ref*R.from_rotvec(r*v, degrees=True)
            a = (ref.inv()*(x0*rot)).magnitude()
            b = (R.from_rotvec(-r*v, degrees=True).inv()*rot).magnitude()
            check(np.allclose(a, b, atol=1e-12, rtol=0), "right increments")
            nearest.append(float(np.degrees(a.min())))
        check(min(nearest)>1e-6 and max(nearest)<1, "unclipped controlled reference")
        geom[str(r)] = [round(y, 6) for y in nearest]
    test = scores([[0,0,0],[.9,.9,.9],[1,0,0],[1,1,0],[.001,0,0]])
    check(np.allclose(test[:2],0) and np.allclose(test[2,1:],1)
          and test[3,2]==0 and np.isclose(test[4,3],1), "weak and ambiguous features")
    a = R.from_rotvec([[.2,0,0],[-.4,.1,0],[.1,.1,.8],[0,.1,.4]], degrees=True)
    b = R.from_matrix(a.as_matrix())
    b[2:] = R.from_rotvec([[2,1,0],[5,-1,1]], degrees=True)
    for w in (1,3,5,10):
        for prev in (False,True):
            x,y = rolling(a,w,prev), rolling(b,w,prev)
            check((x[0] is None)==prev, "first frame")
            for i in range(int(prev),2+int(prev)):
                check(np.allclose(x[i],y[i]),"causality")
        check(np.allclose(rolling(a,1,False),a.as_matrix()), "width 1")
    starts = len(cases)
    return dict(scope="design-only, no sensor execution or timing",
                config_sha256=hashlib.sha256(raw).hexdigest(),
                inner_events=12*14, validation_events=24*14,
                states_per_arm=40*starts, physical_track_frames=36*40,
                candidates_before_bounds=dict(D_local=len(d[0]), D_wide=len(d[1]),
                    H_local=len(h[0]), H_wide=len(h[1]), incumbent=1),
                static_state_pose_pairs_including_incumbent=40*starts*len(allvec),
                minimum_intervector_gap_deg=round(gap,8),
                H_nearest_deg_unclipped_plus_xyz_then_minus_xyz=geom,
                quadratic_example=f4_example(), held_probes_per_center=check_holdout(),
                response_invariants=check_response(), checks="passed")

if __name__ == "__main__":
    print(json.dumps(check_design(sys.argv[1]),ensure_ascii=False,indent=2,allow_nan=False))
