"""Bounded search over native correction rotvec coordinates (all radians)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from time import perf_counter, process_time
import heapq
import math

import numpy as np
from scipy.optimize import Bounds, direct, minimize
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

LIMIT = float(np.deg2rad(18))
PREFIXES = (5, 10, 20, 40)
FIXED_CALLS = (8, 16, 32, 64, 128)
METHODS = {
    "B00": (None, "schaul"), "B01-P": (None, "powell"),
    "B01-Q": (None, "bobyqa"), "B02": (None, "trust"),
    "B03": ("grid", "schaul"), "B04": ("direct", "schaul"),
    "B05": ("bounded", "schaul"),
}


class BudgetStop(RuntimeError):
    pass


def theta3(value):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all() or np.max(abs(result)) > LIMIT:
        raise ValueError("candidate outside native ±18° rotvec cube")
    return result


@dataclass(frozen=True)
class Frame:
    """Normalized adapter: loss is a raw weighted frame sum, never per-feature."""
    id: str
    loss: object
    bound: object = None
    derivatives: object = None
    accounting: object = None
    activate_region: object = None


class Objective:
    """Owns append-only observations, exact per-frame cache, and global accounting."""

    def __init__(self, *, cpu_seconds=None, bound_frame_limit=0):
        if cpu_seconds is not None and (not math.isfinite(cpu_seconds) or cpu_seconds <= 0):
            raise ValueError("positive CPU limit required")
        self.frames = []
        self.cache = {}
        self.cpu_prior = self.wall_prior = 0.
        self.limit = 0
        self.bound_limit = bound_frame_limit
        self.cpu_seconds = cpu_seconds
        self.cpu_start = process_time()
        self.wall_start = perf_counter()
        self.counts = dict(logical_frame_requests=0, physical_frame_evaluations=0,
                           newly_processed_frames=0, reused_exact_results=0,
                           bound_evaluations=0, derivative_frame_evaluations=0)
        self.processed = set()
        self.receipts = []
        self.preparations = []

    def append(self, frame):
        if not isinstance(frame, Frame) or not isinstance(frame.id, str) or not frame.id or any(f.id == frame.id for f in self.frames):
            raise ValueError("expected a unique causal frame")
        self.frames.append(frame)

    def support(self, prefix, scope):
        if not isinstance(prefix, int) or not 1 <= prefix <= len(self.frames):
            raise ValueError("unobserved prefix")
        if scope == "current":
            return (prefix - 1,)
        if scope == "prefix":
            return tuple(range(prefix))
        raise ValueError("unknown objective scope")

    def cpu_guard(self):
        if self.cpu_seconds is not None and self.cpu_elapsed() >= self.cpu_seconds:
            raise BudgetStop("CPU limit reached")

    def query(self, theta, prefix, scope="prefix"):
        self.cpu_guard()
        theta = theta3(theta)
        support = self.support(prefix, scope)
        if self.counts["logical_frame_requests"] + len(support) > self.limit:
            raise BudgetStop("logical frame budget exhausted")
        self.counts["logical_frame_requests"] += len(support)
        point = tuple(map(float, theta))
        parts = []
        try:
            for index in support:
                key = index, point
                if key in self.cache:
                    self.counts["reused_exact_results"] += 1
                else:
                    self.cpu_guard()
                    self.counts["physical_frame_evaluations"] += 1
                    self.processed.add(index)
                    self.cache[key] = float(self.frames[index].loss(theta.copy()))
                    if not math.isfinite(self.cache[key]):
                        del self.cache[key]
                        raise FloatingPointError("nonfinite frozen objective")
                parts.append(self.cache[key])
        except Exception:
            self.receipts.append(dict(theta=list(point), prefix=prefix, scope=scope, status="failed"))
            raise
        value = math.fsum(parts) / len(parts)
        self.receipts.append(dict(theta=list(point), prefix=prefix, scope=scope, value=value, status="evaluated"))
        return value

    def prepare(self, center, radius, expected_calls, prefix, scope, stage):
        if expected_calls <= 0:
            return
        for i in self.support(prefix,scope):
            callback = self.frames[i].activate_region
            if callback is not None:
                self.cpu_guard()
                selected = callback(theta3(center), float(radius), int(expected_calls), stage)
                self.preparations.append(dict(frame=self.frames[i].id, radius=float(radius),
                                              expected_calls=int(expected_calls), stage=stage,
                                              strategy=selected))

    def bound(self, lo, hi, prefix, scope):
        self.cpu_guard()
        support = self.support(prefix, scope)
        if self.counts["bound_evaluations"] + len(support) > self.bound_limit:
            raise BudgetStop("region bound budget exhausted")
        center = (lo + hi) / 2
        radius = np.nextafter(np.linalg.norm((hi-lo)/2), np.inf)
        values = []
        for index in support:
            self.cpu_guard()
            frame = self.frames[index]
            if frame.bound is None:
                raise ValueError("certified frame bounds unavailable")
            self.counts["bound_evaluations"] += 1
            values.append(float(frame.bound(center.copy(), float(radius))))
        if any(math.isnan(value) or value == math.inf for value in values):
            raise FloatingPointError("invalid certified bound")
        return float(np.nextafter(math.fsum(values) / len(values), -np.inf))

    def right_model(self, theta, prefix, scope):
        self.cpu_guard()
        support = self.support(prefix, scope)
        # Derivative calculation has its own work counter and consumes logical budget.
        if self.counts["logical_frame_requests"] + len(support) > self.limit:
            raise BudgetStop("derivative logical budget exhausted")
        if any(self.frames[i].derivatives is None for i in support):
            raise ValueError("analytic model unavailable")
        self.counts["logical_frame_requests"] += len(support)
        gradient, hessian = [], []
        for i in support:
            self.counts["derivative_frame_evaluations"] += 1
            g, h = self.frames[i].derivatives(theta.copy())
            gradient.append(g)
            hessian.append(h)
        g = np.mean(gradient, axis=0)
        h = np.mean(hessian, axis=0)
        if g.shape != (3,) or h.shape != (3, 3) or not np.isfinite(g).all() or not np.isfinite(h).all():
            raise FloatingPointError("invalid analytic model")
        return g, (h + h.T) / 2

    def cpu_elapsed(self):
        return self.cpu_prior + process_time() - self.cpu_start

    def account(self):
        # Multiple frames can expose the very same evaluator-level accounting hook.
        callbacks = {f.accounting for f in self.frames if f.accounting is not None}
        return dict(self.counts, newly_processed_frames=len(self.processed),
                    cpu_seconds=self.cpu_elapsed(),
                    wall_seconds=self.wall_prior + perf_counter() - self.wall_start,
                    evaluator_accounting=[callback() for callback in callbacks],
                    region_preparations=self.preparations.copy())


def _point_key(point):
    return tuple(map(float, point))


def hierarchical_grid(score, initial, retained=3, explored=None):
    if retained not in (1, 3, 5):
        raise ValueError("grid retention must be 1, 3, or 5")
    seen = {_point_key(initial): score(initial)}
    width = LIMIT * 2 / 3
    indices = sorted(product(range(-1, 2), repeat=3),
                     key=lambda x: (sum(i != 0 for i in x), x))
    cells = []
    if explored is not None:
        # Keep coverage across observations. Geometry survives a prefix change,
        # but scores do not. New centers take precedence among otherwise fixed order.
        indices.sort(key=lambda q: _point_key(np.array(q)*width) in explored)
    for q in indices:
        center = np.array(q) * width
        key = _point_key(center)
        if key not in seen:
            seen[key] = score(center)
        if explored is not None:
            explored.add(key)
        cells.append((seen[key], key, width))
    while cells:
        winners = sorted(cells)[:retained]
        cells = []
        for _, point, parent_width in winners:
            child_width = parent_width / 3
            for q in indices:
                center = np.array(point) + np.array(q) * child_width
                key = _point_key(center)
                if key not in seen:
                    seen[key] = score(center)
                cells.append((seen[key], key, child_width))
        if all(width <= np.finfo(float).eps for _, _, width in cells):
            return


def bounded_search(objective, score, prefix, scope, incumbent, queue_state, tolerance=1e-10):
    """Maintain full coverage even if a budget ends partway through a split."""
    sequence = 0
    lo, hi = np.full(3, -LIMIT), np.full(3, LIMIT)
    heap = [(objective.bound(lo, hi, prefix, scope), sequence, lo, hi)]
    pruned = 0
    processed = 0
    certified = False
    try:
        while heap:
            lb, _, lo, hi = heap[0]
            if lb > incumbent() + tolerance:
                heapq.heappop(heap)
                pruned += 1
                continue
            if incumbent() - lb <= tolerance:
                certified = True
                break
            if hi.max() == lo.min() or np.max(hi-lo) < 1e-9:
                break
            middle = (lo + hi) / 2
            score(middle)
            axis = int(np.argmax(hi-lo))
            left_hi, right_lo = hi.copy(), lo.copy()
            left_hi[axis] = right_lo[axis] = middle[axis]
            children = []
            for low, high in [(lo, left_hi), (right_lo, hi)]:
                sequence += 1
                children.append((objective.bound(low, high, prefix, scope), sequence, low, high))
            heapq.heappop(heap)
            for child in children:
                heapq.heappush(heap, child)
            processed += 1
    finally:
        remaining = float(heap[0][0]) if heap and math.isfinite(heap[0][0]) else None
        queue_state.update(pruned_regions=pruned, completed_splits=processed,
                           unresolved_regions=len(heap), remaining_lower_bound=remaining,
                           incumbent=incumbent(), gap=None if remaining is None else max(0., incumbent()-remaining),
                           global_certificate=certified, certificate_absolute_tolerance=tolerance,
                           certificate_scope={"prefix":prefix,"objective":scope})


def _trust_step(gradient, hessian, radius):
    """Solve the symmetric trust subproblem, including the indefinite hard case."""
    eig, axes = np.linalg.eigh(hessian)
    grad = axes.T @ gradient
    if eig[0] > 0:
        newton = -grad/eig
        if np.linalg.norm(newton) <= radius:
            return axes @ newton
    minimum = max(0., -float(eig[0]))
    denominators = eig + minimum
    regular = denominators > np.finfo(float).eps * max(1., np.max(np.abs(eig)))
    preliminary = np.zeros(3)
    preliminary[regular] = -grad[regular] / denominators[regular]
    if not np.any(np.abs(grad[~regular]) > np.finfo(float).eps) and np.linalg.norm(preliminary) <= radius:
        if minimum > 0 and (~regular).any():
            preliminary[np.flatnonzero(~regular)[0]] = math.sqrt(max(0., radius**2 - preliminary @ preliminary))
        return axes @ preliminary
    low = minimum
    high = minimum + max(1., np.linalg.norm(grad)/radius)
    for _ in range(100):
        mid = (low + high) / 2
        if mid == low or mid == high:
            break
        vector = -grad / (eig + mid)
        if np.linalg.norm(vector) > radius:
            low = mid
        else:
            high = mid
    return axes @ (-grad / (eig + high))


def trust_region(objective, score, initial, prefix, scope, decisions):
    theta = initial.copy()
    value = score(theta)
    radius = float(np.deg2rad(1))
    for _ in range(128):
        g, h = objective.right_model(theta, prefix, scope)
        change = _trust_step(g, h, radius)
        predicted = float(-g @ change - .5 * change @ h @ change)
        candidate = (Rotation.from_rotvec(theta) * Rotation.from_rotvec(change)).as_rotvec()
        if predicted <= 0 or np.max(np.abs(candidate)) > LIMIT:
            decisions.append(dict(status="rejected", reason="infeasible_or_nonpositive_prediction"))
            radius /= 2
        else:
            trial = score(candidate)
            ratio = (value-trial)/predicted
            accepted = ratio >= .1 and trial < value
            decisions.append(dict(status="accepted" if accepted else "rejected", ratio=ratio, radius=radius,
                                  theta=candidate.tolist(), objective=trial))
            if accepted:
                theta, value = candidate, trial
            if ratio < .25:
                radius /= 2
            elif ratio > .75 and np.linalg.norm(change) >= .9 * radius:
                radius = min(2 * radius, float(np.deg2rad(5)))
            if ratio < 0:
                # The original objective rejected the model. Restart bounded Powell here.
                minimize(score, theta, method="Powell", bounds=Bounds([-LIMIT]*3, [LIMIT]*3))
                return theta
        if radius < 1e-9:
            return theta
    return theta


def scipy_powell(score, theta):
    return minimize(score, theta, method="Powell", bounds=Bounds([-LIMIT]*3, [LIMIT]*3))


def bobyqa(score, theta):
    try:
        import pybobyqa
    except ImportError as exc:
        raise RuntimeError("B01-Q requires Py-BOBYQA and cannot use Powell as a substitute") from exc
    return pybobyqa.solve(score, theta, bounds=(np.full(3, -LIMIT), np.full(3, LIMIT)),
                         npt=10, rhobeg=.05, rhoend=1e-6, maxfun=10_000,
                         do_logging=False)


def paper_tracker(initial):
    """Load the unchanged implementation on the pinned deployment checkout."""
    from ocamo.full_method.core import PaperTracker
    tracker = PaperTracker()
    tracker.theta = theta3(initial).copy()
    return tracker


def _tracker_step(tracker, score, decisions):
    from copy import deepcopy
    previous = deepcopy(vars(tracker))
    theta = theta3(tracker.theta)
    if np.any(np.abs(theta) + .001 > LIMIT):
        decisions.append(dict(status="rejected", reason="seven_point_stencil_outside_cube"))
        return theta.copy()
    try:
        update = tracker.update(score)
        accepted_theta = theta3(tracker.theta).copy()
    except BudgetStop:
        vars(tracker).clear()
        vars(tracker).update(previous)
        raise
    except ValueError:
        if np.max(np.abs(tracker.theta)) <= LIMIT:
            raise
        vars(tracker).clear()
        vars(tracker).update(previous)
        decisions.append(dict(status="rejected", reason="tracker_proposal_outside_cube"))
        return theta.copy()
    decisions.append(update)
    return accepted_theta


def run_search(objective, experiment, prefix, *, initial=(0., 0., 0.), scope="prefix",
               broad_fraction=.5, retained=3, tracker_factory=paper_tracker, methods=None,
               explored_centers=None):
    """Search an observed scope under the already assigned Objective budget."""
    initial = theta3(initial).copy()
    global_method, local_method = METHODS[experiment] if methods is None else methods
    if not 0 <= broad_fraction <= 1:
        raise ValueError("invalid global share")
    if global_method not in (None, "grid", "direct", "bounded"):
        raise ValueError("unknown global method")
    if local_method not in (None, "schaul", "powell", "bobyqa", "trust"):
        raise ValueError("unknown local method")
    decisions = []
    queue_state = {}
    rows = []
    best = initial.copy(), math.inf
    assignment = objective.limit
    unit = len(objective.support(prefix, scope))
    first = objective.counts["logical_frame_requests"]

    def score(point):
        nonlocal best
        value = objective.query(point, prefix, scope=scope)
        rows.append((list(map(float, point)), value))
        if value < best[1]:
            best = np.array(point).copy(), value
        return value

    termination = "completed"
    if global_method is not None:
        call_share = math.floor(((assignment-first)//unit)*broad_fraction)
        objective.limit = first + unit*call_share
        try:
            if call_share > 0:
                objective.prepare(np.zeros(3), np.nextafter(np.sqrt(3)*LIMIT,np.inf), call_share,
                                  prefix, scope, "global")
                if global_method == "grid":
                    hierarchical_grid(score, initial, retained, explored_centers)
                elif global_method == "direct":
                    try:
                        result = direct(score, [(-LIMIT, LIMIT)]*3, maxfun=call_share,
                                        maxiter=call_share, locally_biased=False)
                    except SystemError as exc:
                        # SciPy's C callback wraps a Python exception as SystemError.
                        if isinstance(exc.__cause__, BudgetStop):
                            raise exc.__cause__ from None
                        raise
                    queue_state["library_status"] = int(result.status)
                    queue_state["library_iterations"] = int(result.nit)
                else:
                    score(initial)
                    bounded_search(objective, score, prefix, scope, lambda: best[1], queue_state)
        except BudgetStop as exc:
            decisions.append(dict(stage="global", status="stopped", reason=str(exc)))
        finally:
            objective.limit = assignment

    theta = best[0]
    if local_method is not None:
        expected = (assignment-objective.counts["logical_frame_requests"])//unit
        if local_method == "schaul":
            radius = .04 if expected >= 77 else .002
        elif local_method == "trust":
            radius = float(np.deg2rad(5))
        else:
            radius = np.nextafter(np.sqrt(3)*LIMIT,np.inf)
        center = theta if local_method in ("schaul","trust") else np.zeros(3)
        try:
            objective.prepare(center, radius, expected, prefix, scope, "local")
        except BudgetStop as exc:
            termination = str(exc)
    if local_method == "schaul":
        tracker = tracker_factory(theta.copy())
        while objective.limit - objective.counts["logical_frame_requests"] >= 7*unit:
            try:
                theta = _tracker_step(tracker, score, decisions)
            except BudgetStop as exc:
                termination = str(exc)
                break
            if decisions[-1].get("reason") == "seven_point_stencil_outside_cube":
                break
    elif local_method is not None:
        try:
            if local_method == "trust":
                theta = trust_region(objective, score, theta, prefix, scope, decisions)
            elif local_method == "powell":
                result = scipy_powell(score, theta)
                termination = str(result.message)
            elif local_method == "bobyqa":
                result = bobyqa(score, theta)
                termination = str(result.msg)
        except BudgetStop as exc:
            termination = str(exc)
        if local_method == "trust":
            accepted = [step["theta"] for step in decisions if step.get("status") == "accepted"]
            if accepted:
                theta = theta3(accepted[-1])
        else:
            theta = best[0]
    return dict(experiment=experiment, scope=scope, prefix=prefix, theta=theta.tolist(),
                best_theta=best[0].tolist(), best_loss=None if not math.isfinite(best[1]) else best[1],
                decisions=decisions, candidates=rows, termination=termination, regions=queue_state,
                accounting=objective.account())


def fixed_prefix(frames, experiment, prefix, calls, initial=(0., 0., 0.), *,
                 bound_frame_limit=None, cpu_seconds=None, hard_call_ceiling=None, **options):
    if prefix not in PREFIXES or calls not in FIXED_CALLS or len(frames) < prefix:
        raise ValueError("choose frozen prefix and query limit")
    active_ceiling = calls
    if hard_call_ceiling is not None:
        if cpu_seconds is None or type(hard_call_ceiling) is not int or not calls <= hard_call_ceiling <= 512:
            raise ValueError("alternate call ceiling is only valid in bounded CPU-time mode")
        active_ceiling = hard_call_ceiling
    if bound_frame_limit is None:
        bound_frame_limit = (2*active_ceiling+1)*prefix
    obj = Objective(cpu_seconds=cpu_seconds, bound_frame_limit=bound_frame_limit)
    for frame in frames[:prefix]:
        obj.append(frame)
    obj.limit = prefix*active_ceiling
    result = run_search(obj, experiment, prefix, initial=initial, **options)
    result["limits"] = dict(logical_frame_requests=obj.limit,bound_frames=bound_frame_limit,
                            cpu_seconds=cpu_seconds)
    return result


class OnlineSearch:
    """Streaming runner. GT and offline banks never enter this API."""

    def __init__(self, experiment="B00", *, multiplier=1, initial=(0., 0., 0.),
                 scope="current", explore=10, retained=3, revisit=True,
                 tracker_factory=paper_tracker, bound_frame_limit=4000, cpu_seconds=None,
                 global_share=.5, switch="fixed", methods=None):
        if multiplier not in (.5, 1, 2, 4) or explore not in (5, 10, 20) or retained not in (1, 3, 5):
            raise ValueError("invalid frozen online configuration")
        if scope not in ("current", "prefix") or switch not in ("fixed", "certified"):
            raise ValueError("invalid support or switching rule")
        self.obj = Objective(cpu_seconds=cpu_seconds, bound_frame_limit=bound_frame_limit)
        self.experiment = experiment
        self.scope = scope
        self.multiplier = Fraction(multiplier)
        self.theta = theta3(initial).copy()
        self.explore = explore
        self.retained = retained
        self.revisit = revisit
        self.tracker_factory = tracker_factory
        self.global_share = global_share
        self.methods = tuple(methods) if methods is not None else METHODS[experiment]
        self.explored_centers = set()
        self.switch = switch
        self.tracker = None
        self.trace = []
        self.nominations = []
        self.switched = False

    def push(self, frame):
        if len(self.obj.frames) >= 40:
            raise ValueError("a track has at most 40 observations")
        self.obj.append(frame)
        t = len(self.obj.frames)
        self.obj.limit = int(7*self.multiplier*t)
        broad, local = self.methods
        broad_active = broad is not None and not self.switched and t <= self.explore
        if self.revisit and broad is not None and t > self.explore and t in (20, 40):
            broad_active = True
        row = dict(prefix=t, frame=frame.id, budget=self.obj.limit, decisions=[], status="waiting")
        try:
            if broad_active:
                # Score nominated candidates under the *current* support before carrying a winner forward.
                unit = len(self.obj.support(t, self.scope))
                candidates = list(self.nominations[:max(0, (self.obj.limit-self.obj.counts["logical_frame_requests"])//unit-1)])
                # Prior nominations are geometry only. Reusing their old values is forbidden.
                current_rows = [(self.obj.query(point, t, self.scope), list(point)) for point in candidates]
                if current_rows:
                    self.theta = np.array(min(current_rows)[1])
                result = run_search(self.obj, self.experiment, t, initial=self.theta, scope=self.scope,
                                    retained=self.retained, broad_fraction=self.global_share,
                                    tracker_factory=self.tracker_factory, methods=(broad, None),
                                    explored_centers=self.explored_centers)
                evaluated = [(loss, point) for point, loss in result["candidates"]] + current_rows
                if evaluated:
                    evaluated.sort()
                    self.theta = np.array(evaluated[0][1])
                    self.nominations = []
                    for _, point in evaluated:
                        if point not in self.nominations:
                            self.nominations.append(point)
                        if len(self.nominations) >= self.retained:
                            break
                    self.tracker = None
                    row["status"] = "exploring"
                if self.switch == "certified" and result["regions"].get("global_certificate"):
                    self.switched = True
                    row["certificate_scope"] = result["regions"]["certificate_scope"]
                row["search"] = result
            if local == "schaul" and (not broad_active or self.switched):
                unit = len(self.obj.support(t, self.scope))
                if self.obj.limit - self.obj.counts["logical_frame_requests"] >= 7*unit:
                    if self.tracker is None:
                        self.tracker = self.tracker_factory(self.theta.copy())
                    self.obj.prepare(self.theta, .002, 7, t, self.scope, "online_local")
                    self.theta = _tracker_step(self.tracker, lambda x: self.obj.query(x, t, self.scope), row["decisions"])
                    row["status"] = "local"
            elif local not in ("schaul",None) and not broad_active:
                result = run_search(self.obj, self.experiment, t, initial=self.theta, scope=self.scope,
                                    tracker_factory=self.tracker_factory, methods=(None, local))
                self.theta = np.array(result["theta"])
                row["search"], row["status"] = result, "local"
        except BudgetStop as exc:
            row["termination"] = str(exc)
        row.update(theta=self.theta.tolist(), accounting=self.obj.account())
        self.trace.append(row)
        return row

    def checkpoint(self, *, immutable_input_id):
        """JSON-compatible state; callers must checksum and atomically store this payload."""
        if not immutable_input_id:
            raise ValueError("immutable input ID required")
        tracker = None
        if self.tracker is not None:
            tracker = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                       for k, v in vars(self.tracker).items()}
        acc = self.obj.account()
        return dict(immutable_input_id=immutable_input_id,
                    configuration=dict(experiment=self.experiment, multiplier=float(self.multiplier),
                                       initial=self.theta.tolist(), scope=self.scope, explore=self.explore,
                                       retained=self.retained, revisit=self.revisit,
                                       bound_frame_limit=self.obj.bound_limit, cpu_seconds=self.obj.cpu_seconds,
                                       global_share=self.global_share, switch=self.switch, methods=self.methods),
                    frame_ids=[frame.id for frame in self.obj.frames],
                    counts=self.obj.counts.copy(), processed=sorted(self.obj.processed),
                    cache=[[i,list(point),loss] for (i,point),loss in self.obj.cache.items()],
                    trace=self.trace.copy(), nominations=self.nominations.copy(),
                    switched=self.switched,tracker=tracker,receipts=self.obj.receipts.copy(),
                    preparations=self.obj.preparations.copy(),
                    explored_centers=[list(point) for point in sorted(self.explored_centers)],
                    cpu_seconds=acc["cpu_seconds"], wall_seconds=acc["wall_seconds"])

    @classmethod
    def resume(cls, state, frames, *, immutable_input_id, tracker_factory=paper_tracker):
        if state["immutable_input_id"] != immutable_input_id or not immutable_input_id:
            raise ValueError("checkpoint input identity mismatch")
        frames = list(frames)
        if state["frame_ids"] != [f.id for f in frames]:
            raise ValueError("checkpoint requires precisely the already observed input sequence")
        obj = cls(**state["configuration"], tracker_factory=tracker_factory)
        for frame in frames:
            obj.obj.append(frame)
        obj.obj.limit = int(7*obj.multiplier*len(frames))
        if state["counts"]["logical_frame_requests"] > obj.obj.limit:
            raise ValueError("invalid checkpoint logical budget")
        obj.obj.counts.update(state["counts"])
        obj.obj.processed = set(state["processed"])
        obj.obj.cache.update({(i,tuple(theta3(point))):loss for i,point,loss in state["cache"]})
        obj.obj.cpu_prior, obj.obj.wall_prior = state["cpu_seconds"], state["wall_seconds"]
        obj.obj.receipts = state["receipts"].copy()
        obj.obj.preparations = state["preparations"].copy()
        obj.explored_centers = set(map(tuple,state["explored_centers"]))
        obj.trace = state["trace"].copy()
        obj.nominations = state["nominations"].copy()
        obj.switched = bool(state["switched"])
        if state["tracker"] is not None:
            obj.tracker = tracker_factory(obj.theta.copy())
            if set(vars(obj.tracker)) != set(state["tracker"]):
                raise ValueError("checkpoint tracker schema mismatch")
            for k,value in state["tracker"].items():
                if isinstance(getattr(obj.tracker,k), np.ndarray):
                    value = np.asarray(value,dtype=float)
                setattr(obj.tracker,k,value)
        return obj

    def finish(self):
        """Confirm final pose on F_T when the residual budget permits it."""
        if not self.trace:
            raise ValueError("online track is empty")
        try:
            value = self.obj.query(self.theta, len(self.obj.frames), "prefix")
        except BudgetStop as exc:
            return dict(status="unconfirmed", reason=str(exc), accounting=self.obj.account())
        return dict(status="confirmed", loss=value, accounting=self.obj.account())


def compare_prefix_rankings(objective, candidates, top_k=5):
    """Offline-only comparison of a fixed physical candidate set."""
    points = [theta3(point) for point in candidates]
    if not points or top_k <= 0:
        raise ValueError("nonempty candidate bank and positive top_k required")
    scores = {}
    for prefix in (1, *PREFIXES):
        scores[prefix] = [objective.query(point, prefix) for point in points]
    final = np.argsort(scores[40], kind="stable")
    report = {}
    for t, vals in scores.items():
        order = np.argsort(vals, kind="stable")
        coefficient = (float(spearmanr(vals, scores[40]).statistic)
                       if np.ptp(vals) and np.ptp(scores[40]) else math.nan)
        reversal = sum((vals[i]-vals[j])*(scores[40][i]-scores[40][j]) < 0
                       for i in range(len(points)) for j in range(i))
        report[t] = dict(spearman=coefficient if math.isfinite(coefficient) else None,
                         top_k_retention=len(set(order[:top_k]) & set(final[:top_k]))/min(top_k,len(points)),
                         final_winner_eliminated=int(final[0]) not in order[:top_k],
                         preference_reversals=reversal, current_incumbent=int(order[0]),
                         final_incumbent=int(final[0]),
                         drift_degrees=float(np.rad2deg((Rotation.from_rotvec(points[order[0]]).inv() *
                             Rotation.from_rotvec(points[final[0]])).magnitude())))
    return report
