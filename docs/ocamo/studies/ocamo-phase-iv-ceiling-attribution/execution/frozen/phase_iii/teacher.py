"""Certified single-frame teacher solvers and diagnostics."""
from itertools import combinations
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Domain:
    valid: np.ndarray
    floor: float = 0.

    def __post_init__(self):
        mask = np.asarray(self.valid, dtype=bool)
        if mask.ndim != 1 or not len(mask) or not 0 <= self.floor <= min(len(mask), 4 * mask.sum()):
            raise ValueError("infeasible feature domain")
        object.__setattr__(self, "valid", mask)

    @property
    def n(self):
        return len(self.valid)

    @classmethod
    def effective(cls, valid, beta):
        if not 0 <= beta <= 1:
            raise ValueError("beta must lie in [0,1]")
        return cls(valid, beta * min(len(valid), 4 * np.count_nonzero(valid)))

    def linear_max(self, score):
        score = np.asarray(score, dtype=np.float64)
        if score.shape != (self.n,) or not np.isfinite(score).all():
            raise ValueError("invalid linear objective")

        def fill(pool, mass):
            order = pool[np.argsort(-score[pool], kind="stable")]
            return order, np.clip(mass - 4 * np.arange(len(order)), 0, 4)

        out = np.zeros(self.n)
        order, values = fill(np.arange(self.n), self.n)
        out[order] = values
        if out[self.valid].sum() < self.floor:
            for group, total in ((self.valid, self.floor), (~self.valid, self.n - self.floor)):
                order, values = fill(np.flatnonzero(group), total)
                out[order] = values
        return out

    def residual(self, weight):
        return max(abs(weight.sum() - self.n), -min(weight), max(weight) - 4,
                   self.floor - weight[self.valid].sum(), 0.)


def max_margin(b, domain, tolerance=1e-7, seconds=None):
    """Use the full 78 × N matrix and an independently feasible dual support bound."""
    b = np.asarray(b, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != domain.n or not np.isfinite(b).all():
        raise ValueError("invalid response matrix")
    rows = np.column_stack((-b, np.ones(len(b))))
    rhs = np.zeros(len(b))
    if domain.floor:
        rows = np.vstack((rows, np.r_[-domain.valid.astype(float), 0.]))
        rhs = np.r_[rhs, -domain.floor]
    fit = linprog(np.r_[np.zeros(domain.n), -1.], A_ub=rows, b_ub=rhs,
                  A_eq=[np.r_[np.ones(domain.n), 0.]], b_eq=[domain.n],
                  bounds=[(0, 4)] * domain.n + [(None, None)], method="highs",
                  options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9,
                           **({"time_limit": float(seconds)} if seconds is not None else {})})
    if not fit.success:
        w = domain.linear_max(np.zeros(domain.n))
        return w, dict(status="UNVERIFIED", lower=float(min(b @ w)), upper=float(min(
            row @ domain.linear_max(row) for row in b)), solver=fit.message)
    w = fit.x[:-1]
    z = b @ w
    lam = np.maximum(0, -fit.ineqlin.marginals[:len(b)])
    lam /= lam.sum()
    gradient = b.T @ lam
    upper = float(gradient @ domain.linear_max(gradient))
    lower = float(min(z))
    gap = upper - lower
    mass_error = float(abs(w.sum() - domain.n))
    residual = float(domain.residual(w))
    normalized = max(mass_error / domain.n, residual / domain.n, float(max(0, fit.x[-1] - lower)))
    return w, dict(status="ACCEPTED" if residual <= tolerance and normalized <= tolerance and
                   abs(gap) <= tolerance else "GAP_OR_FEASIBILITY", lower=lower, upper=upper,
                   gap=gap, lambda_=lam.tolist(), signed_response=z.tolist(), raw_residual=residual,
                   raw_mass_residual=mass_error, normalized_residual=normalized,
                   active_rows=np.flatnonzero(z <= lower + tolerance).tolist(),
                   at_zero=np.flatnonzero(w <= 1e-6).tolist(),
                   at_cap=np.flatnonzero(w >= 4 - 1e-6).tolist(), solver=fit.message)


def binary(score):
    return Domain(np.zeros(len(score), dtype=bool)).linear_max(score)


def boundary_contribution(b, w, lam, tolerance):
    interior = (w > tolerance) & (w < 4 - tolerance)
    cap = w >= 4 - tolerance
    low = ~(interior | cap)
    contributions = b * w
    exact = contributions[:, interior].sum(axis=1)
    magnitude = np.abs(contributions)
    absolute = magnitude[:, interior].sum(axis=1)
    denominator = magnitude.sum(axis=1)
    remaining = contributions[:, ~interior].sum(axis=1)
    return dict(interior_count=int(interior.sum()), interior_mass=float(w[interior].sum()),
                interior_signed=exact.tolist(), interior_absolute=absolute.tolist(),
                interior_share=np.divide(absolute, denominator, out=np.zeros_like(absolute),
                                         where=denominator > 0).tolist(),
                interior_dual=float(np.asarray(lam) @ exact), cap_nominal=(4 * b[:, cap].sum(axis=1)).tolist(),
                cap_actual=contributions[:, cap].sum(axis=1).tolist(),
                zero_actual=contributions[:, low].sum(axis=1).tolist(),
                without_interior_margin=float(remaining.min()), without_interior_weak=int(remaining.argmin()))


def discretization_error(b, original, discrete):
    delta = b @ (discrete - original)
    margin = float(min(b @ original))
    gap = margin - float(min(b @ discrete))
    norm = float(np.linalg.norm(delta, ord=np.inf))
    if abs(gap) > norm + 1e-11:
        raise ArithmeticError("signed response bound failed")
    return dict(delta=delta.tolist(), margin_loss=gap, max_perturbation=norm,
                strict_positive_certificate=bool(norm < margin))


def bounded_exchange(b, weight, domain, lam, cap=20):
    weight = weight.copy()
    z = b @ weight
    for _ in range(cap):
        priority = (b[z.argmin()] + np.asarray(lam) @ b) / 2
        inside = np.flatnonzero(weight > 0)
        outside = np.flatnonzero(weight == 0)
        leave = inside[np.argsort(priority[inside], kind="stable")[:16]]
        enter = outside[np.argsort(-priority[outside], kind="stable")[:16]]
        trial = (float(z.min()), None)
        current = float(weight[domain.valid].sum())
        for i in leave:
            for j in enter:
                gw = weight[i]
                if current + gw * (int(domain.valid[j]) - int(domain.valid[i])) < domain.floor:
                    continue
                merit = float(np.min(z + gw * (b[:, j] - b[:, i])))
                if merit > trial[0] + 1e-12:
                    trial = (merit, (i, j))
        if trial[1] is None:
            break
        i, j = trial[1]
        weight[j], weight[i] = weight[i], 0.
        z = b @ weight
    return weight


def discrete_controls(b, weight, domain, lam, seeds=(20261127, 20261128, 20261129)):
    interior = (weight > 1e-6) & (weight < 4 - 1e-6)
    d3 = binary(weight + 5 * (weight >= 4 - 1e-6) - 5 * (weight <= 1e-6))
    result = {"D0": weight, "D1": np.where(interior, 0, weight), "D2": binary(weight), "D3": d3}
    starts = [w for w in (result["D2"], d3) if domain.residual(w) <= 1e-8]
    if starts:
        result["D4"] = bounded_exchange(b, max(starts, key=lambda w:min(b @ w)), domain, lam)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        score = rng.random(domain.n)
        result[f"D5-{seed}"] = binary(score)
        control = np.zeros(domain.n)
        template = result["D2"]
        for mask in (domain.valid, ~domain.valid):
            members = np.flatnonzero(mask)
            control[members] = rng.permutation(template[members])
        result[f"D6-{seed}"] = control
    return result


def mirror(b, domain, steps, step_size):
    log_dual = np.zeros(len(b))
    avg = np.zeros(domain.n)
    upper = np.inf
    best = None
    lower = -np.inf
    for i in range(1, steps + 1):
        dual = np.exp(log_dual - log_dual.max())
        dual /= dual.sum()
        score = b.T @ dual
        w = domain.linear_max(score)
        response = b @ w
        upper = min(upper, float(score @ w))
        avg += (w - avg) / i
        for candidate in (w, avg):
            value = float(min(b @ candidate))
            if value > lower:
                lower, best = value, candidate.copy()
        log_dual -= step_size * response
        log_dual -= log_dual.max()
    return best, dict(lower=lower, upper=upper, gap=upper - lower, steps=steps)


def binary_truth(b):
    n = b.shape[1]
    full, remainder = divmod(n, 4)
    best = None
    lower = -np.inf
    for selected in combinations(range(n), full):
        for extra in (set(range(n)).difference(selected) if remainder else (None,)):
            w = np.zeros(n)
            w[list(selected)] = 4
            if extra is not None:
                w[extra] = remainder
            value = float(min(b @ w))
            if value > lower:
                best, lower = w, value
    return best, lower


def response_teacher(p, b, target, domain, initial, gamma=None, cap=100, tolerance=1e-7):
    """Low-rank response QP via column generation; never form a feature Gram matrix."""
    from scipy.optimize import minimize

    if domain.residual(initial) > tolerance or (gamma is not None and min(b @ initial) < gamma - tolerance):
        raise ValueError("response QP requires a feasible initial point")
    columns = [initial]
    mixture = np.ones(1)
    best = initial.copy()
    upper = float(np.mean((p @ best - target) ** 2))
    lower = 0.
    for iteration in range(1, cap + 1):
        stacked = np.stack(columns)
        pm = p @ stacked.T
        bm = b @ stacked.T

        def f(alpha):
            return np.mean((pm @ alpha - target) ** 2)

        def g(alpha):
            return 2 * pm.T @ (pm @ alpha - target) / len(target)

        constraints = [{"type": "eq", "fun": lambda a: a.sum() - 1,
                        "jac": lambda a: np.ones(len(a))}]
        if gamma is not None:
            constraints.append({"type": "ineq", "fun": lambda a: bm @ a - gamma,
                                "jac": lambda a: bm})
        fit = minimize(f, mixture, jac=g, bounds=[(0, 1)] * len(mixture), constraints=constraints,
                       method="SLSQP", options={"ftol": 1e-12, "maxiter": 200})
        trial = np.maximum(0, fit.x)
        trial = trial / trial.sum() if trial.sum() else mixture
        prediction = pm @ trial
        value = float(f(trial))
        if value < upper and (gamma is None or min(bm @ trial) >= gamma - tolerance):
            upper, best = value, trial @ stacked
        multipliers = getattr(fit, "multipliers", None)
        dual = (np.maximum(0, multipliers[1:]) if multipliers is not None and gamma is not None
                else np.zeros(len(b)))
        slope = 2 * (prediction - target) / len(target)
        linear = p.T @ slope - b.T @ dual
        atom = domain.linear_max(-linear)
        bound = value - slope @ prediction + linear @ atom
        if gamma is not None:
            bound += gamma * dual.sum()
        lower = max(lower, float(bound))
        gap = upper - lower
        if abs(gap) <= tolerance or iteration == cap:
            return best, dict(lower=lower, upper=upper, gap=gap, iterations=iteration,
                              status="ACCEPTED" if abs(gap) <= tolerance else "ITERATION_CAP",
                              raw_residual=float(domain.residual(best)), solver=str(fit.message))
        columns.append(atom)
        mixture = np.r_[trial, 0.]
