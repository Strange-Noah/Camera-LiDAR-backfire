"""Direct optimization with sparse frame mass constraints and solver diagnostics."""
import resource
import time

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

from .responses import project


def frame_sums(counts):
    ids = np.repeat(np.arange(len(counts)), counts)
    return sparse.csr_matrix((np.ones(len(ids)), (ids, np.arange(len(ids)))), shape=(len(counts), len(ids)))


def max_margin(z, counts, timeout_seconds):
    started = time.perf_counter()
    columns = z.shape[1]
    mass = frame_sums(counts)
    objective = np.r_[np.zeros(columns), -1.]
    a_ub = np.column_stack((-z, np.ones(len(z))))
    a_eq = sparse.hstack((mass, sparse.csr_matrix((len(counts), 1)))).tocsc()
    fit = linprog(objective, A_ub=a_ub, b_ub=np.zeros(len(z)), A_eq=a_eq,
                  b_eq=counts, bounds=[(0., 4.)] * columns + [(None, None)],
                  method="highs", options={"time_limit": timeout_seconds})
    if not fit.success:
        return None, {"status": "FAILED", "solver_message": fit.message, "seconds": time.perf_counter()-started}
    w, gamma = fit.x[:-1], float(fit.x[-1])
    primal = max(0., np.max(gamma - z @ w), np.max(abs(mass @ w - counts)), -w.min(), w.max()-4)
    inequality = fit.ineqlin.marginals
    lower, upper = fit.lower.marginals, fit.upper.marginals
    stationarity = objective - a_ub.T @ inequality - a_eq.T @ fit.eqlin.marginals - lower - upper
    dual = max(0., np.max(abs(stationarity)), inequality.max(), -lower.min(), upper.max())
    dual_objective = counts @ fit.eqlin.marginals + 4 * upper[:-1].sum()
    gap = float(abs(fit.fun - dual_objective))
    diagnostics = dict(status="ACCEPTED" if max(primal, dual, gap) <= 1e-7 else "REJECTED",
                       gamma=gamma, primal=float(primal), dual=float(dual), gap=gap,
                       seconds=time.perf_counter()-started, peak_rss_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return w, diagnostics


def constrained_response(q, z, teacher, counts, gamma, x0, max_iter, timeout_seconds=120.):
    """Convex QP in (w,d), where d=q(w-teacher). The Hessian is diagonal."""
    started = time.perf_counter()
    mass, pairs = frame_sums(counts), q.shape[0]
    n = len(teacher)
    identity = sparse.eye(pairs, format="csr")
    zeros = lambda rows: sparse.csr_matrix((rows, pairs))
    constraint = sparse.vstack((sparse.hstack((mass, zeros(len(counts)))),
                                sparse.hstack((sparse.csr_matrix(q), -identity)),
                                sparse.hstack((sparse.csr_matrix(z), zeros(len(z)))))).tocsr()
    target = q @ teacher
    lo = np.r_[counts, target, np.full(len(z), gamma)]
    hi = np.r_[counts, target, np.full(len(z), np.inf)]
    hess = sparse.diags(np.r_[np.zeros(n), np.full(pairs, 2/pairs)]).tocsr()

    def objective(v):
        return np.mean(v[n:]**2)

    def gradient(v):
        return hess @ v

    opt = minimize(objective, np.r_[x0, q @ x0 - target], jac=gradient, hess=lambda _: hess,
                   bounds=Bounds(np.r_[np.zeros(n), np.full(pairs, -np.inf)],
                                 np.r_[np.full(n, 4.), np.full(pairs, np.inf)]),
                   method="trust-constr", constraints=LinearConstraint(constraint, lo, hi),
                   callback=lambda _,state: state.execution_time >= timeout_seconds,
                   options={"maxiter": max_iter, "gtol": 1e-11, "initial_barrier_parameter": 1e-6,
                            "initial_barrier_tolerance": 1e-7, "sparse_jacobian": True,
                            "factorization_method": "AugmentedSystem"})
    w = opt.x[:n]
    residual = max(0., gamma - min(z @ w), np.max(abs(mass @ w - counts)), -w.min(), w.max()-4)
    # Minimize the Lagrangian over the original box and the unrestricted
    # response slack to obtain a lower bound even with imperfect stationarity.
    multipliers = np.array(opt.v[0], copy=True)
    multipliers[-len(z):] = np.minimum(multipliers[-len(z):], 0.)
    linear = constraint.T @ multipliers
    dual_lower_bound = (4. * np.minimum(linear[:n], 0.).sum()
                        - pairs/4. * np.dot(linear[n:], linear[n:]) - multipliers @ lo)
    feasible_objective = float(np.mean((q @ w - target)**2))
    dual_gap = feasible_objective - float(dual_lower_bound) if residual <= 1e-7 else None
    return w, dict(status="ACCEPTED" if opt.success and residual <= 1e-7 and opt.optimality <= 1e-7 else "REJECTED",
                   primal=float(residual), stationarity=float(opt.optimality), objective=float(opt.fun),
                   dual_lower_bound=float(dual_lower_bound), estimated_duality_gap=dual_gap,
                   iterations=int(opt.niter), solver_message=opt.message, seconds=time.perf_counter()-started, peak_rss_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def projected_descent(value_gradient, initial, counts, residual_tolerance, max_steps=200, attempts=20):
    """Armijo on the projected path, retaining all accepted iterates."""
    if not 0 < max_steps <= 200 or not 0 < attempts <= 20 or residual_tolerance <= 0:
        raise ValueError("invalid G0 budget or residual tolerance")
    weights = project(initial, counts)
    history = []
    for index in range(max_steps + 1):
        value, gradient = value_gradient(weights)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError("nonfinite G0 loss or derivative")
        residual = np.linalg.norm(project(weights - gradient, counts) - weights) / np.sqrt(len(weights))
        history.append(dict(step=index, objective=float(value), residual=float(residual)))
        if residual <= residual_tolerance:
            return weights, history, "residual"
        if index == max_steps:
            return weights, history, "step_budget"
        step = 1.
        for trial in range(1, attempts + 1):
            candidate = project(weights - step * gradient, counts)
            descent_slope = gradient @ (candidate - weights)
            candidate_value, _ = value_gradient(candidate)
            if descent_slope < 0 and candidate_value <= value + 1e-4 * descent_slope:
                history[-1].update(line_search_attempts=trial, accepted_step_size=step)
                weights = candidate
                break
            step *= .5
        else:
            history[-1]["line_search_attempts"] = attempts
            return weights, history, "line_search_budget"


def starts(teacher, model_weights, counts, seed):
    rng = np.random.default_rng(seed)
    return dict(uniform=np.ones_like(teacher), m2_g=model_weights, oracle=teacher,
                oracle_plus=project(teacher + rng.normal(0, .15, len(teacher)), counts),
                oracle_minus=project(teacher + rng.normal(0, .15, len(teacher)), counts),
                random_1=project(rng.normal(0, 1, len(teacher)), counts),
                random_2=project(rng.normal(0, 2, len(teacher)), counts))
