"""Certified response-space column generation without a feature Gram matrix."""

import numpy as np
from scipy.optimize import linprog, minimize


def support(score, counts):
    weights = np.zeros_like(score)
    first = 0
    for n in counts:
        n = int(n)
        order = np.argsort(-score[first:first + n], kind="stable") + first
        whole, remainder = divmod(n, 4)
        weights[order[:whole]] = 4.
        if remainder:
            weights[order[whole]] = remainder
        first += n
    return weights


def max_margin(z, counts, iterations=100, tolerance=1e-7):
    weights = [np.ones(z.shape[1])]
    responses = [z @ weights[0]]
    upper = np.inf
    for iteration in range(1, iterations + 1):
        matrix = np.column_stack(responses)
        k = len(responses)
        master = linprog([0.] * k + [-1.], A_ub=np.column_stack((-matrix, np.ones(len(z)))),
                         b_ub=np.zeros(len(z)), A_eq=[[*([1.] * k), 0.]], b_eq=[1.],
                         bounds=[(0., None)] * k + [(None, None)], method="highs")
        if not master.success:
            raise RuntimeError(master.message)
        mix = np.maximum(master.x[:-1], 0.)
        mix /= mix.sum()
        lower = float(min(matrix @ mix))
        lam = np.maximum(-master.ineqlin.marginals, 0.)
        lam /= lam.sum()
        score = z.T @ lam
        atom = support(score, counts)
        upper = min(upper, float(score @ atom))
        gap = max(0., upper - lower)
        if gap <= tolerance or iteration == iterations:
            return mix @ np.stack(weights), dict(lower=lower, upper=upper, gap=gap, iterations=iteration,
                                                 status="ACCEPTED" if gap <= tolerance else "ITERATION_CAP")
        weights.append(atom)
        responses.append(z @ atom)


def constrained_response(p, z, counts, teacher, initial, gamma, iterations=100, tolerance=1e-7):
    target = p @ teacher
    weights = [initial, support(p.T @ (target - p @ initial), counts)]
    lower = 0.
    best = initial
    best_value = float(np.mean((p @ initial - target)**2) / 2.)
    if min(z @ initial) < gamma - tolerance:
        raise ValueError("initial point does not meet the certified margin")
    x0 = np.array([1., 0.])
    for iteration in range(1, iterations + 1):
        pw = p @ np.stack(weights).T
        zw = z @ np.stack(weights).T
        def objective(x):
            return np.mean((pw @ x - target)**2) / 2.
        def gradient(x):
            return pw.T @ (pw @ x - target) / len(target)
        constraints = [dict(type="eq", fun=lambda x:x.sum()-1., jac=lambda x:np.ones_like(x)),
                       dict(type="ineq", fun=lambda x:zw @ x-gamma, jac=lambda x:zw)]
        fit = minimize(objective, x0, jac=gradient, constraints=constraints,
                       bounds=[(0., 1.)] * len(weights), method="SLSQP",
                       options={"ftol":1e-12,"maxiter":200})
        mix = np.clip(fit.x, 0., 1.)
        mix = mix / mix.sum() if mix.sum() else x0
        if min(zw @ mix) >= gamma - tolerance and objective(mix) <= best_value:
            best = mix @ np.stack(weights)
            best_value = float(objective(mix))
        multipliers = getattr(fit, "multipliers", None)
        if multipliers is None:
            raise RuntimeError("SLSQP multiplier receipts require the frozen SciPy runtime")
        lam = np.maximum(multipliers[1:], 0.)
        at = pw @ mix
        slope = (at-target)/len(target)
        linear = p.T @ slope - z.T @ lam
        atom = support(-linear, counts)
        bound = objective(mix) - slope @ at + gamma * lam.sum() + linear @ atom
        lower = max(lower,float(bound))
        gap = max(0., best_value - lower)
        if gap <= tolerance or iteration == iterations:
            return best, dict(lower=lower, upper=best_value, gap=gap, iterations=iteration,
                              margin=float(min(z @ best)), master_message=str(fit.message),
                              status="ACCEPTED" if gap <= tolerance else "ITERATION_CAP")
        weights.append(atom)
        x0 = np.r_[mix, 0.]


def self_test():
    z = np.array([[1.,0.],[0.,1.]])
    w, receipt = max_margin(z,[2])
    np.testing.assert_allclose(w,[1.,1.],atol=1e-7)
    assert receipt["status"] == "ACCEPTED" and abs(receipt["upper"] - 1.) <= 1e-7
    w, receipt = constrained_response(np.eye(2),z,[2],np.array([2.,0.]),np.ones(2),.5)
    np.testing.assert_allclose(w,[1.5,.5],atol=1e-7)
    assert receipt["status"] == "ACCEPTED" and abs(receipt["upper"]-.125) <= 1e-7
