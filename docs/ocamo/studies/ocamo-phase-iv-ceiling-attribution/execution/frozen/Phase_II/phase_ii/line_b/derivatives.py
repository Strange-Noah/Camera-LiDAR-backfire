"""Right-local analytic response and its full native rotvec chain rule."""

from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
from scipy.spatial.transform import Rotation

from .exact import SIGMA, _project


def skew(v):
    x, y, z = np.asarray(v, float)
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


_GENERATORS = np.stack([skew(e) for e in np.eye(3)])
_SECOND = (_GENERATORS[:, None] @ _GENERATORS[None, :]
           + _GENERATORS[None, :] @ _GENERATORS[:, None]) / 2


@dataclass(frozen=True)
class Response:
    gradient: np.ndarray
    hessian: np.ndarray
    method: str


def feature_derivatives(points, intrinsic, edges):
    """Derivatives of the negative Gaussian sum, preserving fixed edge membership.

    points are the current visible camera points. edges is N by K by 2.
    """
    points, intrinsic, edges = map(np.asarray, (points, intrinsic, edges))
    pixels = _project(points, intrinsic)
    residuals = pixels[:, None] - edges
    sigma2 = SIGMA ** 2
    kernels = np.exp(-np.sum(residuals ** 2, axis=-1) / (2 * sigma2))
    gu = np.einsum("nk,nki->ni", kernels, residuals) / sigma2
    hu = (kernels.sum(axis=1)[:, None, None] * np.eye(2)
          - np.einsum("nk,nki,nkj->nij", kernels, residuals, residuals) / sigma2) / sigma2

    dp = -np.einsum("aij,nj->nia", _GENERATORS, points)
    ddp = np.einsum("abij,nj->niab", _SECOND, points)
    homogeneous = points @ intrinsic.T
    dq = np.einsum("ij,nja->nia", intrinsic, dp)
    ddq = np.einsum("ij,njab->niab", intrinsic, ddp)
    denominator = homogeneous[:, 2]
    jacobian = (dq[:, :2] - pixels[:, :, None] * dq[:, 2, None]) / denominator[:, None, None]
    uv_hessian = (
        ddq[:, :2] - pixels[:, :, None, None] * ddq[:, 2, None]
        - jacobian[:, :, :, None] * dq[:, 2, None, None, :]
        - jacobian[:, :, None, :] * dq[:, 2, None, :, None]
    ) / denominator[:, None, None, None]
    gradient = np.einsum("nia,ni->na", jacobian, gu)
    hessian = (np.einsum("nia,nij,njb->nab", jacobian, hu, jacobian)
               + np.einsum("ni,niab->nab", gu, uv_hessian))
    return jacobian, gradient, hessian


def right_derivatives(evaluator, frame, theta):
    """Evaluate frozen objective branches at theta and differentiate from the right."""
    visible, _, _, ids = evaluator.terms(frame, theta)
    start = perf_counter(), process_time()
    current = Rotation.from_rotvec(theta).inv().apply(frame.points[visible])
    evaluator.accounting.projected_features += len(current)
    evaluator.accounting.gaussian_terms += ids[visible].size
    _, feature_gradient, feature_hessian = feature_derivatives(
        current, frame.intrinsic, frame.tree.data[ids[visible]])
    weights = frame.weights[visible]
    gradient = np.einsum("n,na->a", weights, feature_gradient)
    hessian = np.einsum("n,nab->ab", weights, feature_hessian)
    evaluator._timing(start)
    return Response(gradient, hessian, "D-AN")


def native_response(theta, right):
    """Apply the native rotvec SO(3) first and second order chain rule.

    If R(theta+u)=R(theta) Exp(delta(u)), then delta'(0)=J_r(theta).
    Its symmetric second derivative is sym(D J_r); the commutator term
    in the differential of Log cancels upon symmetrizing the indices.
    """
    theta = np.asarray(theta, float)
    radius = np.linalg.norm(theta)
    K = skew(theta)
    K2 = K @ K
    if radius < 1e-2:
        r2 = radius ** 2
        a = .5 - r2 / 24 + r2 ** 2 / 720
        b = 1 / 6 - r2 / 120 + r2 ** 2 / 5040
        da = -1 / 12 + r2 / 180 - r2 ** 2 / 6720
        db = -1 / 60 + r2 / 1260 - r2 ** 2 / 60480
    else:
        sine, cosine = np.sin(radius), np.cos(radius)
        a = (1 - cosine) / radius ** 2
        b = (radius - sine) / radius ** 3
        da = (radius * sine - 2 * (1 - cosine)) / radius ** 4
        db = (radius * (1 - cosine) - 3 * (radius - sine)) / radius ** 5
    J = np.eye(3) - a * K + b * K2
    dJ = np.stack([
        -da * theta[i] * K - a * derivative + db * theta[i] * K2
        + b * (derivative @ K + K @ derivative)
        for i, derivative in enumerate(_GENERATORS)
    ], axis=1)
    second = (dJ + dJ.transpose(0, 2, 1)) / 2
    gradient = J.T @ right.gradient
    hessian = J.T @ right.hessian @ J + np.einsum("i,iab->ab", right.gradient, second)
    return Response(gradient, hessian, right.method)


def finite_difference(objective, theta, h=.001, full=False, right=False):
    """Seven objective calls in native rotvec, or full mixed diagnostics."""
    if h <= 0 or not np.isfinite(h):
        raise ValueError("Finite difference step must be positive and finite")
    theta = np.asarray(theta, float)
    origin = Rotation.from_rotvec(theta)
    def point(delta):
        return (origin * Rotation.from_rotvec(delta)).as_rotvec() if right else theta + delta
    offset = h * np.eye(3)
    center = objective(theta)
    plus = np.array([objective(point(x)) for x in offset])
    minus = np.array([objective(point(-x)) for x in offset])
    hessian = np.diag((plus - 2 * center + minus) / h ** 2)
    if full:
        for i in range(3):
            for j in range(i):
                a, b = offset[i], offset[j]
                hessian[i, j] = hessian[j, i] = (
                    objective(point(a + b)) - objective(point(a - b))
                    - objective(point(-a + b)) + objective(point(-a - b))) / (4 * h ** 2)
    gradient = (plus - minus) / (2 * h)
    if not np.isfinite(hessian).all() or not np.isfinite(gradient).all():
        raise FloatingPointError("Nonfinite finite-difference response")
    return Response(gradient, hessian, "D-FD")


def hybrid_right(evaluator, frame, theta, radius, approved_analytic=False, fd_step=.001):
    """Use analytic response only after externally frozen development approval and branch proof."""
    if approved_analytic:
        region = evaluator.prepare_region(frame, theta, radius, strategy="fixed")
        visible = np.flatnonzero(region.visible)
        if np.all(region.visible | region.invisible) and all(i in region.stable for i in visible):
            response = right_derivatives(evaluator, frame, theta)
            return Response(response.gradient, response.hessian, "D-Hybrid/AN")
    response = finite_difference(lambda v: evaluator.exact_evaluate(frame, v), theta,
                                 h=fd_step, full=True, right=True)
    return Response(response.gradient, response.hessian, "D-Hybrid/FD")
