"""Observable-only image derivatives in right camera-local rotation coordinates."""
import numpy as np
from scipy.spatial import cKDTree

XS_NAMES = ("nearest_x", "nearest_y", "moment1_x", "moment1_y", "moment2_xx", "moment2_xy", "moment2_yy",
            "image_gx", "image_gy", "image_hxx", "image_hxy", "image_hyy", "missing", "degenerate")
XJ_NAMES = tuple(f"J{a}{b}" for a in range(2) for b in range(3)) + tuple(f"g{i}" for i in range(3)) + ("H00", "H01", "H02", "H11", "H12", "H22")
XV_NAMES = ("depth", "left", "top", "right", "bottom", "edge_gap", "sensitivity", "rho_nn_local", "invalid")

def skew(vector):
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


GENERATORS = np.array([skew(axis) for axis in np.eye(3)])
SECOND = (GENERATORS[:, None] @ GENERATORS[None] + GENERATORS[None] @ GENERATORS[:, None]) / 2


def projection_derivatives(point, intrinsics):
    """Project Kp by the full homogeneous quotient, including skew."""
    k = np.asarray(intrinsics, dtype=float)
    p = np.asarray(point, dtype=float)
    h = k @ p
    if k.shape != (3, 3) or p.shape != (3,) or not np.isfinite(h).all() or h[2] <= 0:
        raise ValueError("invalid homogeneous camera projection")
    first = k @ skew(p)
    second = np.einsum("ki,abi->kab", k, SECOND @ p)
    uv = h[:2] / h[2]
    jac = (first[:2] - uv[:, None] * first[2]) / h[2]
    hess = (second[:2] - uv[:, None, None] * second[2]
            - jac[:, :, None] * first[2] - jac[:, None, :] * first[2, :, None]) / h[2]
    return uv, jac, hess


def physical_descriptors(observed, certificate=None, b1_certificates=False):
    required = {"points_camera", "intrinsics", "image_edges", "image_size"}
    if set(observed) != required:
        raise ValueError("observable input must contain only points_camera, intrinsics, image_edges and image_size")
    points = np.asarray(observed["points_camera"], dtype=float)
    k = np.asarray(observed["intrinsics"], dtype=float)
    edges = np.asarray(observed["image_edges"], dtype=float)
    width, height = observed["image_size"]
    if points.ndim != 2 or points.shape[1] != 3 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("invalid observable image or point shape")
    tree = cKDTree(edges)
    xs = np.full((len(points), len(XS_NAMES)), np.nan)
    xj = np.full((len(points), len(XJ_NAMES)), np.nan)
    xv = np.full((len(points), len(XV_NAMES) + (6 if certificate or b1_certificates else 0)), np.nan)
    xs[:, -2:] = 1.
    xv[:, 0] = points[:, 2]
    xv[:, 8] = 1.
    visibility = np.zeros(len(points), dtype=bool)
    for i, p in enumerate(points):
        if not np.isfinite(p).all() or p[2] <= 0:
            continue
        try:
            uv, jac, uhess = projection_derivatives(p, k)
        except ValueError:
            continue
        margins = np.array([uv[0], uv[1], width - uv[0], height - uv[1]])
        xv[i, 1:5] = margins
        if not (0 <= uv[0] < width and 0 <= uv[1] < height) or len(edges) < 10:
            continue
        visibility[i] = True
        dist, ids = tree.query(uv, k=11)
        residual = uv - edges[ids[:10]]
        kernel = np.exp(-np.sum(residual**2, axis=1) / 162.)
        moment1 = kernel @ residual
        moment2 = residual.T @ (kernel[:, None] * residual)
        gu = moment1 / 81.
        hu = (kernel.sum() * np.eye(2) - moment2 / 81.) / 81.
        g = jac.T @ gu
        h = jac.T @ hu @ jac + np.einsum("i,iab->ab", gu, uhess)
        xs[i] = np.r_[residual[0], moment1, moment2[np.triu_indices(2)], gu, hu[np.triu_indices(2)], 0, kernel.sum() <= np.finfo(float).tiny]
        xj[i] = np.r_[jac.ravel(), g, h[np.triu_indices(3)]]
        sensitivity = np.linalg.norm(jac, ord=2)
        gap = dist[10] - dist[9] if np.isfinite(dist[10]) else np.nan
        xv[i, 5:9] = [gap, sensitivity, gap / (2*sensitivity) if sensitivity > 0 else np.nan, 0]
        if certificate:
            xv[i, 9:] = np.asarray([certificate(p, k, uv, dist, margins, r) for r in np.deg2rad([.1, .5, 1.])]).ravel()
    if b1_certificates and np.all(np.isfinite(points)) and len(edges) >= 10 and np.array_equal(k[2],[0,0,1]):
        from ..line_b.exact import RAEE

        evaluator = RAEE()
        frame = evaluator.prepare_frame(points,k,edges,(width,height),np.ones(len(points)),np.arange(len(points)))
        for i,radius in enumerate(np.deg2rad([.1,.5,1.])):
            region = evaluator.prepare_region(frame,np.zeros(3),radius,strategy="fixed")
            xv[:,9+2*i] = region.visible
            xv[:,10+2*i] = False
            xv[list(region.stable),10+2*i] = region.visible[list(region.stable)]
    return {"XS": xs, "XJ": xj, "XV": xv, "visible": visibility}


def conservative_certificate(point, k, uv, distances, margins, radius):
    """Sufficient finite-ball visibility and NN stability under camera-right rotation."""
    eps = 128*np.finfo(float).eps
    travel = np.linalg.norm(point) * (2*np.sin(radius/2)+eps)
    denominator_low = (k @ point)[2] - np.linalg.norm(k[2]) * travel
    if point[2] <= travel or denominator_low <= 0:
        return False, False
    changes = np.linalg.norm(k[:2] - uv[:, None] * k[2], axis=1) * travel / denominator_low
    pad = eps*(1+np.linalg.norm(uv)+np.linalg.norm(changes))
    visible = min(margins[::2]) > changes[0]+pad and min(margins[1::2]) > changes[1]+pad
    stable = np.isfinite(distances[10]) and distances[10] - distances[9] > 2*np.linalg.norm(changes)+pad+eps*(1+distances[10])
    return bool(visible), bool(visible and stable)


class History:
    """Aggregate only frames at the identical linearization point.

    When the operating point changes, discard the old local derivatives.
    """
    def __init__(self, mode, dimension):
        if mode not in ("H5", "H10", "Hexp"):
            raise ValueError(mode)
        self.mode, self.dimension = mode, dimension
        self.reset()

    def reset(self):
        self.scene, self.anchor, self.time = None, None, -1
        self.records, self.decayed, self.mass = [], np.zeros(self.dimension), 0.

    def prior(self, scene, time, anchor):
        if scene != self.scene:
            self.reset()
            self.scene = scene
        if time <= self.time:
            raise ValueError("completed observations cannot be consumed again")
        if self.anchor is None or not np.array_equal(anchor, self.anchor):
            self.records, self.decayed, self.mass = [], np.zeros(self.dimension), 0.
            self.anchor = np.asarray(anchor).copy()
        if self.mode == "Hexp":
            return self.decayed / self.mass if self.mass else self.decayed.copy()
        return np.mean(self.records, axis=0) if self.records else np.zeros(self.dimension)

    def complete(self, scene, time, anchor, state):
        self.prior(scene, time, anchor)
        state = np.asarray(state, dtype=float)
        if state.shape != (self.dimension,) or not np.isfinite(state).all():
            raise ValueError("invalid observable history state")
        self.time = time
        if self.mode == "Hexp":
            self.decayed = .9 * self.decayed + state
            self.mass = .9 * self.mass + 1
        else:
            self.records = (self.records + [state.copy()])[-int(self.mode[1:]):]
