"""Region-adaptive exact evaluation of the frozen ten-edge Gaussian loss."""

from dataclasses import asdict, dataclass
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SIGMA = 9.0
K_NEIGHBORS = 10
ORACLE_WEIGHT_TOLERANCE = 2e-7
_EPS = 128 * np.finfo(float).eps


@dataclass
class Accounting:
    physical_frame_evaluations: int = 0
    bound_evaluations: int = 0
    projected_features: int = 0
    nearest_neighbor_queries: int = 0
    gaussian_terms: int = 0
    distance_candidates: int = 0
    cpu_time: float = 0.0
    wall_time: float = 0.0
    preparation_wall_time: float = 0.0


@dataclass(frozen=True)
class Frame:
    points: np.ndarray
    intrinsic: np.ndarray
    tree: cKDTree
    image_size: tuple[int, int]
    weights: np.ndarray
    feature_ids: np.ndarray
    norms: np.ndarray
    normals: np.ndarray
    tiny_negative_weight_count: int


@dataclass(frozen=True)
class Region:
    frame: Frame
    center: Rotation
    radius: float
    visible: np.ndarray
    invisible: np.ndarray
    eta: np.ndarray
    centers: np.ndarray
    candidates: dict
    stable: dict
    strategy: str


def rotvec_box_ball(lower, upper):
    """Cover a closed native rotvec box by the ball at its exponential midpoint."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.shape != (3,) or upper.shape != (3,) or not np.all(np.isfinite([lower, upper])) or np.any(lower > upper):
        raise ValueError("Expected finite componentwise rotvec bounds")
    center = (lower + upper) / 2
    radius = np.linalg.norm((upper - lower) / 2)
    return center, min(np.pi, radius + _EPS * (1 + radius))


def _project(points, intrinsic):
    homogeneous = points @ intrinsic.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = homogeneous[:, :2] / homogeneous[:, 2, None]
    return pixels


def _visible(points, pixels, image_size):
    width, height = image_size
    return ((points[:, 2] > 0) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))


class RAEE:
    """All angles are radians. No approximate tree queries or substitutions."""

    def __init__(self, candidate_limit=96, tile_size=16):
        if candidate_limit < K_NEIGHBORS or tile_size <= 0:
            raise ValueError("Invalid candidate cache limits")
        self.candidate_limit, self.tile_size = candidate_limit, tile_size
        self.accounting = Accounting()
        self._tiles = {}

    def evaluation_accounting(self):
        return asdict(self.accounting)

    @staticmethod
    def choose_strategy(radius, expected_queries, cost_table):
        """Choose minimum predicted total cost from measured costs at the closest scale."""
        if not cost_table:
            return "original"
        row = min(cost_table, key=lambda item: abs(item["radius"] - radius))
        baseline = expected_queries * row["original"]
        strategies = {name: prep + expected_queries * each
                      for name, (prep, each) in row["strategies"].items()}
        return min({"original": baseline, **strategies}, key={"original": baseline, **strategies}.get)

    def _timing(self, clock, preparation=False):
        wall = perf_counter() - clock[0]
        self.accounting.wall_time += wall
        self.accounting.cpu_time += process_time() - clock[1]
        if preparation:
            self.accounting.preparation_wall_time += wall

    def prepare_frame(self, points, intrinsic, edges, image_size, weights, feature_ids):
        start = perf_counter(), process_time()
        points, intrinsic, edges, weights = (np.array(v, dtype=float, copy=True) for v in (
            points, intrinsic, edges, weights))
        feature_ids = np.array(feature_ids, copy=True)
        if (points.ndim != 2 or points.shape[1] != 3 or intrinsic.shape != (3, 3)
                or edges.ndim != 2 or edges.shape[1] != 2 or len(edges) < K_NEIGHBORS
                or weights.shape != (len(points),) or feature_ids.shape != weights.shape
                or len(np.unique(feature_ids)) != len(points)
                or any(not np.all(np.isfinite(v)) for v in (points, intrinsic, edges, weights))):
            raise ValueError("Malformed frozen frame or feature/weight association")
        # Intrinsic matrices must have the accepted positive-depth denominator.
        if not np.array_equal(intrinsic[2], [0, 0, 1]):
            raise ValueError("Expected the accepted pinhole depth row [0, 0, 1]")
        if np.any(weights < -ORACLE_WEIGHT_TOLERANCE) or np.any(weights > 4 + ORACLE_WEIGHT_TOLERANCE):
            raise ValueError("Weights violate the frozen nonnegative cap")
        if abs(weights.sum() - len(weights)) > ORACLE_WEIGHT_TOLERANCE * max(1, len(weights)):
            raise ValueError("Weights violate the frozen fixed feature mass")
        negative = int(np.count_nonzero(weights < 0))
        # Preserve signed roundoff in exact loss. Bounds account for it by using
        # max(w,0) because a tiny negative weight contributes a nonnegative loss.
        width, height = image_size
        if not (np.isfinite(width) and np.isfinite(height) and width > 0 and height > 0):
            raise ValueError("Invalid camera image dimensions")
        x, y, z = intrinsic
        normals = np.stack([z, x, width * z - x, y, height * z - y])
        frame = Frame(points, intrinsic, cKDTree(edges, copy_data=True), (width, height), weights,
                      feature_ids, np.linalg.norm(points, axis=1), normals, negative)
        for array in (points, intrinsic, frame.tree.data, weights, feature_ids, frame.norms, normals):
            array.setflags(write=False)
        self._timing(start, preparation=True)
        return frame

    def prepare_region(self, frame, center_rotvec, radius, strategy="feature"):
        start = perf_counter(), process_time()
        if not np.isfinite(radius) or not 0 <= radius <= np.pi or strategy not in {"feature", "tile", "visibility", "fixed"}:
            raise ValueError("Invalid rotation region or preparation strategy")
        center_rotvec = np.asarray(center_rotvec, dtype=float)
        if center_rotvec.shape != (3,) or not np.all(np.isfinite(center_rotvec)):
            raise ValueError("Expected a finite region center")
        center = Rotation.from_rotvec(center_rotvec)
        camera = center.inv().apply(frame.points)
        self.accounting.projected_features += len(camera)
        b = 2 * frame.norms * np.sin(radius / 2) + _EPS * frame.norms
        values = camera @ frame.normals.T
        deviations = np.linalg.norm(frame.normals, axis=1) * b[:, None]
        numerical = _EPS * (np.abs(camera) @ np.abs(frame.normals).T + deviations + 1)
        lower, upper = values - deviations - numerical, values + deviations + numerical
        strict = np.array([True, False, True, False, True])
        visible = np.all(np.where(strict, lower > 0, lower >= 0), axis=1)
        invisible = np.any(np.where(strict, upper <= 0, upper < 0), axis=1)
        centers = _project(camera, frame.intrinsic)
        denominator = camera[:, 2]
        # Quotient: d(u_a) = (k_a - u_a k_z)·dp / (z_c+dp_z).
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            quotient_rows = frame.intrinsic[:2] - centers[:, :, None] * frame.intrinsic[2]
            eta = b * np.linalg.norm(quotient_rows, axis=(1, 2)) / (denominator - b)
            eta += _EPS * (1 + np.linalg.norm(centers, axis=1) + eta)
        eta[(denominator <= b) | ~np.isfinite(eta)] = np.inf
        candidates, stable = {}, {}
        if len(frame.tree.data) == K_NEIGHBORS and strategy in {"feature", "fixed"}:
            all_ids = np.arange(K_NEIGHBORS)
            stable = dict.fromkeys(np.flatnonzero(~invisible & np.isfinite(eta)), all_ids)
        if len(frame.tree.data) > K_NEIGHBORS and strategy in {"feature", "fixed"}:
            valid = np.flatnonzero(~invisible & np.isfinite(eta))
            distances, ids = frame.tree.query(centers[valid], k=K_NEIGHBORS + 1)
            self.accounting.nearest_neighbor_queries += len(valid)
            for i, d, neighbors in zip(valid, distances, ids):
                pad = _EPS * (1 + d[-1] + eta[i])
                if d[-1] - d[-2] > 2 * eta[i] + pad:
                    stable[int(i)] = neighbors[:K_NEIGHBORS]
                elif strategy == "feature":
                    query_radius = d[-2] + 2 * eta[i] + pad
                    count = frame.tree.query_ball_point(centers[i], query_radius, return_length=True)
                    self.accounting.nearest_neighbor_queries += 1
                    if count <= self.candidate_limit:
                        candidates[int(i)] = np.asarray(frame.tree.query_ball_point(centers[i], query_radius))
                        self.accounting.nearest_neighbor_queries += 1
        self._timing(start, preparation=True)
        return Region(frame, center, radius, visible, invisible, eta, centers, candidates, stable, strategy)

    def _tile(self, frame, pixel):
        # Identity by live frame object. Keep its tree as an identity guard.
        key = (id(frame), *np.floor(pixel / self.tile_size).astype(int))
        entry = self._tiles.get(key)
        if entry is not None and entry[0] is frame.tree:
            return entry[1]
        start = perf_counter()
        center = (np.array(key[1:]) + .5) * self.tile_size
        distance = frame.tree.query(center, k=K_NEIGHBORS)[0][-1]
        radius = distance + np.sqrt(2) * self.tile_size
        radius += _EPS * (1 + radius + np.linalg.norm(center))
        count = frame.tree.query_ball_point(center, radius, return_length=True)
        self.accounting.nearest_neighbor_queries += 2
        ids = None
        if count <= self.candidate_limit:
            ids = np.asarray(frame.tree.query_ball_point(center, radius))
            self.accounting.nearest_neighbor_queries += 1
        if len(self._tiles) >= 4096:
            self._tiles.clear()
        self._tiles[key] = (frame.tree, ids)
        self.accounting.preparation_wall_time += perf_counter() - start
        return ids

    def terms(self, frame, theta, region=None):
        """Return exact visibility, feature loss, distances, and edge IDs for audit."""
        start = perf_counter(), process_time()
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (3,) or not np.all(np.isfinite(theta)):
            raise ValueError("Expected a finite candidate rotvec")
        rotation = Rotation.from_rotvec(theta)
        if region is not None and (region.frame is not frame or (region.center.inv() * rotation).magnitude() > region.radius):
            raise ValueError("Candidate lies outside its certified region or has the wrong frame")
        self.accounting.physical_frame_evaluations += 1
        index = np.arange(len(frame.points)) if region is None else np.flatnonzero(~region.invisible)
        points = rotation.inv().apply(frame.points[index])
        self.accounting.projected_features += len(index)
        pixels = _project(points, frame.intrinsic)
        visible = np.ones(len(index), bool)
        uncertain = np.ones(len(index), bool) if region is None else ~region.visible[index]
        visible[uncertain] = _visible(points[uncertain], pixels[uncertain], frame.image_size)
        index, pixels = index[visible], pixels[visible]
        distances = np.full((len(frame.points), K_NEIGHBORS), np.inf)
        ids = np.full(distances.shape, -1, dtype=int)
        if region is None or region.strategy == "visibility":
            distances[index], ids[index] = frame.tree.query(pixels, k=K_NEIGHBORS)
            self.accounting.nearest_neighbor_queries += len(index)
        else:
            fixed_positions = np.array([i in region.stable for i in index], dtype=bool)
            if np.any(fixed_positions):
                fixed_indexes = index[fixed_positions]
                fixed_ids = np.stack([region.stable[i] for i in fixed_indexes])
                fixed_distances = np.linalg.norm(
                    frame.tree.data[fixed_ids] - pixels[fixed_positions, None], axis=-1)
                order = np.lexsort((fixed_ids, fixed_distances), axis=1)
                distances[fixed_indexes] = np.take_along_axis(fixed_distances, order, axis=1)
                ids[fixed_indexes] = np.take_along_axis(fixed_ids, order, axis=1)
                self.accounting.distance_candidates += fixed_ids.size
            fallback = []
            for pos in np.flatnonzero(~fixed_positions):
                i, pixel = index[pos], pixels[pos]
                local = region.candidates.get(i)
                if local is None and region.strategy == "tile":
                    local = self._tile(frame, pixel)
                if local is None:
                    fallback.append(pos)
                    continue
                d = np.linalg.norm(frame.tree.data[local] - pixel, axis=1)
                take = np.lexsort((local, d))[:K_NEIGHBORS]
                self.accounting.distance_candidates += len(local)
                distances[i], ids[i] = d[take], local[take]
            if fallback:
                distances[index[fallback]], ids[index[fallback]] = frame.tree.query(pixels[fallback], k=K_NEIGHBORS)
                self.accounting.nearest_neighbor_queries += len(fallback)
        mask = np.zeros(len(frame.points), bool)
        mask[index] = True
        loss = np.zeros(len(frame.points))
        loss[index] = -np.exp((-distances[index] ** 2) / (2 * SIGMA ** 2)).sum(axis=1)
        self.accounting.gaussian_terms += len(index) * K_NEIGHBORS
        self._timing(start)
        return mask, loss, distances, ids

    def exact_evaluate(self, frame, theta, region=None):
        _, loss, _, _ = self.terms(frame, theta, region)
        return float(np.sum(frame.weights * loss))

    def region_bound(self, frame, center, radius):
        region = self.prepare_region(frame, center, radius, strategy="visibility")
        start = perf_counter(), process_time()
        self.accounting.bound_evaluations += 1
        values = np.full(len(frame.points), -float(K_NEIGHBORS))
        values[region.invisible] = 0.0
        valid = ~region.invisible & np.isfinite(region.eta)
        distances = frame.tree.query(region.centers[valid], k=K_NEIGHBORS)[0]
        self.accounting.nearest_neighbor_queries += int(valid.sum())
        self.accounting.gaussian_terms += distances.size
        epsilon = _EPS * (1 + distances + region.eta[valid, None])
        min_distances = np.maximum(distances - region.eta[valid, None] - epsilon, 0.)
        values[valid] = -np.exp(-min_distances ** 2 / (2 * SIGMA ** 2)).sum(axis=1)
        result = float(np.sum(np.maximum(frame.weights, 0) * values))
        self._timing(start)
        return result - _EPS * (1 + abs(result) + K_NEIGHBORS * np.abs(frame.weights).sum())

    @staticmethod
    def estimate_preparation_cost(radius, strategy, cost_table):
        if strategy == "original":
            return 0.0
        if not cost_table:
            return None
        row = min(cost_table, key=lambda item: abs(item["radius"] - radius))
        return row["strategies"].get(strategy, (None, None))[0]
