"""Native camera-local rotation vectors in radians; unnormalized frame losses."""
from dataclasses import dataclass
from math import fsum, isfinite
from types import MappingProxyType

import numpy as np

from ocamo.full_method.core import camera_points, loss, project


def rotation_key(theta):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (3,) or not np.isfinite(theta).all():
        raise ValueError("Expected a finite native rotation vector of length three")
    return tuple(theta)


@dataclass(frozen=True)
class FeatureWeights:
    kind: str
    ids: tuple
    values: tuple

    def __post_init__(self):
        ids, values = tuple(self.ids), tuple(float(v) for v in self.values)
        if self.kind not in {"oracle_delta_0.01deg", "conditional"}:
            raise ValueError("Unknown weighting source")
        if len(ids) != len(set(ids)) or len(ids) != len(values):
            raise ValueError("Weights need one value per unique feature ID")
        if any(not isfinite(x) or x < -2e-7 or x > 4 + 2e-7 for x in values):
            raise ValueError("Weight outside the frozen projected domain")
        if not values or abs(fsum(values) / len(values) - 1) > 2e-7:
            raise ValueError("Frozen feature weights must have unit mean")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "values", values)


class FrameObjective:
    """An observation's raw geometry and fixed weights, with no GT fields."""

    def __init__(self, *, token, timestamp, coordinate_frame, ids, corners, tree,
                 camera_to_lidar, intrinsics, shape, weights=None, archived_responses=None):
        ids = tuple(ids)
        if len(ids) != len(set(ids)) or len(ids) != len(corners):
            raise ValueError("Each point needs a unique, stable feature ID")
        if weights is not None and weights.ids != ids:
            raise ValueError("Weights must be bound to the feature IDs in input order")
        self.token = token
        self.timestamp = timestamp
        self.coordinate_frame = coordinate_frame
        self.ids = ids
        self.kind = "original" if weights is None else weights.kind
        self._weights = weights
        self._tree = tree
        self._geometry = tuple(np.array(value, copy=True) for value in (
            corners, camera_to_lidar, intrinsics))
        for value in self._geometry:
            value.setflags(write=False)
        self._shape = tuple(shape)
        archive = {}
        for theta, (feature_ids, terms) in (archived_responses or {}).items():
            terms = tuple(float(x) for x in terms)
            if tuple(feature_ids) != ids or len(terms) != len(ids) or not all(map(isfinite, terms)):
                raise ValueError("Archived terms must align with this observation's features")
            archive[rotation_key(theta)] = terms
        self._archive = MappingProxyType(archive)

    def value(self, theta):
        """Return loss and whether a physical kernel evaluation was needed."""
        key = rotation_key(theta)
        terms = self._archive.get(key)
        if terms is not None:
            return self._reduce(terms), False
        if self._weights is None:
            return loss(self._tree, *self._geometry, self._shape, key), True
        points, transform, intrinsics = self._geometry
        height, width = self._shape[:2]
        uv, visible = project(camera_points(points, transform, key), intrinsics, width, height)
        distances, _ = self._tree.query(uv[visible], k=10)
        terms = np.zeros(len(points))
        # Same k=10 and 9 px Gaussian as full_method.core.loss.
        terms[visible] = -np.exp(-distances**2 / (2 * 9**2)).sum(axis=1)
        return self._reduce(terms), True

    def _reduce(self, terms):
        return float(np.sum(terms) if self._weights is None else np.dot(terms, self._weights.values))


class PrefixObjective:
    """Ceiling Study PrefixLoss adapted for online append and request accounting."""

    def __init__(self):
        self._frames = []
        self._tokens = set()
        self._values = {}
        self._sums = {}
        self.current_calls = self.prefix_calls = self.logical_frames = 0
        self.physical_frames = self.archive_hits = self.cache_hits = 0

    @property
    def size(self):
        return len(self._frames)

    def append(self, frame):
        if frame.token in self._tokens:
            raise ValueError("Observation token is already present")
        if self._frames:
            previous = self._frames[-1]
            if (frame.timestamp <= previous.timestamp or frame.kind != previous.kind
                    or frame.coordinate_frame != previous.coordinate_frame):
                raise ValueError("Observations must share a rotation frame and objective in timestamp order")
        self._tokens.add(frame.token)
        self._frames.append(frame)

    def _frame(self, key, i):
        cache = self._values.setdefault(key, {})
        if i in cache:
            self.cache_hits += 1
            return cache[i]
        result, physical = self._frames[i].value(key)
        if not isfinite(result):
            raise FloatingPointError("Nonfinite observation objective")
        self.physical_frames += physical
        self.archive_hits += not physical
        cache[i] = result
        return result

    def current(self, theta):
        if not self.size:
            raise ValueError("No observation")
        key = rotation_key(theta)
        self.current_calls += 1
        self.logical_frames += 1
        return self._frame(key, self.size - 1)

    def evaluate(self, theta, prefix=None):
        prefix = self.size if prefix is None else prefix
        if not isinstance(prefix, int) or not 1 <= prefix <= self.size:
            raise ValueError("Prefix must be within the observed chronology")
        key = rotation_key(theta)
        self.prefix_calls += 1
        self.logical_frames += prefix
        sums = self._sums.setdefault(key, {})
        if prefix not in sums:
            sums[prefix] = fsum(self._frame(key, i) for i in range(prefix)) / prefix
        else:
            self.cache_hits += prefix
        return sums[prefix]
