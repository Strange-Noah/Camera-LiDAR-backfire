"""Fixed feature-count normalization and exactly paired signed responses.

Arrays are feature-major; pair order is radius-major with all 13 directions
at each construction radius. Projection always enforces mass per frame.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

PREFIXES = (5, 10, 20, 40)
RADII = np.repeat(np.deg2rad([0.01, 0.1, 0.5]), 13)


def windows(name, length=40):
    if length != 40:
        raise ValueError("a protocol track has exactly 40 observations")
    if name in ("Tmix", "Tmulti"):
        prefix = [(0, end, (0.5 if name == "Tmix" else 1.0) / 4) for end in PREFIXES]
        if name == "Tmix":
            return [(i, i + 1, 0.5 / 40) for i in range(40)] + prefix
        return prefix
    if name not in ("T1", "T5", "T10", "T20", "T40"):
        raise ValueError(f"invalid supervision {name}")
    width = int(name[1:])
    return [(i, i + width, width / length) for i in range(0, length, width)]


def signed_to_ac(signed, radii):
    radii = np.asarray(radii, dtype=float)
    signed = np.asarray(signed, dtype=float)
    if signed.shape[-2:] != (len(radii), 2) or np.any(radii <= 0):
        raise ValueError("response pairs must have positive radians and shape (..., pairs, 2)")
    return (signed[..., 0] - signed[..., 1]) / (2 * radii), signed.sum(-1) / radii**2


def project(scores, counts):
    scores = np.asarray(scores, dtype=float)
    counts = np.asarray(counts, dtype=int)
    if len(counts) == 0 or min(counts) < 1 or counts.sum() != len(scores) or not np.isfinite(scores).all():
        raise ValueError("invalid frame scores or counts")
    result = []
    for frame in np.split(scores, np.cumsum(counts)[:-1]):
        frame = frame - frame.max()
        lower, upper = frame.min() - 4, frame.max()
        for _ in range(64):
            threshold = lower + (upper - lower) / 2
            if np.clip(frame - threshold, 0, 4).sum() > len(frame):
                lower = threshold
            else:
                upper = threshold
        result.append(np.clip(frame - (lower + upper) / 2, 0, 4))
    result = np.concatenate(result)
    validate_weights(result, counts, atol=1e-8)
    return result


def validate_weights(weights, counts, atol=2e-7):
    weights, counts = np.asarray(weights), np.asarray(counts, dtype=int)
    if (len(counts) == 0 or min(counts) < 1 or counts.sum() != len(weights)
            or weights.ndim != 1 or not np.isfinite(weights).all()
            or min(weights) < -atol or max(weights) > 4 + atol):
        raise ValueError("invalid per-feature weights")
    sums = np.add.reduceat(weights.astype(float), np.r_[0, np.cumsum(counts)[:-1]])
    if np.any(abs(sums - counts) > atol * counts):
        raise ValueError("weights do not satisfy the per-frame mass constraint")


@dataclass(frozen=True)
class Response:
    odd: np.ndarray
    even: np.ndarray
    counts: np.ndarray
    radii: np.ndarray
    scale_a: np.ndarray
    scale_c: np.ndarray
    gt_feature_loss: np.ndarray | None = None

    def __post_init__(self):
        pairs = len(self.radii)
        if (pairs < 1 or len(self.counts) < 1 or min(self.counts) < 1
                or self.odd.shape != self.even.shape
                or self.odd.shape != (sum(self.counts), pairs)
                or len(self.scale_a) != pairs or len(self.scale_c) != pairs):
            raise ValueError("response shape, frame counts or scale mismatch")
        if not all(np.isfinite(a).all() for a in (self.odd, self.even, self.radii, self.scale_a, self.scale_c)):
            raise ValueError("nonfinite response input")
        if min(self.radii) <= 0 or min(self.scale_a) <= 0 or min(self.scale_c) <= 0:
            raise ValueError("nonpositive radii or scales")

    def selection_tolerance(self, weights, begin, end, tolerance):
        if self.gt_feature_loss is None or not isinstance(tolerance, dict):
            return float(tolerance if not isinstance(tolerance, dict) else tolerance["absolute"])
        edges = np.r_[0, np.cumsum(self.counts)]
        rows = slice(edges[begin], edges[end])
        gt = self.gt_feature_loss[rows] @ weights[rows] / (edges[end]-edges[begin])
        return float(tolerance["absolute"] + tolerance["relative"] * abs(gt))

    def matrices(self, begin, end):
        """Return q and z matrices for one fixed window."""
        if not 0 <= begin < end <= len(self.counts):
            raise ValueError("invalid frame interval")
        edges = np.r_[0, np.cumsum(self.counts)]
        rows = slice(edges[begin], edges[end])
        count = edges[end] - edges[begin]
        a, c = self.odd[rows] / count, self.even[rows] / count
        q = np.concatenate([a / self.scale_a, c / self.scale_c], axis=1).T
        z = np.concatenate([(c + 2 * a / self.radii) / self.scale_c,
                            (c - 2 * a / self.radii) / self.scale_c], axis=1).T
        return rows, q, z

    def evaluate(self, weights, begin, end):
        rows, q, z = self.matrices(begin, end)
        return q @ weights[rows], z @ weights[rows]


def tensor_objective(kind, weights, teacher, response, schedule, multipliers=None, mu=1., tau=None, frozen_g0=None):
    """Differentiable objective and per-window Oracle constraint violations."""
    counts = torch.as_tensor(response.counts, dtype=torch.long, device=weights.device)
    odd = torch.as_tensor(response.odd, dtype=torch.float64, device=weights.device)
    even = torch.as_tensor(response.even, dtype=torch.float64, device=weights.device)
    scales = tuple(torch.as_tensor(x, dtype=torch.float64, device=weights.device)
                   for x in (response.radii, response.scale_a, response.scale_c))
    radii, sa, sc = scales
    if kind == "G0" and frozen_g0 is None:
        raise ValueError("G0 requires the frozen Conditional v1 model module")
    if kind == "C" and (mu <= 0 or multipliers is None or len(multipliers) != len(schedule)):
        raise ValueError("C requires one multiplier per window and positive mu")
    terms = torch.cat((odd, even), dim=1)
    sums = torch.segment_reduce(terms * weights[:, None], "sum", lengths=counts)
    teacher_sums = torch.segment_reduce(terms * teacher[:, None], "sum", lengths=counts)
    values, violations = [], []
    normalizer = torch.cat((sa, sc))
    for idx, (begin, end, factor) in enumerate(schedule):
        n = counts[begin:end].sum()
        result = sums[begin:end].sum(0) / n
        target = teacher_sums[begin:end].sum(0) / n
        if kind == "G0":
            if len(radii) != 39:
                raise ValueError("frozen G0 requires 3 radii by 13 directions")
            a, c = result.reshape(6, 13).split(3)
            components = frozen_g0.components(a, c, sa.reshape(3, 13)[:, 0], sc.reshape(3, 13)[:, 0])
            loss = components @ result.new_tensor([4, 1, 1])
        else:
            odd_w, even_w = result.chunk(2)
            odd_o, even_o = target.chunk(2)
            z = torch.cat(((even_w + 2 * odd_w / radii) / sc, (even_w - 2 * odd_w / radii) / sc))
            oracle_min = ((even_o - (2 * odd_o / radii).abs()) / sc).min()
            violation = oracle_min - z.min()
            violations.append(violation)
            if kind == "M":
                loss = -z.min() if tau is None else tau * (torch.logsumexp(-z / tau, 0) - math.log(z.numel()))
            elif kind in ("R", "C"):
                loss = ((result - target) / normalizer).square().mean()
                if kind == "C":
                    multiplier = multipliers[idx]
                    loss = loss + ((multiplier + mu * violation).clamp_min(0).square() - multiplier**2) / (2 * mu)
            else:
                raise ValueError(f"unknown loss {kind}")
        values.append(factor * loss)
    return torch.stack(values).sum(), torch.stack(violations) if violations else None
