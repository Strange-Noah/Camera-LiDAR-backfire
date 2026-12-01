"""Frame responses and fixed-weight shared finite landscape scoring."""
from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation


def response_matrix(odd, even, radii, odd_scale, even_scale):
    """Input arrays are per-feature, unaveraged physical coefficients (N × J)."""
    odd, even, radii, odd_scale, even_scale = map(
        lambda value: np.asarray(value, dtype=np.float64), (odd, even, radii, odd_scale, even_scale)
    )
    if odd.ndim != 2 or not odd.shape[0] or odd.shape != even.shape:
        raise ValueError("unaligned frame responses")
    if any(vector.shape != (odd.shape[1],) or np.any(vector <= 0)
           for vector in (radii, odd_scale, even_scale)):
        raise ValueError("invalid frozen response scales")
    q = np.concatenate((odd / odd_scale, even / even_scale), axis=1)
    return q.T / len(q), signed_matrix(q, radii, odd_scale, even_scale)


def signed_matrix(feature_q, radii, odd_scale, even_scale):
    """Convert predicted feature q to B while dividing by the full frame size once."""
    odd, even = np.split(np.asarray(feature_q, dtype=np.float64), 2, axis=1)
    bias = (2 * np.asarray(odd_scale) / (np.asarray(radii) * np.asarray(even_scale))) * odd
    return np.concatenate((even + bias, even - bias), axis=1).T / len(even)


def signed_metrics(z, radii, even_scale, tolerance, features=1):
    signed = np.asarray(z) * np.tile(np.square(radii) * even_scale / 2, 2)
    correct = signed > tolerance
    wrong = signed < -tolerance
    return dict(frame_normalized_signed_loss_change=signed.tolist(), raw_signed_loss_change=(signed * features).tolist(),
                signed_response=np.asarray(z).tolist(),
                hard_minimum=float(min(z)), p05=float(np.quantile(z, .05)),
                correct=float(correct.mean()), wrong=float(wrong.mean()),
                unresolved=float((~correct & ~wrong).mean()),
                mean_abs_signed_loss=float(np.mean(np.abs(signed))),
                mean_positive_response=float(np.mean(signed[correct])) if correct.any() else None)


BOUND = np.deg2rad(18)
OFFSETS = np.array(list(product((-1, 0, 1), repeat=3)))


def right_probe(native, local):
    return (Rotation.from_rotvec(native) * Rotation.from_rotvec(local)).as_rotvec()


def rotation_error(one, other):
    return (Rotation.from_rotvec(one).inv() * Rotation.from_rotvec(other)).magnitude()


@dataclass
class Bank:
    weights: np.ndarray
    feature_terms: object
    block: int = 32
    candidates: list = field(default_factory=list, init=False)
    sources: list = field(default_factory=list, init=False)
    losses: list = field(default_factory=list, init=False)
    identities: dict = field(default_factory=dict, init=False)
    reuse: int = field(default=0, init=False)
    rejected: int = field(default=0, init=False)

    def add(self, candidates, source):
        pending = []
        for candidate in candidates:
            theta = np.asarray(candidate, dtype=np.float64)
            if theta.shape != (3,) or not np.isfinite(theta).all() or np.any(np.abs(theta) > BOUND + 1e-14):
                self.rejected += 1
                continue
            theta = np.clip(theta, -BOUND, BOUND)
            key = tuple(np.round(theta, 14))
            if key in self.identities:
                self.reuse += 1
                self.sources[self.identities[key]].add(source)
                continue
            self.identities[key] = len(self.candidates)
            self.candidates.append(theta)
            self.sources.append({source})
            pending.append(theta)
        for start in range(0, len(pending), self.block):
            # The physical evaluator is called exactly once per accepted candidate.
            terms = np.stack([self.feature_terms(x) for x in pending[start:start + self.block]])
            if terms.shape[1] != self.weights.shape[0] or not np.isfinite(terms).all():
                raise ValueError("nonfinite or misaligned candidate feature terms")
            self.losses.extend(np.asarray(terms, dtype=np.float64) @ self.weights)

    def refine(self, initial, gt, extra=()):
        if len(gt) != 3 or np.any(np.abs(gt) > BOUND):
            raise ValueError("ground truth outside frozen native domain")
        self.add(np.deg2rad(list(product((-18, -9, 0, 9, 18), repeat=3))), "coarse")
        self.add([initial], "initial")
        self.add([gt], "ground_truth")
        for label, candidates in extra:
            self.add(candidates, label)
        phases = []
        for scale in (4.5, 1.5, .5, .1, .02):
            x, loss = np.asarray(self.candidates), np.asarray(self.losses)
            centers = set()
            near = rotation_error(gt, x) <= np.deg2rad(1)
            for method in loss.T:
                order = np.argsort(method, kind="stable")
                first = order[0]
                centers.add(first)
                separated = rotation_error(x[first], x[order]) >= np.deg2rad(1)
                if separated.any():
                    centers.add(order[np.flatnonzero(separated)[0]])
                centers.add(order[np.flatnonzero(near[order])[0]])
            for center in sorted(centers):
                self.add(x[center] + OFFSETS * np.deg2rad(scale), f"refine-{scale:g}")
            new = np.asarray(self.losses)
            best = new.argmin(axis=0)
            phases.append(dict(degrees=scale, candidate_count=len(new), best_index=best.tolist(),
                               best_loss=new[best, np.arange(new.shape[1])].tolist()))
        return phases

    def metrics(self, gt, absolute, relative, uniform_column):
        x, loss = np.asarray(self.candidates), np.asarray(self.losses)
        err = np.rad2deg(rotation_error(gt, x))
        reference = loss[int(np.argmin(err))]
        if err.min() > 1e-10:
            raise ValueError("the score denominator requires the exact GT candidate")
        tol = absolute + relative * abs(reference[uniform_column])
        result = []
        for column, gt_loss in zip(loss.T, reference, strict=True):
            best = int(np.argmin(column))
            near = column[err <= .5].min()
            far = {str(e): float(column[err > e].min() - gt_loss) if np.any(err > e) else None
                   for e in (.5, 1, 2, 5)}
            result.append(dict(best_index=best, so3_deg=float(err[best]),
                               success={str(e): bool(err[best] <= e) for e in (.1, .5, 1, 2)},
                               far_minus_gt=far,
                               far_minus_near=float(column[err > .5].min() - near),
                               max_tie_error=float(max(err[column <= column[best] + tol])),
                               competitive_far=int(np.sum((err > .5) & (column <= near + tol)))))
        return result
