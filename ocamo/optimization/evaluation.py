"""Offline only. Reference candidates may have privileged provenance."""
from dataclasses import dataclass
from math import degrees

from ocamo.full_method.core import exp_rotation, rotation_error
from .objective import rotation_key


@dataclass(frozen=True)
class Candidate:
    theta: tuple
    provenance: str
    gt_assisted: bool = False


@dataclass(frozen=True)
class Reference:
    prefix: int
    candidate: Candidate
    loss: float


def empirical_reference(objective, prefix, candidates):
    """Select by numerical objective. A finite candidate bank gives an empirical reference."""
    return min(
        (Reference(prefix, candidate, objective.evaluate(candidate.theta, prefix))
         for candidate in candidates),
        key=lambda row: row.loss,
    )


def distance_degrees(a, b):
    return degrees(rotation_error(exp_rotation(rotation_key(a)).T @ exp_rotation(rotation_key(b))))


def two_curves(objective, reference, candidate, gt, budget):
    prefix = reference.prefix
    candidate_loss = objective.evaluate(candidate.theta, prefix)
    return dict(
        prefix=prefix, budget=budget,
        A_degrees=distance_degrees(candidate.theta, reference.candidate.theta),
        B_degrees=distance_degrees(reference.candidate.theta, gt),
        C_degrees=distance_degrees(candidate.theta, gt),
        G_loss=candidate_loss - reference.loss,
        candidate_loss=candidate_loss, reference_loss=reference.loss,
        candidate_provenance=candidate.provenance,
        candidate_gt_assisted=candidate.gt_assisted,
        reference_provenance=reference.candidate.provenance,
        reference_gt_assisted=reference.candidate.gt_assisted,
    )
