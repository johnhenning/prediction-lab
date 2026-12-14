"""Offline evaluation against held-out position or contact labels."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import dist, fsum, log, pi

from .contracts import Forecast, Observation, validate_sample


@dataclass(frozen=True, slots=True)
class Score:
    ade_m: float
    fde_m: float
    coverage95: float
    mean_nll: float


def evaluate(predictions: Sequence[Forecast], truth: Sequence[Observation]) -> Score:
    """One forecast window with exactly matching, ordered ground-truth targets."""
    if not predictions or len(truth) != len(predictions):
        raise ValueError("Require a complete set of truth labels")
    errors = []
    losses = []
    inside = 0
    previous = -1
    for p, (t, xy) in zip(predictions, truth, strict=True):
        validate_sample(t, xy)
        if t != p.target_ns or t <= previous or p.origin_ns != predictions[0].origin_ns:
            raise ValueError("Mismatched timestamps or mixed origins")
        previous = t
        d = dist(p.position, xy)
        errors.append(d)
        inside += int(d <= p.radius95_m)
        losses.append(log(2 * pi) + 2 * log(p.sigma_m) + 0.5 * (d / p.sigma_m) ** 2)
    n = len(errors)
    return Score(fsum(errors) / n, errors[-1], inside / n, fsum(losses) / n)


def brier_score(probabilities: Sequence[float], outcomes: Sequence[bool]) -> float:
    """Mean squared probability error against aligned binary contact labels."""
    if not probabilities or len(probabilities) != len(outcomes):
        raise ValueError("Require one outcome per probability")
    if any(type(y) is not bool for y in outcomes) or any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Expected probabilities and boolean outcomes")
    return fsum((p - y) ** 2 for p, y in zip(probabilities, outcomes, strict=True)) / len(outcomes)
