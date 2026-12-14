"""Per-horizon planar collision probabilities, independent of observed outcomes."""

from collections.abc import Sequence
from math import cos, dist, erfc, exp, expm1, fsum, hypot, isfinite, pi, sin, sqrt

from .history import Forecast, Observation, _check_sample

# Use both halves of the vertical extent by symmetry. The sine substitution
# removes the square-root singularity at a disc edge. Precompute midpoint nodes.
_STEP = pi / 128
_NODES = tuple((sin((k + 0.5) * _STEP), cos((k + 0.5) * _STEP)) for k in range(64))
_ROOT2 = sqrt(2)


def collision_probability(distance_m: float, sigma_m: float, radius_m: float) -> float:
    """Probability of overlap for a Gaussian relative center with isotropic per-axis sigma."""
    if not all(isfinite(v) and v >= 0 for v in (distance_m, sigma_m, radius_m)):
        raise ValueError("Expected finite nonnegative distance, uncertainty and radius")
    if sigma_m == 0:
        return float(distance_m <= radius_m)
    r = radius_m / sigma_m
    if distance_m == 0:
        return -expm1(-0.5 * r * r)
    margin = (radius_m - distance_m) / sigma_m
    if abs(margin) >= 10:
        return float(margin > 0)
    d = distance_m / sigma_m
    if r < 1e-6:
        # Locally constant density avoids cancellation in tiny CDF differences.
        return 0.5 * r * r * exp(-0.5 * d * d)

    # Align the mean with x. Integrate the conditional normal mass between
    # the two circle intersections at each y, truncated at ten sigmas.
    limit = min(10.0, r)

    def slice_mass(s: float, c: float) -> float:
        y = limit * s
        if r <= 10:
            half_width = r * c
            upper = half_width - d
        else:
            # Rationalize r - sqrt(r² - y²) near a very large circle boundary.
            half_width = r * sqrt(1 - (y / r) ** 2)
            upper = margin - y * y / (r + half_width)
        mass = 0.5 * (erfc(-upper / _ROOT2) - erfc((d + half_width) / _ROOT2))
        return exp(-0.5 * y * y) * mass * c

    p = sqrt(2 / pi) * limit * _STEP * fsum(slice_mass(s, c) for s, c in _NODES)
    return min(1.0, max(0.0, p))


def trajectory_risk(
    modes: Sequence[tuple[float, Sequence[Forecast]]],
    ego: Sequence[Observation],
    radius_m: float,
    *,
    ego_sigma_m: float = 0.0,
) -> tuple[float, ...]:
    """Mix aligned future trajectories of one object, assuming independent ego noise."""
    if not ego or not modes or not isfinite(ego_sigma_m) or ego_sigma_m < 0:
        raise ValueError("Need ego samples, forecast modes and valid ego uncertainty")
    if any(not isfinite(w) or w < 0 or len(path) != len(ego) for w, path in modes):
        raise ValueError("Invalid weight or incomplete trajectory")
    scale = max(w for w, _ in modes)
    if scale == 0:
        raise ValueError("Need positive total mode weight")
    total = fsum(w / scale for w, _ in modes)
    origin = modes[0][1][0].origin_ns
    previous = origin
    risks = []
    for i, (target, xy) in enumerate(ego):
        _check_sample(target, xy)
        if target <= previous:
            raise ValueError("Ego targets must increase after forecast origin")
        previous = target
        terms = []
        for w, path in modes:
            p = path[i]
            if p.origin_ns != origin or p.target_ns != target:
                raise ValueError("Mismatched timestamps or mixed origins")
            sigma = hypot(p.sigma_m, ego_sigma_m)
            terms.append((w / scale) * collision_probability(dist(p.position, xy), sigma, radius_m))
        risks.append(fsum(terms) / total)
    return tuple(risks)


def brier_score(probabilities: Sequence[float], outcomes: Sequence[bool]) -> float:
    """Mean squared probability error against aligned binary contact labels."""
    if not probabilities or len(probabilities) != len(outcomes):
        raise ValueError("Require one outcome per probability")
    if any(type(y) is not bool for y in outcomes) or any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Expected probabilities and boolean outcomes")
    return fsum((p - y) ** 2 for p, y in zip(probabilities, outcomes, strict=True)) / len(outcomes)
