"""Causal motion baselines in a fixed planar frame."""

from collections.abc import Iterable
from math import exp, fsum, hypot, isfinite, log, sqrt

from .contracts import NS_PER_SECOND, Forecast, validate_sample
from .contracts import Observation as Observation
from .contracts import Point as Point
from .metrics import Score as Score
from .metrics import evaluate as evaluate


def forecast(
    position: tuple[float, float], velocity: tuple[float, float], seconds: float
) -> tuple[float, float]:
    x, y = position
    vx, vy = velocity
    if seconds < 0 or not all(map(isfinite, (x, y, vx, vy, seconds))):
        raise ValueError("Invalid forecast")
    return x + vx * seconds, y + vy * seconds


def predict(
    history: Iterable[Observation],
    horizons_s: Iterable[float] = (0.5, 1.0, 2.0),
    *,
    adaptive: bool = True,
    position_sigma_m: float = 0.05,
    acceleration_sigma_mps2: float = 1.5,
    maneuver_sigma_mps2: float = 0.5,
) -> tuple[Forecast, ...]:
    """Fit linear and regularized quadratic motion on one track.

    Supply a recent window of detections. The last one defines the time origin.
    Adaptive mode uses equal prior odds. Disable it for a regularized quadratic.
    Zero acceleration noise selects a least-squares constant velocity model.
    """
    points = tuple(history)
    if len(points) < 2:
        raise ValueError("Need at least two detections")
    previous = -1
    for t, xy in points:
        validate_sample(t, xy)
        if t <= previous:
            raise ValueError("Observations must be strictly ordered")
        previous = t
    if (
        not all(map(isfinite, (position_sigma_m, acceleration_sigma_mps2, maneuver_sigma_mps2)))
        or position_sigma_m <= 0
        or acceleration_sigma_mps2 < 0
        or maneuver_sigma_mps2 < 0
    ):
        raise ValueError("Invalid motion or measurement noise")
    n = len(points)
    origin = points[-1][0]
    # Subtract integer timestamps before converting to preserve sub-ms differences.
    times = [(t - origin) / NS_PER_SECOND for t, _ in points]
    mean = fsum(times) / n
    z = [t - mean for t in times]
    energy = fsum(v * v for v in z)
    # Remove the projections of t²/2 on offset and velocity. Orthogonal
    # columns allow independent scalar fits with a prior on acceleration only.
    offset = energy / (2 * n)
    tilt = fsum(v * v * v for v in z) / (2 * energy)

    def curvature(v: float) -> float:
        return v * v / 2 - offset - tilt * v

    residual = [curvature(v) for v in z]
    norm = (
        hypot(*residual, position_sigma_m / acceleration_sigma_mps2)
        if acceleration_sigma_mps2
        else float("inf")
    )
    if norm == 0 or (acceleration_sigma_mps2 and not isfinite(norm)):
        raise ValueError("Ill-conditioned noise parameters")

    def fit(axis: int) -> tuple[float, float, float]:
        ref = points[-1][1][axis]
        delta = [xy[axis] - ref for _, xy in points]
        center = ref + fsum(delta) / n
        velocity = fsum(x * v for x, v in zip(delta, z, strict=True)) / energy
        acceleration = fsum(x * (v / norm) for x, v in zip(delta, residual, strict=True)) / norm
        return center, velocity, acceleration

    x, vx, ax = fit(0)
    y, vy, ay = fit(1)
    weight = 1.0
    if adaptive and acceleration_sigma_mps2:
        # Integrating each acceleration coefficient out of the Gaussian fit
        # gives one log Bayes factor for the two axes jointly. The models
        # have equal prior odds. Bound the exponent for extreme evidence.
        signal = hypot(ax, ay) * norm / position_sigma_m
        penalty = 2 * (log(norm) + log(acceleration_sigma_mps2) - log(position_sigma_m))
        evidence = 0.5 * signal * signal - penalty
        odds = exp(-abs(evidence))
        weight = (1.0 if evidence >= 0 else odds) / (1 + odds)
    forecasts = []
    last = 0
    for horizon in horizons_s:
        if not isfinite(horizon) or not 0 < horizon < 2**63 / NS_PER_SECOND:
            raise ValueError("Invalid horizon")
        dt = round(horizon * NS_PER_SECOND)
        if dt <= last:
            raise ValueError("Expected strictly increasing positive nanosecond horizons")
        last = dt
        h = dt / NS_PER_SECOND
        u = h - mean
        q = curvature(u)
        pos = (x + vx * u + weight * ax * q, y + vy * u + weight * ay * q)
        # Match half the covariance trace for an isotropic Gaussian summary,
        # retaining the between-model disagreement as well as fit variance.
        sigma = hypot(
            position_sigma_m * sqrt(1 / n + u * u / energy),
            sqrt(weight) * position_sigma_m * q / norm,
            sqrt(weight * (1 - weight) / 2) * q * hypot(ax, ay),
            maneuver_sigma_mps2 * h * h / 2,
        )
        forecasts.append(Forecast(origin, origin + dt, pos, sigma))
    if not forecasts:
        raise ValueError("Need a forecast horizon")
    return tuple(forecasts)
