"""Causal trajectory fits for planar positions in a fixed frame."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import dist, exp, fsum, hypot, isfinite, log, pi, sqrt

Point = tuple[float, float]
Observation = tuple[int, Point]
_NS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class Forecast:
    """Isotropic Gaussian forecast of the latent center of one track."""

    origin_ns: int
    target_ns: int
    position: Point
    sigma_m: float

    def __post_init__(self) -> None:
        _check_sample(self.target_ns, self.position)
        if type(self.origin_ns) is not int or not 0 <= self.origin_ns < self.target_ns:
            raise ValueError("Expected a future target")
        if not isfinite(self.sigma_m) or self.sigma_m <= 0:
            raise ValueError("Invalid standard deviation")

    @property
    def horizon_s(self) -> float:
        return (self.target_ns - self.origin_ns) / _NS

    @property
    def radius95_m(self) -> float:
        return sqrt(-2 * log(0.05)) * self.sigma_m


def _check_sample(t: int, point: Point) -> None:
    if type(t) is not int or not 0 <= t < 2**63:
        raise ValueError("Expected a nonnegative signed 64-bit nanosecond timestamp")
    if len(point) != 2 or not all(map(isfinite, point)):
        raise ValueError("Invalid planar position")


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
        _check_sample(t, xy)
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
    times = [(t - origin) / _NS for t, _ in points]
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
        if not isfinite(horizon) or not 0 < horizon < 2**63 / _NS:
            raise ValueError("Invalid horizon")
        dt = round(horizon * _NS)
        if dt <= last:
            raise ValueError("Expected strictly increasing positive nanosecond horizons")
        last = dt
        h = dt / _NS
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
        _check_sample(t, xy)
        if t != p.target_ns or t <= previous or p.origin_ns != predictions[0].origin_ns:
            raise ValueError("Mismatched timestamps or mixed origins")
        previous = t
        d = dist(p.position, xy)
        errors.append(d)
        inside += int(d <= p.radius95_m)
        losses.append(log(2 * pi) + 2 * log(p.sigma_m) + 0.5 * (d / p.sigma_m) ** 2)
    n = len(errors)
    return Score(fsum(errors) / n, errors[-1], inside / n, fsum(losses) / n)
