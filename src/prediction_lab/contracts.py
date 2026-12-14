"""Nanosecond timestamps and planar track samples shared by all models."""

from dataclasses import dataclass
from math import isfinite, log, sqrt

Point = tuple[float, float]
Observation = tuple[int, Point]
NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class Forecast:
    """Isotropic Gaussian forecast of the latent center of one track."""

    origin_ns: int
    target_ns: int
    position: Point
    sigma_m: float

    def __post_init__(self) -> None:
        validate_sample(self.target_ns, self.position)
        if type(self.origin_ns) is not int or not 0 <= self.origin_ns < self.target_ns:
            raise ValueError("Expected a future target")
        if not isfinite(self.sigma_m) or self.sigma_m <= 0:
            raise ValueError("Invalid standard deviation")

    @property
    def horizon_s(self) -> float:
        return (self.target_ns - self.origin_ns) / NS_PER_SECOND

    @property
    def radius95_m(self) -> float:
        return sqrt(-2 * log(0.05)) * self.sigma_m


def validate_sample(t: int, point: Point) -> None:
    if type(t) is not int or not 0 <= t < 2**63:
        raise ValueError("Expected a nonnegative signed 64-bit nanosecond timestamp")
    if len(point) != 2 or not all(map(isfinite, point)):
        raise ValueError("Invalid planar position")
