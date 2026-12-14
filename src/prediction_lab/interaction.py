"""Continuous closest approach for two planar discs under constant velocity."""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt

from .contracts import Point


@dataclass(frozen=True, slots=True)
class Approach:
    time_s: float
    distance_m: float
    clearance_m: float
    first_contact_s: float | None


def closest_approach(
    ego_xy: Point,
    ego_velocity: Point,
    other_xy: Point,
    other_velocity: Point,
    *,
    horizon_s: float = 1.5,
    radius_m: float = 0.47,
) -> Approach:
    """Compare synchronized states over [0, horizon_s], including tangency.

    Inputs share one metric frame. Velocities use m/s, and radius_m is the
    sum of the two disc radii plus any chosen margin.
    """
    if not (0 <= horizon_s < float("inf") and 0 <= radius_m < float("inf")):
        raise ValueError("Invalid horizon or combined radius")
    for vector in (ego_xy, ego_velocity, other_xy, other_velocity):
        if len(vector) != 2 or not all(map(isfinite, vector)):
            raise ValueError("Expected a finite planar vector")
    x, y = other_xy[0] - ego_xy[0], other_xy[1] - ego_xy[1]
    vx, vy = ego_velocity[0] - other_velocity[0], ego_velocity[1] - other_velocity[1]
    now = hypot(x, y)
    speed = hypot(vx, vy)
    if not (isfinite(now) and isfinite(speed)):
        raise ValueError("Relative state is out of range")
    if speed == 0 or horizon_s == 0:
        return Approach(0.0, now, now - radius_m, 0.0 if now <= radius_m else None)

    ux, uy = vx / speed, vy / speed
    # Project separation onto relative travel and clip to the finite segment.
    along = x * ux + y * uy
    time = min(horizon_s, max(0.0, along / speed))
    lateral = abs(x * uy - y * ux)
    distance = lateral if 0 < time < horizon_s else hypot(x - vx * time, y - vy * time)
    contact = None
    if now <= radius_m:
        contact = 0.0
    elif distance <= radius_m:
        # The first intersection lies half a chord before the projection.
        half_chord = sqrt(max(0.0, radius_m - lateral)) * sqrt(radius_m + lateral)
        contact = min(time, max(0.0, (along - half_chord) / speed))
    return Approach(time, distance, distance - radius_m, contact)
