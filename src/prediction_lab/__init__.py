"""Planar motion forecasting."""

from math import isfinite

from .history import Forecast, Score, evaluate, predict
from .interaction import Approach, closest_approach

__all__ = ["Approach", "closest_approach", "Forecast", "Score", "evaluate", "forecast", "predict"]


def forecast(
    position: tuple[float, float], velocity: tuple[float, float], seconds: float
) -> tuple[float, float]:
    x, y = position
    vx, vy = velocity
    if seconds < 0 or not all(map(isfinite, (x, y, vx, vy, seconds))):
        raise ValueError("Invalid forecast")
    return x + vx * seconds, y + vy * seconds
