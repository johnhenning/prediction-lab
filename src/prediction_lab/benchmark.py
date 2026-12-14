"""Controlled synthetic motion comparison with paired noisy measurements."""

import json
from collections.abc import Callable, Iterator
from math import cos, sin
from random import Random
from statistics import fmean

from .contracts import Observation, Point
from .history import predict
from .metrics import Score, evaluate

HORIZONS = (0.5, 1.0, 2.0)


def _summary(scores: list[Score]) -> dict[str, float]:
    return {
        "ade_m": fmean(s.ade_m for s in scores),
        "fde_m": fmean(s.fde_m for s in scores),
        "coverage95": fmean(s.coverage95 for s in scores),
        "mean_nll": fmean(s.mean_nll for s in scores),
    }


def histories(
    seed: int, trials: int, sigma: float = 0.05, dropout: float = 0.2
) -> Iterator[tuple[str, list[Observation], tuple[Observation, ...]]]:
    """Yield the scenario, observed history and separate evaluation targets in seed order."""
    if trials < 1:
        raise ValueError("Need a trial")
    noise = Random(seed)

    paths: dict[str, Callable[[float], Point]] = {
        "straight": lambda t: (1.2 * t, 0.3 * t),
        "accelerating": lambda t: (1.2 * t + 0.6 * t**2, 0.3 * t),
        "turning": lambda t: (2 * sin(0.6 * t), 2 * (1 - cos(0.6 * t))),
        "abrupt_stop": lambda t: (1.2 * min(t, 0.0), 0.3 * min(t, 0.0)),
    }
    for name, path in paths.items():
        truth = tuple((1_000_000_000 + round(h * 1e9), path(h)) for h in HORIZONS)
        for _ in range(trials):
            history = []
            for i in range(11):
                if 0 < i < 10 and noise.random() < dropout:
                    continue
                x, y = path((i - 10) / 10)
                history.append(
                    (i * 100_000_000, (x + noise.gauss(0, sigma), y + noise.gauss(0, sigma)))
                )
            yield name, history, truth


def _simulate(
    seed: int, trials: int, models: tuple[str, ...], sigma: float = 0.05, dropout: float = 0.2
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate independent noise draws at one fixed forecast origin per scenario."""
    scores: dict[str, dict[str, list[Score]]] = {}
    for name, history, truth in histories(seed, trials, sigma, dropout):
        if name not in scores:
            scores[name] = {k: [] for k in models}
        for model in models:
            predictions = predict(
                history,
                HORIZONS,
                adaptive=model == "adaptive",
                position_sigma_m=sigma,
                acceleration_sigma_mps2=0.0 if model == "linear" else 1.5,
            )
            scores[name][model].append(evaluate(predictions, truth))
    return {name: {k: _summary(v) for k, v in group.items()} for name, group in scores.items()}


def compare(seed: int = 41, trials: int = 200) -> dict[str, object]:
    """Run all baseline models on identical noisy histories."""
    scenarios = _simulate(seed, trials, ("linear", "quadratic", "adaptive"))
    return {
        "seed": seed,
        "trials_per_path": trials,
        "position_sigma_m": 0.05,
        "horizons_s": HORIZONS,
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
