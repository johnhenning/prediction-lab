"""Paired trajectory forecast methods for the synthetic motion benchmark."""

from functools import partial
from statistics import fmean
from typing import Any

from robolab_methods import Method, serve

from .benchmark import HORIZONS, _simulate


def _run(model: str, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    if unknown := config.keys() - {"trials", "position_sigma_m", "dropout"}:
        raise ValueError(f"Unknown options: {sorted(unknown)}")
    trials = config.get("trials", 200)
    sigma = config.get("position_sigma_m", 0.05)
    dropout = config.get("dropout", 0.2)
    if type(trials) is not int or not 1 <= trials <= 10000:
        raise ValueError("Expected 1 to 10000 trials per scenario")
    if type(sigma) not in (int, float) or not 0.0001 <= sigma <= 10:
        raise ValueError("Expected position_sigma_m in [0.0001, 10]")
    if type(dropout) not in (int, float) or not 0 <= dropout <= 1:
        raise ValueError("Expected dropout in [0, 1]")
    rows = _simulate(seed, trials, (model,), sigma, dropout)
    scores = {scenario: row[model] for scenario, row in rows.items()}
    metrics = {k: fmean(row[k] for row in scores.values()) for k in scores["straight"]}
    return {
        "metrics": metrics,
        "scenarios": scores,
        "horizons_s": list(HORIZONS),
        "trials_per_path": trials,
        "position_sigma_m": sigma,
        "dropout": dropout,
    }


def methods() -> list[Method]:
    return [
        Method("linear", "Least-squares constant velocity", partial(_run, "linear")),
        Method("quadratic", "Regularized constant acceleration", partial(_run, "quadratic")),
        Method(
            "adaptive",
            "Posterior-weighted velocity and acceleration fits",
            partial(_run, "adaptive"),
        ),
    ]


def main() -> None:
    serve("prediction-lab", methods())
