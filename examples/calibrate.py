"""Offline marginal coverage comparison on disjoint synthetic noise draws."""

import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from math import ceil, dist
from typing import Any

from prediction_lab import Forecast, Score, evaluate, predict
from prediction_lab.benchmark import HORIZONS, histories
from prediction_lab.contracts import Observation


def targets(seeds: range, trials: int) -> Iterator[tuple[str, Forecast, Observation]]:
    for seed in seeds:
        for scenario, history, truth in histories(seed, trials):
            forecasts = predict(history, HORIZONS)
            for forecast, label in zip(forecasts, truth, strict=True):
                yield scenario, forecast, label


def quantile(values: list[float]) -> float:
    """Smallest observed multiplier covering at least 95% of calibration targets."""
    return sorted(values)[ceil(0.95 * len(values)) - 1]


@dataclass
class Totals:
    count: int = 0
    error: float = 0.0
    covered: float = 0.0
    radius: float = 0.0
    loss: float = 0.0

    def add(self, score: Score, radius: float) -> None:
        self.count += 1
        self.error += score.ade_m
        self.covered += score.coverage95
        self.radius += radius
        self.loss += score.mean_nll

    def summary(self) -> dict[str, float]:
        return dict(
            targets=self.count,
            ade_m=self.error / self.count,
            coverage95=self.covered / self.count,
            mean_radius95_m=self.radius / self.count,
            mean_nll=self.loss / self.count,
        )


def compare(calibration: range, validation: range, trials: int) -> dict[str, Any]:
    if not calibration or not validation or set(calibration).intersection(validation):
        raise ValueError("Expected two nonempty disjoint seed ranges")
    ratios: dict[float, list[float]] = defaultdict(list)
    for _, forecast, (_, xy) in targets(calibration, trials):
        ratios[forecast.horizon_s].append(dist(forecast.position, xy) / forecast.radius95_m)
    pooled = quantile([d for group in ratios.values() for d in group])
    scales = {h: quantile(v) for h, v in ratios.items()}

    totals: dict[str, dict[str, Totals]] = {
        key: defaultdict(Totals) for key in ("original", "pooled", "per_horizon")
    }
    for scenario, forecast, label in targets(validation, trials):
        h = forecast.horizon_s
        for method, scale in (("original", 1.0), ("pooled", pooled), ("per_horizon", scales[h])):
            adjusted = replace(forecast, sigma_m=forecast.sigma_m * scale)
            score = evaluate([adjusted], [label])
            for bucket in ("all", scenario, f"{h}s"):
                totals[method][bucket].add(score, adjusted.radius95_m)
    return dict(
        calibration_seeds=list(calibration),
        validation_seeds=list(validation),
        trials_per_path=trials,
        calibration_targets=sum(map(len, ratios.values())),
        pooled_scale=pooled,
        scales_by_horizon_s={str(h): v for h, v in scales.items()},
        validation={
            method: {bucket: t.summary() for bucket, t in groups.items()}
            for method, groups in totals.items()
        },
    )


if __name__ == "__main__":
    print(json.dumps(compare(range(1000, 1040), range(3000, 3050), 200), indent=2, allow_nan=False))
