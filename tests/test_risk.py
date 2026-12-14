from math import exp, inf, nan

import pytest

from prediction_lab import Forecast, predict
from prediction_lab.risk import brier_score, collision_probability, trajectory_risk


def test_reference_series() -> None:
    # Independent noncentral chi-square CDF via a Poisson mixture. Restrict
    # this reference to moderate arguments where the initial terms survive.
    for distance in (0.0, 0.1, 1.0, 5.0, 12.0, 24.0):
        for radius in (0.2, 1.0, 7.0, 10.0, 10.01, 13.0, 24.0):
            x, y = distance**2 / 2, radius**2 / 2
            weight, term = exp(-x), exp(-y)
            tail = term
            expected = 0.0
            for i in range(1, 600):
                expected += weight * (1 - tail)
                weight *= x / i
                term *= y / i
                tail += term
            assert collision_probability(distance, 1, radius) == pytest.approx(expected, abs=1e-12)


def test_limits() -> None:
    assert collision_probability(1, 0, 1) == 1
    assert collision_probability(1, 0, 0.999) == 0
    assert collision_probability(1, 1, 0) == 0
    assert collision_probability(1, 1, 1e-10) == pytest.approx(5e-21 * exp(-0.5), abs=1e-33)
    assert collision_probability(1, 1e-320, 1) == pytest.approx(0.5)
    assert collision_probability(1.1, 1e-320, 1) == 0
    assert collision_probability(0, 1e-320, 1) == 1
    for invalid in (inf, nan, -1):
        with pytest.raises(ValueError):
            collision_probability(invalid, 1, 1)
        with pytest.raises(ValueError):
            collision_probability(1, invalid, 1)
        with pytest.raises(ValueError):
            collision_probability(1, 1, invalid)


def test_mixture_and_score() -> None:
    ego = [(1, (1.0, 1.0)), (2, (2.0, 1.0))]
    near = [Forecast(0, t, xy, 0.3) for t, xy in ego]
    far = [Forecast(0, 1, (9, 9), 0.3), near[-1]]
    p = trajectory_risk([(1e308, near), (1e308, far)], ego, 0.5, ego_sigma_m=0.4)
    expected = 1 - exp(-0.5)
    assert p == pytest.approx((expected / 2, expected))
    assert brier_score([0.1, 0.8], [False, True]) == pytest.approx(0.025)
    with pytest.raises(ValueError):
        brier_score([], [])
    with pytest.raises(ValueError):
        brier_score([nan], [False])
    with pytest.raises(ValueError):
        brier_score([0.4, 0.9], [False])


def test_alignment() -> None:
    path = predict([(0, (0, 0)), (100, (1, 1))])
    ego = [(p.target_ns, p.position) for p in path]
    assert len(trajectory_risk([(1, path)], ego, 1)) == 3
    for weight in (0, -1, nan, inf):
        with pytest.raises(ValueError):
            trajectory_risk([(weight, path)], ego, 1)
    with pytest.raises(ValueError):
        trajectory_risk([(1, path)], ego[:-1], 1)
    with pytest.raises(ValueError):
        trajectory_risk([(1, path)], ego[::-1], 1)
    with pytest.raises(ValueError):
        trajectory_risk([(1, path), (1, path[::-1])], ego, 1)
    with pytest.raises(ValueError):
        trajectory_risk([(1, path)], ego, 1, ego_sigma_m=-1)
