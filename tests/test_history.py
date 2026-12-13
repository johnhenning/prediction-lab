from math import log, pi, sqrt

import pytest

from prediction_lab import Forecast, evaluate, predict
from prediction_lab.benchmark import compare
from prediction_lab.history import Observation

NS = 10**9
LINE: list[Observation] = [(0, (0.0, 1.0)), (NS // 4, (0.5, 0.75)), (NS, (2.0, 0.0))]


def test_irregular_linear_and_epoch_shift() -> None:
    issue = 1_740_000_000_000_000_001
    shifted = [(issue + t, xy) for t, xy in LINE]
    for p in predict(shifted):
        assert p.origin_ns == issue + NS
        assert p.target_ns == issue + NS + round(p.horizon_s * NS)
        assert p.position == pytest.approx((2.0 + 2.0 * p.horizon_s, -p.horizon_s))
        assert p.sigma_m > 0


def test_two_detections_and_prior_variance() -> None:
    hist = [LINE[0], LINE[-1]]
    p = predict(
        hist,
        [1.0],
        adaptive=False,
        position_sigma_m=0.1,
        acceleration_sigma_mps2=2.0,
        maneuver_sigma_mps2=0.6,
    )[0]
    assert p.position == pytest.approx((4.0, -1.0))
    # Two-point extrapolation has weights (-1,2) and curvature 1 s².
    assert p.sigma_m == pytest.approx(sqrt(5 * 0.1**2 + 2.0**2 + 0.3**2))
    assert p.radius95_m == pytest.approx(2.44774683068 * p.sigma_m)


def test_accelerating_and_linear_control() -> None:
    hist = [(i * NS, (0.5 * i**2, 0.0)) for i in range(4)]
    quadratic = predict(hist, [1.0], position_sigma_m=1e-5)[0]
    linear = predict(hist, [1.0], acceleration_sigma_mps2=0)[0]
    assert quadratic.position == pytest.approx((8.0, 0.0))
    assert linear.position == pytest.approx((5.5, 0.0))


def test_invalid_histories_and_horizons() -> None:
    for bad in [LINE[:1], LINE[::-1], LINE + LINE[-1:], LINE + [(2 * NS, (float("inf"), 0.0))]]:
        with pytest.raises(ValueError):
            predict(bad)
    for horizons in [[], [1.0, 0.5], [0.0], [1.0, 1.0 + 1e-12], [float("nan")]]:
        with pytest.raises(ValueError):
            predict(LINE, horizons)
    with pytest.raises(ValueError):
        predict(LINE, position_sigma_m=0.0)
    with pytest.raises(ValueError):
        predict(LINE, acceleration_sigma_mps2=-1.0)


def test_score_requires_common_origin_and_aligned_targets() -> None:
    predictions = [Forecast(0, NS, (0.0, 0.0), 1.0), Forecast(0, 2 * NS, (0.0, 0.0), 1.0)]
    truth = [(NS, (0.0, 0.0)), (2 * NS, (3.0, 4.0))]
    s = evaluate(predictions, truth)
    assert s.ade_m == 2.5 and s.fde_m == 5 and s.coverage95 == 0.5
    assert s.mean_nll == pytest.approx(log(2 * pi) + 6.25)
    with pytest.raises(ValueError):
        evaluate(predictions, truth[::-1])
    with pytest.raises(ValueError):
        evaluate(predictions, truth[:1])
    with pytest.raises(ValueError):
        evaluate([predictions[0], Forecast(1, 2 * NS, (1.0, 2.0), 1.0)], truth)


def test_fixture_repeats() -> None:
    assert compare(trials=3) == compare(trials=3)


def test_adaptive_uncertainty_between_unidentifiable_models() -> None:
    # Two points provide no evidence in favor of either acceleration prior.
    hist = [LINE[0], LINE[-1]]
    p = predict(
        hist, [1.0], position_sigma_m=0.1, acceleration_sigma_mps2=2.0, maneuver_sigma_mps2=0.6
    )[0]
    assert p.sigma_m == pytest.approx(sqrt(5 * 0.1**2 + 0.5 * 2.0**2 + 0.3**2))


def test_adaptive_shrinks_weak_acceleration() -> None:
    hist = [(i * NS, (i + 0.001 * i * i, 0.0)) for i in range(5)]
    linear = predict(hist, [1.0], acceleration_sigma_mps2=0.0)[0].position[0]
    adaptive = predict(hist, [1.0])[0].position[0]
    quadratic = predict(hist, [1.0], adaptive=False)[0].position[0]
    assert linear < adaptive < quadratic
