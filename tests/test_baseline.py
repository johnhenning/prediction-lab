import pytest

from prediction_lab import forecast


def test_forecast() -> None:
    assert forecast((1.0, 2.0), (0.0, -1.0), 2.0) == (1.0, 0.0)
    with pytest.raises(ValueError):
        forecast((0.0, 0.0), (0.0, 0.0), -1.0)


def test_existing_imports_resolve_to_shared_implementations() -> None:
    from prediction_lab import Forecast, Score, contracts, evaluate, history, metrics, risk

    assert history.Forecast is Forecast is contracts.Forecast
    assert history.Observation is contracts.Observation
    assert history.Score is Score is metrics.Score
    assert history.evaluate is evaluate is metrics.evaluate
    assert risk.brier_score is metrics.brier_score
    assert history.forecast is forecast
