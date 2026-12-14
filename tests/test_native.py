import pytest

from prediction_lab import Forecast, predict
from prediction_lab.benchmark import histories
from prediction_lab.native import Forecaster


@pytest.mark.parametrize("method", ["linear", "quadratic", "adaptive"])
def test_differential(method: str) -> None:
    model = Forecaster(method=method)
    epoch = 1_740_000_000_000_000_001
    horizons = (1.5e-9, 3.5e-9, 0.5, 1.0, 2.0)
    for dropout in (0.0, 0.4, 1.0):
        for _, track, _ in histories(41, 12, dropout=dropout):
            points = [(t + epoch, xy) for t, xy in track]
            actual = model.predict(history=iter(points), horizons_s=iter(horizons))
            expected = predict(
                points,
                horizons,
                adaptive=method == "adaptive",
                acceleration_sigma_mps2=0.0 if method == "linear" else 1.5,
            )
            assert isinstance(actual, tuple)
            for a, e in zip(actual, expected, strict=True):
                assert isinstance(a, Forecast)
                assert (a.origin_ns, a.target_ns) == (e.origin_ns, e.target_ns)
                assert a.position == pytest.approx(e.position, rel=1e-12, abs=1e-12)
                assert a.sigma_m == pytest.approx(e.sigma_m, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "bad",
    [
        (-1, (0, 0)),
        (0, (1, 1)),
        (True, (1, 1)),
        (1.0, (1, 1)),
        (2**63, (1, 1)),
        (1, (0,)),
        (1, (0, 1, 2)),
        (1, (float("inf"), 1)),
        (1, (float("nan"), 1)),
    ],
)
def test_invalid_sample(bad: tuple[int, tuple[float, float]]) -> None:
    with pytest.raises(ValueError):
        Forecaster("adaptive").predict([(0, (0.0, 0.0)), bad])


def test_boundaries() -> None:
    with pytest.raises(ValueError):
        Forecaster("constant")
    model = Forecaster("linear")
    with pytest.raises(ValueError):
        model.predict([(0, (0.0, 0.0))])
    points = [(0, (0.0, 1.0)), (1, (0.0, 1.0))]
    assert len(model.predict(points)) == 3
    for horizons in ([], [0.5e-9], [1.0, 0.5], [1.0, 1 + 1e-12], [float("nan")], [1e10]):
        with pytest.raises(ValueError):
            model.predict(points, horizons)
    with pytest.raises(ValueError):
        model.predict([*points, (2**63 - 1, (0.0, 1.0))])
