import pytest

from prediction_lab import forecast


def test_forecast() -> None:
    assert forecast((1.0, 2.0), (0.0, -1.0), 2.0) == (1.0, 0.0)
    with pytest.raises(ValueError):
        forecast((0.0, 0.0), (0.0, 0.0), -1.0)
