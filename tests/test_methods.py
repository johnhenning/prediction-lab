import json

import pytest

from prediction_lab.benchmark import compare
from prediction_lab.methods import methods


def test_paired_methods() -> None:
    scores = compare(seed=13, trials=4)["scenarios"]
    assert isinstance(scores, dict)
    for method in methods():
        result = method.run(13, {"trials": 4})
        json.dumps(result, allow_nan=False)
        assert result["scenarios"] == {name: row[method.name] for name, row in scores.items()}
        assert result["metrics"]["ade_m"] == pytest.approx(
            sum(row[method.name]["ade_m"] for row in scores.values()) / len(scores)
        )
        assert method.run(13, {"trials": 4}) == result
        assert method.run(14, {"trials": 4}) != result
        json.dumps(method.run(13, {"trials": 3, "dropout": 1}), allow_nan=False)


def test_invalid_options() -> None:
    for config in (
        {"bad": 1},
        {"trials": True},
        {"trials": 0},
        {"dropout": 2},
        {"position_sigma_m": float("nan")},
    ):
        with pytest.raises(ValueError):
            methods()[0].run(41, config)
