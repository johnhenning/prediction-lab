import json
import runpy
from pathlib import Path

import pytest

from prediction_lab.methods import methods

example = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "calibrate.py"))
compare = example["compare"]


def test_empirical_rank_and_disjoint_splits() -> None:
    assert example["quantile"](list(reversed(range(1, 21)))) == 19
    for fit, test in [(range(2), range(1, 3)), (range(0), range(1)), (range(1), range(0))]:
        with pytest.raises(ValueError):
            compare(fit, test, 3)


def test_comparison_is_paired_and_held_out() -> None:
    report = compare(range(2), range(41, 42), 20)
    assert report == compare(range(2), range(41, 42), 20)
    json.dumps(report, allow_nan=False)
    alternate = compare(range(2), range(42, 43), 20)
    for key in ("pooled_scale", "scales_by_horizon_s"):
        assert report[key] == alternate[key]
    baseline = next(m for m in methods() if m.name == "adaptive").run(41, {"trials": 20})
    rows = report["validation"]
    for key in ("ade_m", "coverage95", "mean_nll"):
        assert rows["original"]["all"][key] == pytest.approx(baseline["metrics"][key])
    assert report["calibration_targets"] == 2 * 20 * 4 * 3
    for key, original in rows["original"].items():
        for method in ("pooled", "per_horizon"):
            row = rows[method][key]
            assert row["ade_m"] == original["ade_m"]
            assert row["targets"] == original["targets"]
        assert rows["pooled"][key]["mean_radius95_m"] == pytest.approx(
            original["mean_radius95_m"] * report["pooled_scale"]
        )
    for h, scale in report["scales_by_horizon_s"].items():
        key = h + "s"
        assert rows["per_horizon"][key]["mean_radius95_m"] == pytest.approx(
            rows["original"][key]["mean_radius95_m"] * scale
        )
