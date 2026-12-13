# prediction-lab

Motion forecasting and uncertainty for dynamic scenes.

## Initial scope

Predict planar position in a fixed frame at a nonnegative horizon in seconds from position in metres and velocity in metres per second. Constant velocity provides a control for future learned models.

## Development

```sh
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest -q
uv build --wheel
```

Import `prediction_lab` from Python 3.12. See [the executable examples](tests/test_baseline.py).
The [integration project](https://github.com/johnhenning/robotics-lab) coordinates
the stack. Keep the package usable without sibling checkouts. Research use only.
