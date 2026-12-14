# prediction-lab

Motion forecasting and uncertainty for dynamic scenes.

## Package layout

Use the root imports for forecasts and scores. For extensions, define shared
track types in `contracts.py`, fit motion in `history.py`, and evaluate against
held-out labels in `metrics.py`. The interaction and risk modules consume the
same types. Existing imports from `history` and `risk` remain available.

## Constant velocity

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

Import `prediction_lab` from Python 3.14. See [the executable examples](tests/test_baseline.py).
The [integration project](https://github.com/johnhenning/robotics-lab) coordinates
the stack. Keep the package usable without sibling checkouts. Research use only.

## Track forecasts

Keep a short per-ID history in a single fixed metric frame. Use actual
observations only. Reset the history after a track loss, identity switch or
frame discontinuity. Position estimates from perception can be appended as
`(track.stamp_ns, track.position)`. The newest detection sets the time origin.
Reject expired predictions at consumption time. The caller manages queues
and availability timestamps.

[View the example](examples/guide/forecast.py)

```sh
uv run --locked examples/guide/forecast.py
```

Horizon values are rounded to nanoseconds and must remain strictly increasing.
Positions and uncertainty use metres. All timestamps must be nonnegative signed
64-bit integers in the same clock. The original two-state `forecast` API remains
available. History-based `predict` exposes three models.

| Setting | Motion model |
|---|---|
| `acceleration_sigma_mps2=0` | Constant velocity fit by least squares |
| `adaptive=False` | Constant acceleration with a zero-mean Gaussian acceleration prior |
| Default | Posterior-weighted average of these two fits using equal prior odds |

The fit removes offset and slope from the quadratic basis before estimating
acceleration. Integrating acceleration out of the two residual regressions
gives a joint likelihood ratio. Both axes share one posterior model weight.
With only two detections there is no curvature information.

The default measurement standard deviation is 0.05 m per axis. The
acceleration prior is 1.5 m/s² per axis. A separate future acceleration
deviation of 0.5 m/s² widens the forecast with the square of the horizon.
These are modeling assumptions. Each target is a marginal Gaussian summary
whose variance per axis equals half the mixture covariance trace, including
disagreement between the two models. A nominal 95% disk describes uncertainty
in the estimated center. It excludes object extent, correlated localization
errors and interactions. Do not use this disk as a collision guarantee.

## Synthetic comparison

Run `uv run --locked python -m prediction_lab.benchmark` to print JSON.
Each model gets the same 200 noisy histories per path, generated with seed
41. The one-second histories use 10 Hz samples, 5 cm independent position
noise and 20% random loss of interior observations. Score against noiseless
positions at 0.5, 1 and 2 seconds. ADE is the average Euclidean error across
those horizons. FDE uses the final target. The evaluator requires exact
timestamps and complete labels, and also reports mean marginal negative
log-likelihood and nominal disk coverage.

| Synthetic path | Linear ADE (m) | Quadratic ADE (m) | Adaptive ADE (m) | Adaptive disk coverage |
|---|---:|---:|---:|---:|
| Straight | 0.108 | 0.676 | 0.201 | 99.8% |
| Accelerating | 1.830 | 0.699 | 0.854 | 91.3% |
| Turning | 1.047 | 0.786 | 0.846 | 87.3% |
| Abrupt stop | 1.435 | 1.595 | 1.472 | 31.0% |

The stop begins exactly at the forecast origin and has no warning in the
history. This exposes a calibration failure. The adaptive model was added
after inspecting the first two baselines on these fixtures. Results are
development diagnostics. Real trajectories, track losses, frame drift and
held-out calibration require separate evaluation.

## Collision probabilities

Use one object's alternative trajectories in a common metric frame. Supply
externally calibrated nonnegative mode weights and Gaussian center deviations
per axis. The weights are normalized. Ego positions use the same nanosecond
targets as each forecast. The combined radius is the sum of the body radii.

[View the example](examples/guide/risk.py)

```sh
uv run --locked examples/guide/risk.py
```

Each probability describes overlap at a single target time. Temporal
correlation and contact between samples require separate modeling. Independent
isotropic ego and object errors add in variance. For correlated errors, use
`collision_probability(distance_m, sigma_m, radius_m)` directly with an
appropriate relative uncertainty. Zero sigma counts exact tangency as contact.
The numerical integral uses 64 midpoint slices and truncates at ten standard
deviations. Extreme tails may round to zero or one. The Brier score measures
mean squared probability error and is best at zero. This model has no
real-world calibration or safety validation.

## Continuous interaction checks

`closest_approach` checks a pair of discs over the entire interval, including
between forecast samples. Pass synchronized XY positions in metres and
velocities in m/s in one fixed frame. Set `radius_m` to the sum of the disc
radii plus any extra margin. Compare alternative ego velocities separately.
A stationary ego can still be approached by a moving object.

[View the example](examples/guide/closest.py)

```sh
uv run --locked examples/guide/closest.py
```

Distances are centre-to-centre. Clearance subtracts the combined radius.
Times are relative to the common observation time. Initial overlap counts at
zero seconds, tangency counts as contact and no predicted contact yields
`None`. The projection assumes constant velocities even during a turn or
reversal. It ignores latency, control response and measurement uncertainty.
Visible surface estimates can bias track centres and velocities. This is a
geometric diagnostic. Keep timed trajectory probabilities separate.

## Compare forecast methods

```sh
uv run --locked prediction-lab methods
uv run --locked prediction-lab run --method adaptive --seed 41
uv run --locked prediction-lab compare --methods linear quadratic adaptive --seed 41
uv run --locked prediction-lab benchmark --seed 41
```

Each model sees the same noisy histories for straight motion, acceleration,
turning and abrupt stopping. Horizons are 0.5, 1 and 2 seconds. Overall scores
average the four scenarios equally. Compare mean and final displacement error
in metres, negative log likelihood and coverage of the nominal 95% disk.
This synthetic comparison uses the same fixture as `prediction_lab.benchmark.compare`.

Supply a JSON object via `--config FILE` to set `trials` per path (1–10000,
default 200), `position_sigma_m` per axis (0.0001–10, default 0.05) and
`dropout` (0–1, default 0.2). The first and last observations always survive.

## Offline uncertainty calibration

[The calibration example](examples/calibrate.py) compares the existing adaptive
forecast with two post hoc adjustments to its standard deviation. The example
leaves the default predictor, Studio catalog and collision model unchanged.

```sh
uv run --locked examples/calibrate.py
```

For each calibration target, divide the displacement error by the original
95% disk radius. Use the nearest-rank 95th percentile of that ratio as the
multiplier for the predicted standard deviation. The pooled fit uses all three
horizons together. The per-horizon fit uses one multiplier for each of 0.5, 1
and 2 seconds. Neither fit sees the validation labels.

The script uses the synthetic comparison's histories with 200 trials per path
and seed. Seeds 1000–1039 fit the multipliers. Seeds 3000–3049 evaluate all
three variants on the same 120,000 targets. Inspect the JSON under
`validation` by path and horizon as well as overall. All variants should
have identical ADE. Check coverage against the nominal 95%, then compare
mean disk radius and negative log-likelihood to see how much uncertainty
the adjustment adds. A wide disk can hide a poor forecast.

Only noise and dropout vary across seeds. The four paths and forecast origin
stay fixed. Targets from a single history are correlated. Pooled coverage
can conceal undercoverage on abrupt stops. New motion patterns, sensor
settings and collision probabilities need independent evaluation.

## Native forecasting

Building from source requires a C++20 compiler. The build installs pybind11
3.0.1 in isolation. The existing Python API remains the default. Inject
`prediction_lab.native.Forecaster(method).predict` for the same observation
and horizon interface with the default noise parameters. Choose `linear`,
`quadratic` or `adaptive`. Results use the same immutable `Forecast` class.
Small floating point differences are expected.

For native callers, add `src/prediction_lab/include` to the include path
(or use the installed package's `include` directory). The header is independent
of Python. See [the standalone example](tests/forecaster.cpp).

```sh
c++ -std=c++20 -Isrc/prediction_lab/include tests/forecaster.cpp -o /tmp/forecast-test
/tmp/forecast-test
uv run --locked examples/native_benchmark.py
```

The timing example reports median batch time divided by 800 seeded synthetic
tracks over nine repetitions. Each call includes packaging three forecasts
and excludes history generation. It measures one CPU component in isolation.
