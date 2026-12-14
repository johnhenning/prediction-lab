"""Paired CPU timing, including construction of the public Forecast objects."""

from statistics import median
from timeit import repeat

from prediction_lab import predict
from prediction_lab.benchmark import histories
from prediction_lab.native import Forecaster


def benchmark(method: str) -> None:
    tracks = [history for _, history, _ in histories(41, 200)]
    model = Forecaster(method)
    adaptive = method == "adaptive"
    sigma = 0.0 if method == "linear" else 1.5

    def python_batch() -> None:
        for track in tracks:
            predict(track, adaptive=adaptive, acceleration_sigma_mps2=sigma)

    def native_batch() -> None:
        for track in tracks:
            model.predict(track)

    for fn in (python_batch, native_batch):
        fn()
        samples = repeat(fn, repeat=9, number=1)
        print(method, fn.__name__, round(median(samples) * 1e6 / len(tracks), 3), "us/track")


if __name__ == "__main__":
    for name in ("linear", "quadratic", "adaptive"):
        benchmark(name)
