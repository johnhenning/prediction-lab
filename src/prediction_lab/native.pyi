from collections.abc import Iterable

from .contracts import Forecast, Observation

class Forecaster:
    def __init__(self, method: str) -> None: ...
    def predict(
        self,
        history: Iterable[Observation],
        horizons_s: Iterable[float] = ...,
    ) -> tuple[Forecast, ...]: ...
