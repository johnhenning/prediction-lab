from prediction_lab import Forecast
from prediction_lab.metrics import brier_score
from prediction_lab.risk import trajectory_risk


def main() -> None:
    ego = [(500_000_000, (0.5, 0.0))]
    cross = [Forecast(0, 500_000_000, (0.5, 0.1), 0.15)]
    yielding = [Forecast(0, 500_000_000, (0.5, 1.0), 0.15)]
    risk = trajectory_risk([(0.6, cross), (0.4, yielding)], ego, 0.4, ego_sigma_m=0.05)
    print(risk, brier_score(risk, [True]))  # Illustrative label for offline scoring


if __name__ == "__main__":
    main()
