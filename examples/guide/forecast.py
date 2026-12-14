from prediction_lab import predict


def main() -> None:
    history = [(0, (1.0, 0.0)), (100_000_000, (1.1, 0.0)), (300_000_000, (1.3, 0.0))]
    for point in predict(history, horizons_s=(0.5, 1.0, 2.0)):
        print(point.target_ns, point.position, point.radius95_m)


if __name__ == "__main__":
    main()
