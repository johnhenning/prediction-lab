from prediction_lab import closest_approach


def main() -> None:
    result = closest_approach(
        (0.0, 0.0), (0.0, 0.0), (0.1, 1.2), (0.0, -0.6), horizon_s=1.5, radius_m=0.47
    )
    print(result.time_s, result.distance_m, result.clearance_m, result.first_contact_s)


if __name__ == "__main__":
    main()
