from math import hypot, sqrt

import pytest

from prediction_lab import Approach, closest_approach


def test_between_samples_and_galilean_invariance() -> None:
    state = closest_approach((0, 0), (1, 0), (1, -1), (0, 1), radius_m=0.25)
    assert state.time_s == pytest.approx(1)
    assert state.distance_m == 0
    assert state.clearance_m == -0.25
    assert state.first_contact_s == pytest.approx(1 - 0.25 / sqrt(2))
    assert state == closest_approach((11, -5), (3, 0), (10, -4), (4, -1), radius_m=0.25)


def test_stationary_ego_is_exposed_to_a_crossing_track() -> None:
    state = closest_approach((0, 0), (0, 0), (0.1, 1.2), (0, -0.6))
    assert state.time_s == 1.5
    assert state.distance_m == pytest.approx(hypot(0.1, 0.3))
    assert state.first_contact_s == pytest.approx((1.2 - sqrt(0.47**2 - 0.1**2)) / 0.6)
    shorter = closest_approach((0, 0), (0, 0), (0.1, 1.2), (0, -0.6), horizon_s=1)
    assert shorter.first_contact_s is None


def test_initial_overlap_receding_tangent_and_stationary() -> None:
    assert closest_approach((1, 2), (3, 4), (1, 2), (3, 4)) == Approach(0, 0, -0.47, 0)
    assert closest_approach((1, 2), (3, 4), (2, 2), (3, 4)) == Approach(0, 1, 0.53, None)
    assert closest_approach((0, 0), (-1, 0), (1, 0), (0, 0)).first_contact_s is None
    assert closest_approach((0, 0), (1, 0), (1, 0.5), (0, 0), radius_m=0.5) == Approach(
        1, 0.5, 0, 1
    )
    assert closest_approach((0, 0), (1, 0), (2, 0), (0, 0), radius_m=0.5).first_contact_s == 1.5
    assert closest_approach((0, 0), (1, 0), (1, 0), (0, 0), radius_m=0).first_contact_s == 1
    assert closest_approach((0, 0), (1, 0), (1, 0), (0, 0), horizon_s=0).first_contact_s is None


@pytest.mark.parametrize("invalid", [-0.01, float("nan"), float("inf")])
def test_invalid_state(invalid: float) -> None:
    a = (1.0, 2.0)
    with pytest.raises(ValueError):
        closest_approach(a, a, a, a, horizon_s=invalid)
    with pytest.raises(ValueError):
        closest_approach(a, a, a, a, radius_m=invalid)
    with pytest.raises(ValueError):
        closest_approach(a, a, (float("inf"), 0), a)
