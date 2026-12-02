"""Tests for the offline sampled transition checker."""

import math

import numpy as np
import pytest

from hoop_guide.collision_transition import check_transition
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig


def test_transition_detects_collision_between_clear_endpoints():
    start = JointConfig(np.deg2rad([-60, -90, 0, 0, 0, 0]))
    end = JointConfig(np.deg2rad([60, -90, 0, 0, 0, 0]))
    report = check_transition(
        start, end, PlatePose(0.45, 0.0, 0.0), 0.07, Puzzle.A1,
        samples=61,
    )

    assert report.is_start_clear
    assert report.is_end_clear
    assert report.is_interior_only_collision
    assert report.first_collision is not None
    assert 0 < report.first_collision.fraction < 1
    assert report.first_collision.observation.obstacle == "rod"
    assert len(report.samples) == 61
    assert report.total_duration_ms >= 0


def test_transition_without_nearby_obstacles_stays_clear():
    start = JointConfig(np.deg2rad([-60, -90, 0, 0, 0, 0]))
    end = JointConfig(np.deg2rad([60, -90, 0, 0, 0, 0]))
    report = check_transition(
        start, end, PlatePose(2.0, 2.0, 0.0), 0.07, Puzzle.D,
        samples=3,
    )

    assert report.first_collision is None
    assert report.is_start_clear and report.is_end_clear
    assert not report.is_interior_only_collision


def test_transition_samples_rotating_plate_at_virtual_times():
    angles = JointConfig(np.zeros(6))
    report = check_transition(
        angles, angles, PlatePose(2.0, 2.0, 0.1), 0.07,
        Puzzle.C, samples=3, duration_s=2.0,
        plate_angular_velocity_rad_s=math.pi / 4,
    )

    assert [sample.simulated_time_s for sample in report.samples] == [
        0.0, 1.0, 2.0,
    ]
    np.testing.assert_allclose(
        [sample.plate_heading_rad for sample in report.samples],
        [0.1, 0.1 + math.pi / 4, 0.1 + math.pi / 2],
    )


@pytest.mark.parametrize(
    ("samples", "duration_s", "angular_velocity"),
    [(1, 1, 0), (3, -1, 0), (3, 1, float("nan"))],
)
def test_transition_rejects_invalid_parameters(samples, duration_s,
                                                angular_velocity):
    angles = JointConfig(np.zeros(6))
    with pytest.raises(ValueError):
        check_transition(
            angles, angles, PlatePose(0.5, 0.0, 0.0), 0.07,
            Puzzle.A1, samples=samples, duration_s=duration_s,
            plate_angular_velocity_rad_s=angular_velocity,
        )
