"""Regression tests for bounded phase correction from camera measurements."""

import math

from hoop_guide.estimation import TableMotion
from hoop_guide.plate import PlatePose
from hoop_guide.sync_tracking import MAX_PHASE_CORRECTION
from hoop_guide.sync_tracking import correct_phase


def motion():
    return TableMotion(0.0, 0.0, 0.2, 0.0, PlatePose(0.1, 0.0, 0.0))


def test_camera_phase_correction_moves_heading_toward_observation():
    current = motion()
    expected = current.predict(1.0)
    observed = PlatePose(
        0.1 * math.cos(0.23), 0.1 * math.sin(0.23), 0.23
    )
    result = correct_phase(current, observed, 1.0)
    assert result.accepted
    assert result.motion.angular_velocity == current.angular_velocity
    assert result.motion.center_x == current.center_x
    assert result.motion.center_y == current.center_y
    assert 0.0 < result.motion.predict(1.0).heading - expected.heading
    assert result.motion.predict(1.0).heading - expected.heading <= (
        MAX_PHASE_CORRECTION + 1e-12
    )


def test_large_heading_outlier_does_not_change_prediction():
    current = motion()
    result = correct_phase(current, PlatePose(0.1, 0.0, 1.0), 0.0)
    assert not result.accepted
    assert result.motion is current


def test_invalid_center_observation_does_not_change_prediction():
    current = motion()
    result = correct_phase(current, PlatePose(0.15, 0.0, 0.0), 0.0)
    assert not result.accepted
    assert result.motion is current
