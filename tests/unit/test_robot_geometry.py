"""Tests for the lightweight CRS geometry model used in offline checks."""

import numpy as np
import pytest

from hoop_guide.robot_geometry import joint_centers_and_flange
from hoop_guide.types import JointConfig


def test_urdf_joint_offsets_at_zero_configuration():
    joints, flange = joint_centers_and_flange(JointConfig(np.zeros(6)))
    distances = np.linalg.norm(np.diff(joints, axis=0), axis=1)
    np.testing.assert_allclose(
        distances, [0.1452, 0.3048, 0.102, 0.2282, 0.0762], atol=1e-12
    )
    np.testing.assert_allclose(joints[0], [0.0, 0.0, 0.16])
    np.testing.assert_allclose(flange[:3, 3], joints[-1])
    np.testing.assert_allclose(flange[:3, :3] @ flange[:3, :3].T, np.eye(3))


def test_joint_lengths_do_not_change_with_configuration():
    angles = JointConfig(np.array([0.3, -0.5, 0.7, 0.4, -0.3, 1.1]))
    joints, _ = joint_centers_and_flange(angles)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(joints, axis=0), axis=1),
        [0.1452, 0.3048, 0.102, 0.2282, 0.0762],
    )


@pytest.mark.parametrize("bad", [np.zeros(5), [0, 1, 2, 3, 4, np.nan]])
def test_invalid_joint_angles_are_rejected(bad):
    with pytest.raises(ValueError):
        joint_centers_and_flange(JointConfig(np.asarray(bad)))
