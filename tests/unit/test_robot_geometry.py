"""Checks the joint origins transcribed from the supplied URDF."""

import numpy as np
import pytest

from hoop_guide.robot_geometry import joint_centers_and_flange
from hoop_guide.types import JointConfig


@pytest.mark.parametrize(
    "angles",
    [np.zeros(6), np.array([0.3, -0.5, 0.6, -0.4, 0.3, 0.7])],
    ids=["zero", "bent"],
)
def test_urdf_joint_origins_have_constant_link_lengths(angles):
    centers, flange = joint_centers_and_flange(JointConfig(angles))

    np.testing.assert_allclose(
        np.linalg.norm(np.diff(centers, axis=0), axis=1),
        [0.1452, 0.3048, 0.102, 0.2282, 0.0762],
        atol=1e-12,
    )
    np.testing.assert_allclose(flange[:3, 3], centers[5], atol=1e-12)
    np.testing.assert_allclose(
        flange[:3, :3].T @ flange[:3, :3], np.eye(3), atol=1e-12
    )


def test_urdf_joint_origins_reject_invalid_angles():
    with pytest.raises(ValueError, match="six finite"):
        joint_centers_and_flange(JointConfig(np.zeros(5)))
