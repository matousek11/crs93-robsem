"""CRS joint positions from the supplied crs.urdf.xacro (not yet lab-verified).

The joint origins define simplified collision envelopes. The flange pose must
be compared with the installed ctu_crs FK before using the model for motion.
"""

import math

import numpy as np
from numpy.typing import NDArray

from hoop_guide.geometry import rotation_about_axis
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

# URDF joint origins [m], in the preceding link's local frame.
_JOINT_OFFSETS = (
    (0.0, 0.0, 0.1600),
    (0.0, 0.0, 0.3052 - 0.1600),
    (0.0, 0.0, 0.3048),
    (0.0, 0.0, 0.1020),
    (0.0, 0.0, 0.3302 - 0.1020),
    (0.0762, 0.0, 0.0),
)


def joint_centers_and_flange(
    joint_config: JointConfig,
) -> tuple[Points3D, Pose]:
    """Returns six URDF joint origins and the flange pose in robot frame.

    Args:
        joint_config: Six joint angles ordered J1 to J6 [rad].

    Returns:
        Six joint-frame origins in robot frame [m] and the 4x4 flange pose.

    Raises:
        ValueError: Joint angles are not a finite six-element vector.
    """
    angles = np.asarray(joint_config, dtype=np.float64)
    if angles.shape != (6,) or not np.isfinite(angles).all():
        raise ValueError("Expected six finite joint angles [rad].")

    position = np.zeros(3, dtype=np.float64)
    orientation = np.eye(3, dtype=np.float64)
    joint_centers: list[NDArray[np.float64]] = []

    for joint_index, offset in enumerate(_JOINT_OFFSETS):
        position = position + orientation @ np.asarray(offset)
        if joint_index == 4:
            # J5 has a fixed -90 degree frame rotation in the URDF.
            orientation = orientation @ rotation_about_axis(1, -math.pi / 2)
        joint_centers.append(position.copy())
        axis, sign = (
            (2, +1), (1, -1), (1, -1),
            (2, +1), (1, -1), (0, +1),
        )[joint_index]
        orientation = orientation @ rotation_about_axis(
            axis, sign * float(angles[joint_index])
        )

    flange = np.eye(4, dtype=np.float64)
    flange[:3, :3] = orientation @ rotation_about_axis(1, math.pi / 2)
    flange[:3, 3] = position
    return Points3D(np.asarray(joint_centers)), Pose(flange)
