"""CRS joint-center model transcribed from the supplied crs.urdf.xacro.

Only joint origins and the flange are used. Confirm the flange transform
against ctu_crs.fk and the origins against the physical CRS93 in the lab.
"""

import math

import numpy as np
from numpy.typing import NDArray

from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

# URDF: J1 at z=0.16, J2 a further 0.3052-0.16,
# J3 a further 0.3048, J4 a further 0.102,
# J5 a further 0.3302-0.102 and J6 a further 0.0762.
JOINT_2_HEIGHT = 0.3052
JOINT_3_OFFSET = 0.3048
JOINT_4_OFFSET = 0.1020
JOINT_5_OFFSET = 0.3302 - JOINT_4_OFFSET
JOINT_6_OFFSET = 0.0762
JOINT_1_HEIGHT = 0.1600


def _rotate(axis: str, angle: float) -> NDArray[np.float64]:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    if axis == "x":
        return np.array(
            [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]],
            dtype=np.float64,
        )
    if axis == "y":
        return np.array(
            [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]],
            dtype=np.float64,
        )
    return np.array(
        [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]],
        dtype=np.float64,
    )


def joint_centers_and_flange(
    joint_config: JointConfig,
) -> tuple[Points3D, Pose]:
    """Returns six URDF joint origins and flange transform in robot frame.

    This is not a second IK model. It only locates collision envelopes for
    a supplied configuration. The flange is checked against ctu_crs.fk.
    """
    if np.shape(joint_config) != (6,) or not np.all(np.isfinite(joint_config)):
        raise ValueError("Expected six finite joint angles [rad].")
    center = np.zeros(3, dtype=np.float64)
    rotation = np.eye(3)
    centers: list[NDArray[np.float64]] = []

    # The joint transforms are in the same order as in crs.urdf.xacro.
    for offset, fixed_rotation, axis, angle in (
        ((0.0, 0.0, JOINT_1_HEIGHT), np.eye(3), "z", joint_config[0]),
        (
            (0.0, 0.0, JOINT_2_HEIGHT - JOINT_1_HEIGHT),
            np.eye(3), "y", -joint_config[1],
        ),
        ((0.0, 0.0, JOINT_3_OFFSET), np.eye(3), "y", -joint_config[2]),
        ((0.0, 0.0, JOINT_4_OFFSET), np.eye(3), "z", joint_config[3]),
        (
            (0.0, 0.0, JOINT_5_OFFSET),
            _rotate("y", -math.pi / 2), "y", -joint_config[4],
        ),
        ((JOINT_6_OFFSET, 0.0, 0.0), np.eye(3), "x", joint_config[5]),
    ):
        center = center + rotation @ np.asarray(offset, dtype=np.float64)
        rotation = rotation @ fixed_rotation
        centers.append(center.copy())
        rotation = rotation @ _rotate(axis, float(angle))

    flange = np.eye(4)
    flange[:3, :3] = rotation @ _rotate("y", math.pi / 2)
    flange[:3, 3] = center
    return Points3D(np.array(centers)), Pose(flange)
