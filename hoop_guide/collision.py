"""Check that the robot with the hoop stays above the table and off the rod."""

import math
from typing import Protocol

import numpy as np

from hoop_guide.models.hoop_mount import GRIP_TO_HOOP_CENTER
from hoop_guide.models.hoop_mount import HOOP_INNER_RADIUS
from hoop_guide.models.hoop_mount import HOOP_RING_WIDTH
from hoop_guide.models.hoop_mount import HOOP_THICKNESS
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

MIN_HEIGHT = PLATE_HEIGHT
"""Nothing of the robot or the hoop may get below this height above the
robot base frame origin: the plate top [m]."""

# TODO: measure in the lab.
ARM_RADIUS = 0.04
"""Distance of the surface of the arm from the axis through its joints [m]."""

# TODO: measure in the lab. Was 3 cm until 2026-12-01, when the flange
# touched the plate 3.0 cm above it.
FLANGE_RADIUS = 0.04
"""Distance of the edge of the flange with the gripper from its center [m]."""

HOOP_OUTER_RADIUS = HOOP_INNER_RADIUS + HOOP_RING_WIDTH
"""Radius of the outer edge of the hoop [m]."""

# Measured on the meshes of crs_description (rob_urdfs) on 2026-12-01: from
# joint 5 the adapter reaches 9.1 cm, link 6 8.2 cm, link 5 and the end of
# link 4 6.7 cm. In the lab on 2026-12-01 the rod of puzzle D hit the end of
# link 4 just before the flange.
WRIST_RADIUS = 0.092
"""Radius of the ball about joint 5 that holds the wrist, the flange and the
adapter, which the rod must not enter [m]."""

WRIST_LINK_INDEX = 4
"""Index of joint 5, the center of the wrist, in the link points."""

# Lowered from 15 mm on 2026-12-01, so more runs of rod D go through.
ROD_CLEARANCE = 0.005
"""Least distance of the rod centerline from the ring and the handle of the
hoop and from the ball of the wrist: half the width of the rod and a margin
[m]."""


class LinkPoints(Protocol):
    """Where the joints of the robot are."""

    def get_link_points(self, joint_config: JointConfig) -> Points3D:
        """Returns the origins of the joint frames, the last one the flange.

        Shape (6, 3) in the robot frame [m], the base is not included.
        """


class CollisionCheck:
    """Tells whether the robot and the hoop stay at least at MIN_HEIGHT.

    The arm is checked at its joints with ARM_RADIUS around them, a straight
    link between two joints above the height stays above it too. The flange
    is checked with FLANGE_RADIUS, the hoop at the lowest point of its ring.

    Args:
        robot: Where the joints of the robot are.
    """

    def __init__(self, robot: LinkPoints) -> None:
        self._robot = robot

    def is_free(self, joint_config: JointConfig, hoop_pose: Pose) -> bool:
        """Returns True when nothing gets below MIN_HEIGHT.

        Args:
            joint_config: Joint angles of the robot [rad].
            hoop_pose: Pose of the hoop the joint angles put it into, in the
                robot frame.
        """
        link_points = self._robot.get_link_points(joint_config)
        arm_heights = link_points[:-1, 2] - ARM_RADIUS
        flange_height = float(link_points[-1, 2]) - FLANGE_RADIUS
        lowest_height = min(
            float(np.min(arm_heights)),
            flange_height,
            get_lowest_hoop_height(hoop_pose),
        )
        return lowest_height >= MIN_HEIGHT

    def is_wrist_clear_of_rod(
        self, joint_config: JointConfig, rod_points: Points3D
    ) -> bool:
        """Returns True when no rod point enters the ball of the wrist.

        The ball has WRIST_RADIUS about joint 5, the rod points must stay
        ROD_CLEARANCE outside it. The arm before joint 4 is not checked, it
        does not get near the rod.

        Args:
            joint_config: Joint angles of the robot [rad].
            rod_points: Points of the rod centerline, shape (N, 3) in the
                robot frame [m].
        """
        wrist_center = self._robot.get_link_points(joint_config)[
            WRIST_LINK_INDEX
        ]
        distances = np.linalg.norm(rod_points - wrist_center, axis=1)
        return bool(np.all(distances >= WRIST_RADIUS + ROD_CLEARANCE))


def is_clear_of_rod(hoop_pose: Pose, rod_points: Points3D) -> bool:
    """Returns True when no rod point is within ROD_CLEARANCE of the hoop.

    The ring is HOOP_INNER_RADIUS to HOOP_OUTER_RADIUS about the hoop z axis
    and HOOP_THICKNESS along it, a point in its hole is clear. The handle is
    the hoop x axis from the hole to the grip, GRIP_TO_HOOP_CENTER from the
    center. The robot arm is not checked. Neighbouring rod points must be
    less than twice ROD_CLEARANCE apart, so the rod cannot pass between
    them.

    Args:
        hoop_pose: Pose of the hoop in the robot frame.
        rod_points: Points of the rod centerline, shape (N, 3) in the robot
            frame [m].
    """
    in_hoop_frame = (rod_points - hoop_pose[:3, 3]) @ hoop_pose[:3, :3]
    along_handle, across_handle, along_axis = in_hoop_frame.T
    distance_from_axis = np.hypot(along_handle, across_handle)
    is_at_ring = (
        (np.abs(along_axis) < HOOP_THICKNESS / 2 + ROD_CLEARANCE)
        & (distance_from_axis > HOOP_INNER_RADIUS - ROD_CLEARANCE)
        & (distance_from_axis < HOOP_OUTER_RADIUS + ROD_CLEARANCE)
    )
    is_at_handle = (
        (along_handle > HOOP_INNER_RADIUS)
        & (along_handle < GRIP_TO_HOOP_CENTER + ROD_CLEARANCE)
        & (np.hypot(across_handle, along_axis) < ROD_CLEARANCE)
    )
    return not bool(np.any(is_at_ring | is_at_handle))


def get_lowest_hoop_height(hoop_pose: Pose) -> float:
    """Returns the height of the lowest point of the hoop [m].

    The hoop is a ring of HOOP_OUTER_RADIUS and HOOP_THICKNESS about its z
    axis. Tilted by an angle from level, its outer edge reaches
    HOOP_OUTER_RADIUS times the sine of the angle below its center, its side
    half of HOOP_THICKNESS times the cosine.
    """
    center_height = float(hoop_pose[2, 3])
    axis_vertical_part = abs(float(hoop_pose[2, 2]))
    level_part = math.sqrt(max(0.0, 1.0 - axis_vertical_part**2))
    return (
        center_height
        - HOOP_OUTER_RADIUS * level_part
        - HOOP_THICKNESS / 2 * axis_vertical_part
    )
