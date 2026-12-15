"""Clearance of the wrist, the flange and the hoop from the rod in a move.

A coarse model: the links are capsules, the rod its sampled centerline, and
a move is sampled with the joints interpolated linearly, which the
controller only approximates.
"""

import math
from collections.abc import Callable
from typing import Protocol

import numpy as np

from hoop_guide.collision import ARM_RADIUS
from hoop_guide.collision import FLANGE_RADIUS
from hoop_guide.collision import HOOP_OUTER_RADIUS
from hoop_guide.collision import ROD_CLEARANCE
from hoop_guide.collision import WRIST_LINK_INDEX
from hoop_guide.collision import WRIST_RADIUS
from hoop_guide.models.hoop_mount import GRIP_TO_HOOP_CENTER
from hoop_guide.models.hoop_mount import HOOP_INNER_RADIUS
from hoop_guide.models.hoop_mount import HOOP_THICKNESS
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

ROD_HALF_DIAGONAL = math.sqrt(2.0) * 0.005
"""Distance of the corners of the 10 x 10 mm rod from its centerline [m]."""

ROD_SAMPLE_ALLOWANCE = 0.0025
"""Half the 5 mm between two rod points, the rod between them is nearer
[m]."""

ADDITIONAL_CLEARANCE = 0.003
"""Margin for the simplified links and hoop [m]."""

HANDLE_RADIUS = 0.005
"""Radius of the hoop handle about the hoop x axis [m]."""

MAX_SAMPLE_INTERVAL = 0.08
"""Longest time between two checked moments of a move [s]."""

MAX_SAMPLE_JOINT_CHANGE = math.radians(2.0)
"""Largest change of a joint between two checked moments of a move
[rad]."""

_JOINT_4_INDEX = 3
_JOINT_6_INDEX = 5


class RodClearance(Protocol):
    """Clearance of the robot with the hoop from the rod."""

    def get_rod_clearance(
        self, joint_config: JointConfig, rod_points: Points3D
    ) -> float:
        """Returns the clearance at the joint angles, negative inside [m].

        See get_configuration_clearance.
        """


def get_configuration_clearance(
    link_points: Points3D, hoop_pose: Pose, rod_points: Points3D
) -> float:
    """Returns how far the rod is from the wrist, flange and hoop [m].

    The smallest of: link 4 to 5 as a capsule of ARM_RADIUS, link 5 to the
    flange of FLANGE_RADIUS, the ball of the wrist of WRIST_RADIUS with
    ROD_CLEARANCE as in CollisionCheck.is_wrist_clear_of_rod, and the ring
    and the handle of the hoop. For the links and the hoop the rod is
    widened by ROD_HALF_DIAGONAL and ROD_SAMPLE_ALLOWANCE and they by
    ADDITIONAL_CLEARANCE. Negative when the rod is inside.

    Args:
        link_points: Origins of the joint frames, shape (6, 3) in the robot
            frame, the last one the flange [m].
        hoop_pose: Pose of the hoop at the same joint angles.
        rod_points: Points of the rod centerline, shape (N, 3) in the robot
            frame [m].

    Raises:
        ValueError: link_points do not have shape (6, 3).
    """
    if link_points.shape != (6, 3):
        raise ValueError(
            f"Expected 6 link points in 3D, got shape {link_points.shape}."
        )
    rod_widening = ROD_HALF_DIAGONAL + ROD_SAMPLE_ALLOWANCE
    wrist = link_points[WRIST_LINK_INDEX]
    link_4_clearance = _get_segment_distance(
        rod_points, link_points[_JOINT_4_INDEX], wrist
    ) - (ARM_RADIUS + rod_widening + ADDITIONAL_CLEARANCE)
    flange_clearance = _get_segment_distance(
        rod_points, wrist, link_points[_JOINT_6_INDEX]
    ) - (FLANGE_RADIUS + rod_widening + ADDITIONAL_CLEARANCE)
    # Between two rod points the rod gets nearer to the large ball by less
    # than 0.1 mm, the clearance is that of the arrivals in the planning.
    wrist_clearance = float(
        np.min(np.linalg.norm(rod_points - wrist, axis=1))
    ) - (WRIST_RADIUS + ROD_CLEARANCE)
    return min(
        link_4_clearance,
        flange_clearance,
        wrist_clearance,
        _get_hoop_clearance(hoop_pose, rod_points),
    )


def get_move_clearance(  # noqa: PLR0913
    kinematics: RodClearance,
    start_angles: JointConfig,
    end_angles: JointConfig,
    *,
    start_time: float,
    end_time: float,
    get_rod_points: Callable[[float], Points3D],
) -> float:
    """Returns the smallest clearance of a move, see RodClearance [m].

    Sampled at most MAX_SAMPLE_INTERVAL and MAX_SAMPLE_JOINT_CHANGE apart,
    both ends included, the joints interpolated linearly. Ends at the first
    sample with the rod inside.

    Args:
        kinematics: Clearance at given joint angles.
        start_angles: Joint angles at start_time [rad].
        end_angles: Joint angles at end_time [rad].
        start_time: time.monotonic of the start of the move [s].
        end_time: time.monotonic of the end of the move [s].
        get_rod_points: Rod centerline points at a time [m].

    Raises:
        ValueError: The move ends before it starts.
    """
    duration = end_time - start_time
    if duration < 0.0:
        raise ValueError(f"The move ends {-duration:.3f} s before it starts.")
    sample_count = max(
        1,
        math.ceil(duration / MAX_SAMPLE_INTERVAL),
        math.ceil(
            float(np.max(np.abs(end_angles - start_angles)))
            / MAX_SAMPLE_JOINT_CHANGE
        ),
    )
    smallest_clearance = math.inf
    for sample_index in range(sample_count + 1):
        fraction = sample_index / sample_count
        clearance = kinematics.get_rod_clearance(
            JointConfig(start_angles + fraction * (end_angles - start_angles)),
            get_rod_points(start_time + fraction * duration),
        )
        smallest_clearance = min(smallest_clearance, clearance)
        if clearance <= 0.0:
            break
    return smallest_clearance


def _get_segment_distance(
    points: Points3D, start: np.ndarray, end: np.ndarray
) -> float:
    """Returns the distance of the nearest point from a segment [m]."""
    direction = end - start
    squared_length = float(np.dot(direction, direction))
    if squared_length == 0.0:
        return float(np.min(np.linalg.norm(points - start, axis=1)))
    fraction = np.clip(((points - start) @ direction) / squared_length, 0, 1)
    nearest = start + fraction[:, np.newaxis] * direction
    return float(np.min(np.linalg.norm(points - nearest, axis=1)))


def _get_hoop_clearance(hoop_pose: Pose, rod_points: Points3D) -> float:
    """Returns how far the rod is from the ring and the handle [m].

    The ring is HOOP_INNER_RADIUS to HOOP_OUTER_RADIUS about the hoop z axis
    and HOOP_THICKNESS along it, the handle a capsule of HANDLE_RADIUS along
    the hoop x axis from the ring to the grip. Widened as in
    get_configuration_clearance.
    """
    in_hoop_frame = (rod_points - hoop_pose[:3, 3]) @ hoop_pose[:3, :3]
    along_handle, across_handle, along_axis = in_hoop_frame.T
    distance_from_axis = np.hypot(along_handle, across_handle)
    radial_gap = np.maximum.reduce(
        (
            HOOP_INNER_RADIUS - distance_from_axis,
            distance_from_axis - HOOP_OUTER_RADIUS,
            np.zeros(len(distance_from_axis)),
        )
    )
    axial_gap = np.maximum(np.abs(along_axis) - HOOP_THICKNESS / 2, 0.0)
    ring_distance = float(np.min(np.hypot(radial_gap, axial_gap)))
    nearest_on_handle = np.clip(
        along_handle, HOOP_OUTER_RADIUS, GRIP_TO_HOOP_CENTER
    )
    handle_distance = (
        float(
            np.min(
                np.linalg.norm(
                    np.column_stack(
                        (
                            along_handle - nearest_on_handle,
                            across_handle,
                            along_axis,
                        )
                    ),
                    axis=1,
                )
            )
        )
        - HANDLE_RADIUS
    )
    return min(ring_distance, handle_distance) - (
        ROD_HALF_DIAGONAL + ROD_SAMPLE_ALLOWANCE + ADDITIONAL_CLEARANCE
    )
