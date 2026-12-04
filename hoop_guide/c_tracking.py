"""Small-step, fixed-orientation point-0 follower for Puzzle C.

The rod's top segment is vertical. Holding the hoop rotation fixed in the
robot frame avoids forcing the wrist to spin with the rotating plate; the
hoop CENTER still follows the moving synchronization point. This is a
position-command follower, not a velocity servo or a safety-rated controller.
"""

import math

import numpy as np
from numpy.typing import NDArray

from hoop_guide import control
from hoop_guide.planning import Kinematics
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import RodPlanner
from hoop_guide.planning import check_wrist_bend
from hoop_guide.types import JointConfig
from hoop_guide.types import Pose

C_FINE_MAX_CENTER_STEP = 0.020  # m: 20 mm maximum between commands
C_FINE_MAX_JOINT_STEP = math.radians(15.0)  # rad: never flip a joint
C_FINE_ARRIVAL_TOLERANCE = 0.025  # s
C_FINE_MAX_ESTIMATES = 6


def tracking_pose(
    planner: RodPlanner, target_time: float,
    locked_rotation: NDArray[np.float64],
) -> Pose:
    """Point-0 position at target_time, with constant world orientation."""
    pose = planner.get_hoop_pose(target_time, 0).copy()
    pose[:3, :3] = locked_rotation
    return Pose(pose)


def plan_fine_step(
    planner: RodPlanner,
    kinematics: Kinematics,
    sent_time: float,
    starting_angles: JointConfig,
    current_pose: Pose,
    locked_rotation: NDArray[np.float64],
    *,
    lead_time_bias: float,
) -> tuple[float, Pose, JointConfig]:
    """Predict a short pose move, keeping the wrist branch and rotation.

    Does not perform expensive sampled moving-obstacle collision search.
    Kinematics still filters unreachable, out-of-limits and invalid endpoint
    poses. Joint and Cartesian step bounds are checked before dispatch.
    """
    arrival = sent_time + max(0.10, control.MOVE_OVERHEAD + lead_time_bias)
    for _ in range(C_FINE_MAX_ESTIMATES):
        target_pose = tracking_pose(planner, arrival, locked_rotation)
        target_angles = kinematics.choose_joint_config(
            target_pose, starting_angles
        )
        check_wrist_bend(target_angles)
        max_change = float(np.max(np.abs(target_angles - starting_angles)))
        if max_change > C_FINE_MAX_JOINT_STEP:
            raise NoJointConfigError(
                "C fine tracking: joint step too large "
                f"({math.degrees(max_change):.1f} deg > "
                f"{math.degrees(C_FINE_MAX_JOINT_STEP):.0f} deg)."
            )
        displacement = float(np.linalg.norm(
            target_pose[:3, 3] - current_pose[:3, 3]
        ))
        if displacement > C_FINE_MAX_CENTER_STEP:
            raise NoJointConfigError(
                "C fine tracking: target step too large "
                f"({displacement * 1000:.1f} mm > "
                f"{C_FINE_MAX_CENTER_STEP * 1000:.0f} mm); "
                "cannot follow with sufficiently small steps."
            )
        estimated_motion_time = control.get_move_time(
            starting_angles, target_angles, kinematics.joint_speeds
        )
        next_arrival = sent_time + max(
            0.10, control.get_lead_time(estimated_motion_time) + lead_time_bias
        )
        if abs(next_arrival - arrival) <= C_FINE_ARRIVAL_TOLERANCE:
            return arrival, target_pose, target_angles
        arrival = next_arrival
    raise NoJointConfigError(
        "C fine tracking: arrival estimate did not converge; "
        "no command sent."
    )
