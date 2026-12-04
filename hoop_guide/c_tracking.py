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
C_FINE_DAMPING = 0.65  # stabilize time/pose iteration near a moving target


def tracking_pose(
    planner: RodPlanner, target_time: float,
    locked_rotation: NDArray[np.float64],
) -> Pose:
    """Point-0 position at target_time, with constant world orientation."""
    pose = planner.get_hoop_pose(target_time, 0).copy()
    pose[:3, :3] = locked_rotation
    return Pose(pose)


def _bounded_pose(
    desired: Pose, current: Pose,
) -> tuple[Pose, float, bool]:
    """Move toward the predicted center, never more than 20 mm in one step.

    If the predicted point is too far, this is a CATCH-UP step rather than
    an exact arrival at point 0; the camera synchronization check separately
    confirms when the actual center reaches point 0. No large jump is sent.
    """
    pose = Pose(desired.copy())
    delta = desired[:3, 3] - current[:3, 3]
    distance = float(np.linalg.norm(delta))
    clipped = distance > C_FINE_MAX_CENTER_STEP
    if clipped:
        pose[:3, 3] = current[:3, 3] + (
            C_FINE_MAX_CENTER_STEP / distance
        ) * delta
    return pose, distance, clipped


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
    """Predict a quick, continuous, at-most-20-mm point-0 tracking move.

    Adapted from the alternate branch's nearest-IK/arrival-time method:
    predict plate pose at ARRIVAL, choose a nearby valid IK branch, update
    arrival from the measured robot move-time model, then repeat. Unlike the
    old fine follower, a >20 mm gap causes a bounded catch-up move, not an
    immediate stop. It never allows an abrupt joint change or wrist flip.
    """
    arrival = sent_time + max(0.10, control.MOVE_OVERHEAD + lead_time_bias)
    last_residual = float("inf")
    for _ in range(C_FINE_MAX_ESTIMATES):
        desired = tracking_pose(planner, arrival, locked_rotation)
        target_pose, _distance, _clipped = _bounded_pose(desired, current_pose)
        select_continuous = getattr(
            kinematics, "choose_tracking_joint_config", None
        )
        if select_continuous is None:
            # Keep fake/virtual kinematics compatible with unit tests.
            target_angles = kinematics.choose_joint_config(
                target_pose, starting_angles
            )
        else:
            target_angles = select_continuous(
                target_pose, starting_angles,
                max_joint_step=C_FINE_MAX_JOINT_STEP,
            )
        check_wrist_bend(target_angles)
        max_change = float(np.max(np.abs(target_angles - starting_angles)))
        if max_change > C_FINE_MAX_JOINT_STEP:
            raise NoJointConfigError(
                "C fine tracking: joint step too large "
                f"({math.degrees(max_change):.1f} deg > "
                f"{math.degrees(C_FINE_MAX_JOINT_STEP):.0f} deg)."
            )
        estimated_motion_time = control.get_move_time(
            starting_angles, target_angles, kinematics.joint_speeds
        )
        proposed_arrival = sent_time + max(
            0.10,
            control.get_lead_time(estimated_motion_time) + lead_time_bias,
        )
        last_residual = proposed_arrival - arrival
        if abs(last_residual) <= C_FINE_ARRIVAL_TOLERANCE:
            return arrival, target_pose, target_angles
        arrival += C_FINE_DAMPING * last_residual
    raise NoJointConfigError(
        "C fine tracking: arrival estimate did not converge "
        f"(residual {last_residual:+.3f} s); no command sent."
    )
