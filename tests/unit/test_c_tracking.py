"""Tests for Puzzle C fixed-orientation short-step planner."""

import math

import numpy as np
import pytest

from hoop_guide.c_tracking import C_FINE_MAX_CENTER_STEP
from hoop_guide.c_tracking import plan_fine_step
from hoop_guide.c_tracking import tracking_pose
from hoop_guide.planning import NoJointConfigError
from hoop_guide.types import JointConfig
from hoop_guide.types import JointSpeeds
from hoop_guide.types import Pose


class MovingPoint:
    def __init__(self, *, angular_velocity=0.225, radius=0.07):
        self.angular_velocity = angular_velocity
        self.radius = radius

    def get_hoop_pose(self, target_time, index):
        assert index == 0
        heading = self.angular_velocity * target_time
        pose = np.eye(4)
        pose[:3, :3] = [
            [math.cos(heading), -math.sin(heading), 0.0],
            [math.sin(heading), math.cos(heading), 0.0],
            [0.0, 0.0, 1.0],
        ]
        pose[:3, 3] = [
            0.4 + self.radius * math.cos(heading),
            0.03 + self.radius * math.sin(heading),
            0.3,
        ]
        return Pose(pose)


class Kinematics:
    @property
    def joint_speeds(self):
        return JointSpeeds(np.ones(6))

    def choose_joint_config(self, hoop_pose, joint_angles):
        return JointConfig(np.r_[hoop_pose[:3, 3], 0.0, -1.0, 0.0])


def test_c_tracking_keeps_world_orientation_while_center_rotates():
    planner = MovingPoint()
    locked = np.eye(3)
    at_zero = tracking_pose(planner, 0.0, locked)
    at_three = tracking_pose(planner, 3.0, locked)
    assert np.allclose(at_three[:3, :3], locked)
    assert np.linalg.norm(at_three[:3, 3] - at_zero[:3, 3]) > 0.04


def test_c_tracking_predicts_short_step_without_wrist_rotation():
    planner = MovingPoint()
    current = tracking_pose(planner, 0.0, np.eye(3))
    q = Kinematics().choose_joint_config(current, JointConfig(np.zeros(6)))
    arrival, pose, target = plan_fine_step(
        planner, Kinematics(), 0.0, q, current, np.eye(3),
        lead_time_bias=0.0,
    )
    assert 0.30 < arrival < 0.60
    assert np.allclose(pose[:3, :3], np.eye(3))
    assert np.linalg.norm(pose[:3, 3] - current[:3, 3]) < C_FINE_MAX_CENTER_STEP
    assert target[5] == pytest.approx(q[5])


def test_c_tracking_limits_catch_up_step_to_20_mm():
    """Large moving-target lag is broken into small, valid catch-up steps."""
    planner = MovingPoint(angular_velocity=2.0, radius=0.2)
    current = tracking_pose(planner, 0.0, np.eye(3))
    q = Kinematics().choose_joint_config(current, JointConfig(np.zeros(6)))
    arrival, pose, _ = plan_fine_step(
        planner, Kinematics(), 0.0, q, current, np.eye(3),
        lead_time_bias=0.0,
    )
    assert 0.1 < arrival < 1.0
    assert np.linalg.norm(pose[:3, 3] - current[:3, 3]) == pytest.approx(
        C_FINE_MAX_CENTER_STEP
    )
    assert np.linalg.norm(
        planner.get_hoop_pose(arrival, 0)[:3, 3] - current[:3, 3]
    ) > C_FINE_MAX_CENTER_STEP


def test_c_tracking_uses_continuous_ik_selection_when_available():
    class ContinuousIK(Kinematics):
        def __init__(self):
            self.selection_calls = 0

        def choose_joint_config(self, hoop_pose, joint_angles):
            raise AssertionError("Should use continuous tracking IK instead")

        def choose_tracking_joint_config(
            self, hoop_pose, joint_angles, *, max_joint_step
        ):
            self.selection_calls += 1
            assert max_joint_step == pytest.approx(math.radians(15))
            return JointConfig(np.r_[hoop_pose[:3, 3], 0.0, -1.0, 0.0])

    planner = MovingPoint()
    current = tracking_pose(planner, 0.0, np.eye(3))
    kin = ContinuousIK()
    q = JointConfig(np.r_[current[:3, 3], 0.0, -1.0, 0.0])
    plan_fine_step(planner, kin, 0.0, q, current, np.eye(3),
                   lead_time_bias=0.0)
    assert kin.selection_calls >= 1


def test_c_tracking_rejects_wrist_flip_even_if_pose_reachable():
    class JumpingKinematics(Kinematics):
        def choose_joint_config(self, hoop_pose, joint_angles):
            q = super().choose_joint_config(hoop_pose, joint_angles).copy()
            q[5] += math.pi
            return JointConfig(q)

    planner = MovingPoint()
    current = tracking_pose(planner, 0.0, np.eye(3))
    q = Kinematics().choose_joint_config(current, JointConfig(np.zeros(6)))
    with pytest.raises(NoJointConfigError, match="joint step too large"):
        plan_fine_step(
            planner, JumpingKinematics(), 0.0, q, current, np.eye(3),
            lead_time_bias=0.0,
        )
