"""Regression: returned joint angles must solve the returned target pose."""

import numpy as np
import pytest

from hoop_guide.planning import HoopTurn
from hoop_guide.planning import plan_step
from hoop_guide.types import JointConfig
from hoop_guide.types import JointSpeeds
from hoop_guide.types import Pose


class MovingTarget:
    def get_hoop_pose(self, target_time, index, hoop_turn=None):
        del index, hoop_turn
        pose = np.eye(4)
        pose[0, 3] = 0.8 * target_time
        pose[2, 3] = 0.5
        return Pose(pose)


class PoseDependentIK:
    @property
    def joint_speeds(self):
        return JointSpeeds(np.array([0.5, 1, 1, 1, 1, 1.0]))

    def choose_joint_config(self, pose, start):
        del start
        return JointConfig(np.array([pose[0, 3], 0, 0, 0, 1, 0]))


def test_nonconvergent_arrival_returns_matching_pose_and_ik():
    start = JointConfig(np.array([0, 0, 0, 0, 1, 0], dtype=float))
    step = plan_step(
        MovingTarget(), PoseDependentIK(), 0, 0.0, start,
        hoop_turn=HoopTurn(), can_flip=True,
    )
    # Deliberately slow kinematics make the four arrival estimates diverge.
    assert step.arrival_time > 2.0
    assert step.joint_angles[0] == pytest.approx(step.hoop_pose[0, 3])
