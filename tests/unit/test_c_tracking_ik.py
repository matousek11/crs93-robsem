"""IK continuity constraints carried over from the alternate robot branch."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from hoop_guide.planning import C_TRACK_MAX_ROLL
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import Planning
from hoop_guide.types import JointConfig
from hoop_guide.types import Pose


def config(*, joint4=0.0, joint5=-1.0, joint6=0.0):
    return JointConfig(np.array([0.0, 0.0, 0.0, joint4, joint5, joint6]))


def fake_planning(options):
    instance = object.__new__(Planning)
    instance.robot = SimpleNamespace(
        get_ik_options=lambda flange: options,
        is_in_limits=lambda q: True,
    )
    instance.hoop_mount = SimpleNamespace(to_flange_pose=lambda hoop: hoop)
    instance.collision_check = SimpleNamespace(is_free=lambda q, hoop: True)
    return instance


def test_prefers_same_ik_branch_instead_of_wrist_roll_flip():
    current = config(joint6=0.05)
    bad = config(joint6=math.radians(179))
    good = config(joint6=0.12)
    ik = fake_planning([bad, good])
    chosen = ik.choose_tracking_joint_config(
        Pose(np.eye(4)), current, max_joint_step=math.radians(15)
    )
    assert np.array_equal(chosen, good)


def test_roll_limit_is_applied_to_joint_four_and_six():
    start = config(joint6=math.radians(169))
    target = config(joint6=math.radians(171))
    ik = fake_planning([target])
    with pytest.raises(NoJointConfigError, match="no continuous IK branch"):
        ik.choose_tracking_joint_config(
            Pose(np.eye(4)), start, max_joint_step=math.radians(15)
        )
    assert C_TRACK_MAX_ROLL == pytest.approx(math.radians(170))


def test_ik_step_limit_keeps_large_joint_jump_out():
    current = config()
    ik = fake_planning([config(joint4=math.radians(45))])
    with pytest.raises(NoJointConfigError, match="no continuous IK branch"):
        ik.choose_tracking_joint_config(
            Pose(np.eye(4)), current, max_joint_step=math.radians(15)
        )
