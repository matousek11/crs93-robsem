import pickle

import numpy as np

from hoop_guide.hardware.robot import Robot
from hoop_guide.types import Pose

# Flange pose in front of the robot, pointing down, within reach.
FLANGE_POSE = Pose(
    np.array(
        [
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.3],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
)


def sorted_rows(joint_configs):
    """ctu_crs returns the joint configurations in a changing order."""
    rounded = np.round(np.array(joint_configs), 6) + 0.0
    return rounded[np.lexsort(rounded.T[::-1])]


def test_copy_sent_to_another_process_is_virtual_and_computes_the_same():
    robot = Robot("crs93", is_real=False)

    robot_copy = pickle.loads(pickle.dumps(robot))  # noqa: S301

    assert not robot_copy.is_real
    assert robot_copy.name == robot.name
    ik_options = sorted_rows(robot.get_ik_options(FLANGE_POSE))
    assert len(ik_options) > 0
    np.testing.assert_allclose(
        sorted_rows(robot_copy.get_ik_options(FLANGE_POSE)),
        ik_options,
        atol=1e-9,
    )
