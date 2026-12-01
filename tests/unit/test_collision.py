import math

import numpy as np
import pytest

from hoop_guide.collision import ARM_RADIUS
from hoop_guide.collision import FLANGE_RADIUS
from hoop_guide.collision import HOOP_OUTER_RADIUS
from hoop_guide.collision import MIN_HEIGHT
from hoop_guide.collision import ROD_CLEARANCE
from hoop_guide.collision import WRIST_LINK_INDEX
from hoop_guide.collision import WRIST_RADIUS
from hoop_guide.collision import CollisionCheck
from hoop_guide.collision import get_lowest_hoop_height
from hoop_guide.collision import is_clear_of_rod
from hoop_guide.models.hoop_mount import GRIP_TO_HOOP_CENTER
from hoop_guide.models.hoop_mount import HOOP_THICKNESS
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

JOINT_CONFIG = JointConfig(np.zeros(6))
HIGH = 0.5  # [m]


class FakeRobot:
    """Joints high above the table, one of them at a chosen height."""

    def __init__(self, low_point_index=None, low_point_height=HIGH):
        self._low_point_index = low_point_index
        self._low_point_height = low_point_height
        self.joint_configs = []

    def get_link_points(self, joint_config):
        self.joint_configs.append(joint_config)
        points = np.full((6, 3), HIGH)
        if self._low_point_index is not None:
            points[self._low_point_index, 2] = self._low_point_height
        return Points3D(points)


def hoop_pose(height, tilt=0.0):
    """Hoop at a height, its axis tilted from vertical about the x axis."""
    pose = np.eye(4)
    cosine, sine = math.cos(tilt), math.sin(tilt)
    pose[:3, :3] = [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]]
    pose[2, 3] = height
    return Pose(pose)


def test_robot_and_hoop_high_above_the_table_are_free():
    check = CollisionCheck(FakeRobot())

    assert check.is_free(JOINT_CONFIG, hoop_pose(HIGH))


def test_check_asks_for_the_joints_of_the_given_config():
    robot = FakeRobot()

    CollisionCheck(robot).is_free(JOINT_CONFIG, hoop_pose(HIGH))

    np.testing.assert_allclose(robot.joint_configs[0], JOINT_CONFIG)


@pytest.mark.parametrize(
    ("low_point_index", "radius"),
    [(2, ARM_RADIUS), (5, FLANGE_RADIUS)],
    ids=["arm_joint", "flange"],
)
@pytest.mark.parametrize(
    ("below", "expected"),
    [(0.001, False), (-0.001, True)],
    ids=["just_below", "just_above"],
)
def test_point_of_the_robot_with_its_radius_must_stay_above_the_table(
    low_point_index, radius, below, expected
):
    robot = FakeRobot(low_point_index, MIN_HEIGHT + radius - below)

    assert CollisionCheck(robot).is_free(JOINT_CONFIG, hoop_pose(HIGH)) is (
        expected
    )


def test_hoop_below_the_table_is_not_free():
    check = CollisionCheck(FakeRobot())

    assert not check.is_free(JOINT_CONFIG, hoop_pose(MIN_HEIGHT))


@pytest.mark.parametrize(
    ("tilt", "below_center"),
    [
        (0.0, HOOP_THICKNESS / 2),
        (math.pi / 2, HOOP_OUTER_RADIUS),
        (
            math.pi / 6,
            HOOP_OUTER_RADIUS * 0.5 + HOOP_THICKNESS / 2 * math.sqrt(3) / 2,
        ),
    ],
    ids=["level", "upright", "tilted"],
)
def test_lowest_point_of_the_hoop_depends_on_its_tilt(tilt, below_center):
    lowest = get_lowest_hoop_height(hoop_pose(0.2, tilt))

    assert lowest == pytest.approx(0.2 - below_center)


ROD_CLEAR_HOOP = Pose(np.eye(4))
# Just beyond the clearance from the outer edge of the ring [m].
BESIDE_RING = HOOP_OUTER_RADIUS + ROD_CLEARANCE + 0.001
# Just beyond the clearance from the side of the ring [m].
BEFORE_RING = HOOP_THICKNESS / 2 + ROD_CLEARANCE + 0.001


@pytest.mark.parametrize(
    ("rod_point", "is_clear"),
    [
        ((0.0, 0.0, 0.0), True),
        ((0.0, 0.0, 0.05), True),
        ((0.0, -0.032, 0.0), False),
        ((0.0, -BESIDE_RING, 0.0), True),
        ((0.0, -0.032, BEFORE_RING), True),
        ((0.1, 0.0, 0.0), False),
        ((0.1, 0.0, BEFORE_RING), True),
        ((GRIP_TO_HOOP_CENTER + ROD_CLEARANCE + 0.001, 0.0, 0.0), True),
    ],
    ids=[
        "hoop_center",
        "on_the_axis_before_the_hoop",
        "on_the_ring",
        "beside_the_ring",
        "before_the_ring",
        "on_the_handle",
        "before_the_handle",
        "beyond_the_grip",
    ],
)
def test_rod_point_is_clear_only_away_from_the_ring_and_the_handle(
    rod_point, is_clear
):
    rod_points = Points3D(np.array([(0.0, 0.0, 0.3), rod_point]))

    assert is_clear_of_rod(ROD_CLEAR_HOOP, rod_points) is is_clear


def test_rod_clearance_is_checked_in_the_hoop_frame():
    # Hoop at (0.4, 0, 0.2), its axis along the robot x axis, its handle
    # along the robot y axis.
    turned_hoop = Pose(
        np.array(
            [
                [0.0, 0.0, 1.0, 0.4],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.2],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    )
    on_the_handle = Points3D(np.array([(0.4, 0.1, 0.2)]))
    on_the_axis = Points3D(np.array([(0.45, 0.0, 0.2)]))

    assert not is_clear_of_rod(turned_hoop, on_the_handle)
    assert is_clear_of_rod(turned_hoop, on_the_axis)


WRIST_CENTER = np.array([0.4, 0.1, 0.3])


class WristAtCenter:
    """Robot whose joint 5 is at WRIST_CENTER, the other joints far away."""

    def get_link_points(self, joint_config):
        points = np.full((6, 3), 5.0)
        points[WRIST_LINK_INDEX] = WRIST_CENTER
        return Points3D(points)


@pytest.mark.parametrize(
    ("distance", "is_clear"),
    [
        (WRIST_RADIUS + ROD_CLEARANCE + 0.001, True),
        (WRIST_RADIUS + ROD_CLEARANCE - 0.001, False),
        (0.0, False),
    ],
    ids=["just_outside", "just_inside", "at_the_center"],
)
def test_wrist_is_clear_only_with_the_rod_outside_its_ball(distance, is_clear):
    direction = np.array([0.6, 0.0, -0.8])
    rod_points = Points3D(
        np.array([WRIST_CENTER + 1.0, WRIST_CENTER + distance * direction])
    )

    check = CollisionCheck(WristAtCenter())

    assert check.is_wrist_clear_of_rod(JOINT_CONFIG, rod_points) is is_clear
