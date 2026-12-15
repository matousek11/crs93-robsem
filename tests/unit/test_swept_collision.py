import math

import numpy as np
import pytest

from hoop_guide.collision import ARM_RADIUS
from hoop_guide.collision import HOOP_OUTER_RADIUS
from hoop_guide.collision import ROD_CLEARANCE
from hoop_guide.collision import WRIST_RADIUS
from hoop_guide.models.hoop_mount import HOOP_INNER_RADIUS
from hoop_guide.swept_collision import ADDITIONAL_CLEARANCE
from hoop_guide.swept_collision import HANDLE_RADIUS
from hoop_guide.swept_collision import ROD_HALF_DIAGONAL
from hoop_guide.swept_collision import ROD_SAMPLE_ALLOWANCE
from hoop_guide.swept_collision import get_configuration_clearance
from hoop_guide.swept_collision import get_move_clearance
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

ROD_WIDENING = ROD_HALF_DIAGONAL + ROD_SAMPLE_ALLOWANCE + ADDITIONAL_CLEARANCE
# Joints 4 to 6 along the robot x axis at 1 m height, joints 1 to 3 far off.
LINK_POINTS = Points3D(
    np.array(
        [
            [5.0, 5.0, 5.0],
            [5.0, 5.0, 5.0],
            [5.0, 5.0, 5.0],
            [0.0, 0.0, 1.0],
            [0.3, 0.0, 1.0],
            [0.4, 0.0, 1.0],
        ]
    )
)
# The hoop far from the links, its axis along the robot z axis.
HOOP_POSE = Pose(np.eye(4))
HOOP_POSE[:3, 3] = (2.0, 0.0, 0.0)


def vertical_rod(x, y, z=0.0):
    """Rod points 5 mm apart along the robot z axis about z [m]."""
    heights = np.arange(-0.1, 0.1001, 0.005) + z
    return Points3D(
        np.column_stack((np.full_like(heights, x), [y] * len(heights), heights))
    )


def test_rod_far_from_everything_has_a_large_clearance():
    clearance = get_configuration_clearance(
        LINK_POINTS, HOOP_POSE, vertical_rod(-3.0, 0.0)
    )

    assert clearance > 1.0


def test_rod_through_the_hoop_center_is_clear_up_to_the_handle():
    clearance = get_configuration_clearance(
        LINK_POINTS, HOOP_POSE, vertical_rod(2.0, 0.0)
    )

    assert clearance == pytest.approx(
        HOOP_OUTER_RADIUS - HANDLE_RADIUS - ROD_WIDENING
    )


@pytest.mark.parametrize(
    "rod_points",
    [
        vertical_rod(2.0 + HOOP_INNER_RADIUS, 0.0),
        vertical_rod(2.08, 0.0),
        vertical_rod(0.15, 0.0, z=1.0),
        vertical_rod(0.35, 0.0, z=1.0),
    ],
    ids=["ring", "handle", "link 4", "flange"],
)
def test_rod_at_a_part_has_a_negative_clearance(rod_points):
    clearance = get_configuration_clearance(LINK_POINTS, HOOP_POSE, rod_points)

    assert clearance < 0.0


def test_rod_beside_link_4_is_clear_by_its_distance_less_the_radii():
    distance = 0.2  # from the axis of link 4, beyond the wrist ball [m]
    rod_points = vertical_rod(0.0, distance, z=1.0)

    clearance = get_configuration_clearance(LINK_POINTS, HOOP_POSE, rod_points)

    assert clearance == pytest.approx(distance - ARM_RADIUS - ROD_WIDENING)


def test_rod_in_the_ball_of_the_wrist_has_a_negative_clearance():
    rod_points = vertical_rod(0.3, WRIST_RADIUS, z=1.0)

    clearance = get_configuration_clearance(LINK_POINTS, HOOP_POSE, rod_points)

    assert clearance == pytest.approx(-ROD_CLEARANCE)


def test_link_points_of_another_shape_raise():
    with pytest.raises(ValueError, match="6 link points"):
        get_configuration_clearance(
            Points3D(LINK_POINTS[:5]), HOOP_POSE, vertical_rod(-3.0, 0.0)
        )


class PointKinematics:
    """Robot that is one point at the first three joint angles [m]."""

    def get_rod_clearance(self, joint_config, rod_points):
        return float(
            np.min(np.linalg.norm(rod_points - joint_config[:3], axis=1))
        )


def joints_at(x):
    return JointConfig(np.array([x, 0.0, 0.0, 0.0, 0.0, 0.0]))


def test_move_through_the_rod_midway_has_a_negative_clearance():
    clearance = get_move_clearance(
        PointKinematics(),
        joints_at(-1.0),
        joints_at(1.0),
        start_time=0.0,
        end_time=0.1,
        get_rod_points=lambda time: Points3D(np.array([[0.0, 0.0, 0.0]])),
    )

    assert clearance <= 0.0


def test_move_past_the_rod_has_its_smallest_distance():
    clearance = get_move_clearance(
        PointKinematics(),
        joints_at(-1.0),
        joints_at(1.0),
        start_time=0.0,
        end_time=0.1,
        get_rod_points=lambda time: Points3D(np.array([[0.0, 0.5, 0.0]])),
    )

    assert clearance == pytest.approx(0.5)


def test_standing_robot_hit_by_the_rod_midway_has_no_clearance():
    # The rod passes the robot at 0.8 s, a sample of the move.
    def rod_passing_by(time):
        return Points3D(np.array([[time - 0.8, 0.0, 0.0]]))

    clearance = get_move_clearance(
        PointKinematics(),
        joints_at(0.0),
        joints_at(0.0),
        start_time=0.0,
        end_time=1.6,
        get_rod_points=rod_passing_by,
    )

    assert clearance == pytest.approx(0.0, abs=1e-9)


def test_move_that_ends_before_it_starts_raises():
    with pytest.raises(ValueError, match="before it starts"):
        get_move_clearance(
            PointKinematics(),
            joints_at(0.0),
            joints_at(0.0),
            start_time=1.0,
            end_time=0.0,
            get_rod_points=lambda time: Points3D(np.array([[0.0, 0.0, 0.0]])),
        )


def test_move_clearance_of_a_point_move_is_its_only_sample():
    clearance = get_move_clearance(
        PointKinematics(),
        joints_at(0.0),
        joints_at(0.0),
        start_time=0.0,
        end_time=0.0,
        get_rod_points=lambda time: Points3D(np.array([[0.0, 0.0, math.pi]])),
    )

    assert clearance == pytest.approx(math.pi)
