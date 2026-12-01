"""Checks the measured-envelope collision layer without physical hardware."""

import numpy as np
import pytest

from hoop_guide.collision import ADAPTER_HEIGHT
from hoop_guide.collision import COLLISION_MARGIN
from hoop_guide.collision import CollisionCheck
from hoop_guide.collision import CollisionModelNotReady
from hoop_guide.collision import CollisionWorld
from hoop_guide.collision import _segment_aabb_distance
from hoop_guide.collision import _segment_distance
from hoop_guide.estimation import TableMotion
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose


class FakeGeometry:
    """Six short links whose position depends on the first joint angle."""

    def get_link_points(self, angles):
        return self.get_collision_geometry(angles)[0]

    def get_collision_geometry(self, angles):
        translation = float(angles[0])
        points = np.column_stack(
            [translation + np.arange(6) * 0.025,
             np.zeros(6), np.full(6, 0.35)]
        )
        flange = np.eye(4)
        flange[:3, 3] = points[-1]
        return Points3D(points), Pose(flange)


WORLD = CollisionWorld(PlatePose(0.55, 0.0, 0.0), 0.35, Puzzle.A1)


def _angles(first):
    return JointConfig(np.array([first, 0, 0, 0, 0, 0], dtype=np.float64))


def test_unverified_geometry_fails_closed():
    with pytest.raises(CollisionModelNotReady, match="not lab-verified"):
        CollisionCheck(FakeGeometry()).first_collision(_angles(0), WORLD)


def test_robot_far_from_obstacles_is_clear():
    assert CollisionCheck(FakeGeometry(), is_verified=True).first_collision(
        _angles(0), WORLD
    ) is None


def test_robot_link_intersects_plate():
    reason = CollisionCheck(FakeGeometry(), is_verified=True).first_collision(
        _angles(0.52), WORLD
    )
    assert reason is not None and "plate" in reason


def test_robot_link_intersects_rod_above_plate():
    world = CollisionWorld(PlatePose(0.55, 0.0, 0.0), 0.20, Puzzle.A1)
    reason = CollisionCheck(FakeGeometry(), is_verified=True).first_collision(
        _angles(0.52), world
    )
    assert reason is not None and "rod" in reason


def test_robot_link_intersects_table():
    class LowGeometry(FakeGeometry):
        def get_collision_geometry(self, angles):
            joints, flange = super().get_collision_geometry(angles)
            joints[:, 2] = 0.005
            flange[2, 3] = 0.005
            return joints, flange

    reason = CollisionCheck(LowGeometry(), is_verified=True).first_collision(
        _angles(0), WORLD
    )
    assert reason is not None and "table" in reason


def test_transition_rejects_middle_collision_with_clear_endpoints():
    check = CollisionCheck(FakeGeometry(), is_verified=True)
    assert check.first_collision(_angles(0), WORLD) is None
    assert check.first_collision(_angles(1.0), WORLD) is None

    reason = check.transition_collision(_angles(0), _angles(1.0), WORLD)

    assert reason is not None and "path" in reason and "plate" in reason


def test_moving_plate_is_evaluated_at_each_path_sample():
    moving = TableMotion(
        0.0, 0.0, np.pi / 2, 0.0, PlatePose(0.55, 0.0, 0.0)
    )
    world = CollisionWorld(
        PlatePose(0.55, 0.0, 0.0), 0.35, Puzzle.A1,
        motion=moving, start_time=0.0, end_time=1.0,
    )
    at_start = world.pose_at(0.0)
    at_end = world.pose_at(1.0)
    assert at_start.x == pytest.approx(0.55)
    assert at_end.x == pytest.approx(0.0, abs=1e-12)
    assert at_end.y == pytest.approx(0.55)


def test_no_independent_j6_sphere_and_adapter_is_on_flange_axis():
    points, flange = FakeGeometry().get_collision_geometry(_angles(0))
    bodies = CollisionCheck._robot_bodies(points, flange)
    assert len(bodies) == 12
    assert not any(body.name == "joint J6" for body in bodies)
    adapter = next(body for body in bodies if body.name == "adapter")
    assert np.linalg.norm(adapter.end - adapter.start) == pytest.approx(
        ADAPTER_HEIGHT
    )


def test_segment_aabb_distance_detects_intersection_and_separation():
    lower = np.array([-1., -1., -1.])
    upper = np.array([1., 1., 1.])
    assert _segment_aabb_distance(
        np.array([-2., 0., 0.]), np.array([2., 0., 0.]), lower, upper
    ) == pytest.approx(0)
    assert _segment_aabb_distance(
        np.array([-2., 2., 0.]), np.array([2., 2., 0.]), lower, upper
    ) == pytest.approx(1.0)


def test_segment_distance_supports_crossing_and_parallel_segments():
    assert _segment_distance(
        np.array([-1., 0., 0.]), np.array([1., 0., 0.]),
        np.array([0., -1., 0.]), np.array([0., 1., 0.]),
    ) == pytest.approx(0.0)
    assert _segment_distance(
        np.array([-1., 0., 0.]), np.array([1., 0., 0.]),
        np.array([-1., 1., 0.]), np.array([1., 1., 0.]),
    ) == pytest.approx(1.0)
    assert _segment_distance(
        np.array([0., 0., 0.]), np.array([1., 0., 0.]),
        np.array([2., 0., 0.]), np.array([3., 0., 0.]),
    ) == pytest.approx(1.0)


def test_plate_clearance_uses_extra_margin():
    assert COLLISION_MARGIN > 0

class FakeMotionRobot(FakeGeometry):
    is_real = True

    def __init__(self, candidates):
        self._candidates = candidates
        self.commands = []

    def get_joint_angles(self):
        return _angles(0.0)

    def get_ik_options(self, flange_pose):
        return self._candidates

    def is_in_limits(self, angles):
        return True

    def set_joint_angles(self, angles):
        self.commands.append(angles)


def test_planning_filters_whole_joint_paths_before_command():
    from hoop_guide.planning import Planning

    unsafe = _angles(1.0)  # Final is clear, middle cuts through plate.
    safe = _angles(0.0)
    robot = FakeMotionRobot([unsafe, safe])
    planner = Planning(robot)
    planner.collision_check = CollisionCheck(robot, is_verified=True)
    planner.set_collision_world(WORLD)

    planner.move_to_ik(Pose(np.eye(4)))

    assert len(robot.commands) == 1
    np.testing.assert_allclose(robot.commands[0], safe)


def test_real_motion_without_plate_pose_sends_nothing():
    from hoop_guide.planning import NoJointConfigError
    from hoop_guide.planning import Planning

    robot = FakeMotionRobot([_angles(0.0)])
    planner = Planning(robot)

    with pytest.raises(NoJointConfigError, match="Plate pose"):
        planner.move_to_ik(Pose(np.eye(4)))
    assert robot.commands == []


def test_unverified_real_motion_with_plate_pose_sends_nothing():
    from hoop_guide.planning import NoJointConfigError
    from hoop_guide.planning import Planning

    robot = FakeMotionRobot([_angles(0.0)])
    planner = Planning(robot)
    planner.set_collision_world(WORLD)

    with pytest.raises(NoJointConfigError, match="not lab-verified"):
        planner.move_to_ik(Pose(np.eye(4)))
    assert robot.commands == []


def test_invalid_predicted_motion_interval_reports_times():
    motion = TableMotion(
        0.0, 0.0, 0.2, 0.0, PlatePose(0.55, 0.0, 0.0)
    )
    world = CollisionWorld(
        PlatePose(0.55, 0.0, 0.0), 0.35, Puzzle.A1,
        motion=motion, start_time=10.4, end_time=10.2,
    )

    with pytest.raises(CollisionModelNotReady, match="start=10.4.*end=10.2"):
        world.pose_at(0.5)


def test_real_move_is_blocked_if_arrival_expires_during_collision_check(
    monkeypatch,
):
    from hoop_guide import planning
    from hoop_guide.planning import CollisionSetupError
    from hoop_guide.planning import Planning

    robot = FakeMotionRobot([_angles(0.0)])
    planner = Planning(robot)
    planner.collision_check = CollisionCheck(robot, is_verified=True)
    motion = TableMotion(0.55, 0.0, 0.2, 0.0, WORLD.plate)
    planner.set_collision_world(
        CollisionWorld(
            WORLD.plate, WORLD.plate_top_z, Puzzle.A1,
            motion=motion, start_time=9.0, end_time=10.0,
        )
    )
    monkeypatch.setattr(planning.time, "monotonic", lambda: 10.1)

    with pytest.raises(CollisionSetupError, match="expired during"):
        planner.move_to_ik(Pose(np.eye(4)))

    assert robot.commands == []
