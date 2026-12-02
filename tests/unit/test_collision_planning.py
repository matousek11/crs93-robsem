"""Offline collision filtering has no effect on ordinary robot commands."""

import numpy as np
import pytest

from hoop_guide import collision_planning
from hoop_guide.collision_geometry import CollisionObservation
from hoop_guide.collision_planning import CollisionInterval
from hoop_guide.collision_planning import CollisionResult
from hoop_guide.collision_planning import CollisionScene
from hoop_guide.collision_planning import CollisionStats
from hoop_guide.collision_planning import check_candidate_transition
from hoop_guide.estimation import TableMotion
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import Planning
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig
from hoop_guide.types import JointSpeeds
from hoop_guide.types import Points3D
from hoop_guide.types import Pose


class FakeRobot:
    def __init__(self):
        self.options = [
            JointConfig(np.array([0.1, 0, 0, 0, 0.4, 0])),
            JointConfig(np.array([0.4, 0, 0, 0, 0.4, 0])),
        ]
        self.commands = []

    @property
    def joint_speeds(self):
        return JointSpeeds(np.ones(6))

    @property
    def joint_limits(self):
        return JointConfig(-np.ones(6)), JointConfig(np.ones(6))

    def get_joint_angles(self):
        return JointConfig(np.zeros(6))

    def set_joint_angles(self, config):
        self.commands.append(config)

    def get_ik_options(self, pose):
        return self.options

    def is_in_limits(self, config):
        return bool(np.all(np.abs(config) <= 1))

    def get_link_points(self, config):
        return Points3D(np.full((6, 3), 0.5))

    def get_fk_pos(self):
        return Pose(np.eye(4))

    def is_in_motion(self):
        return False


def _context(stats=None):
    plate = PlatePose(0.45, 0, 0)
    motion = TableMotion(0.45, 0, 0.0, 10.0, plate)
    return CollisionInterval(
        CollisionScene(motion, 0.07, Puzzle.A1, stats), 10, 11
    )


def test_checks_full_transition_and_exits_early(monkeypatch):
    seen_headings = []

    def fake_check(config, plate, top, puzzle):
        seen_headings.append(plate.heading)
        return CollisionObservation(
            len(seen_headings) == 3, "J4-J5", "rod", 0.0
        )

    monkeypatch.setattr(collision_planning, "check_robot_collision", fake_check)
    stats = CollisionStats()
    result = check_candidate_transition(
        JointConfig(np.zeros(6)),
        JointConfig(np.array([0.2, 0, 0, 0, 0, 0])),
        _context(stats),
    )
    assert result.collision is not None
    assert result.samples_checked == 3
    assert result.fraction == pytest.approx(2 / 5)
    assert stats.candidates == stats.rejected == 1
    assert stats.samples == 3


def test_rejects_reversed_virtual_time():
    interval = _context()
    reversed_interval = CollisionInterval(interval.scene, 20.0, 19.0)
    with pytest.raises(ValueError, match="precedes"):
        check_candidate_transition(
            JointConfig(np.zeros(6)), JointConfig(np.zeros(6)),
            reversed_interval,
        )


def test_planning_selects_alternative_ik_after_first_collides(monkeypatch):
    robot = FakeRobot()
    planning = Planning(robot)
    observed = []

    def fake_collision(start, end, interval):
        observed.append(float(end[0]))
        collision = (
            CollisionObservation(True, "link J2-J3", "plate", 0.001)
            if end[0] < 0.2 else None
        )
        return CollisionResult(collision, 0.5 if collision else None, 5, 1.0)

    import hoop_guide.planning as planning_module

    monkeypatch.setattr(
        planning_module, "check_candidate_transition", fake_collision
    )
    pose = Pose(
        np.array([
            [1.0, 0.0, 0.0, 0.4],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.6],
            [0.0, 0.0, 0.0, 1.0],
        ])
    )
    q = planning.choose_joint_config_with_collision(
        pose, JointConfig(np.zeros(6)), _context()
    )
    assert q is robot.options[1]
    assert observed == pytest.approx([0.1, 0.4])
    assert robot.commands == []
    # The original method still selects the nearest option without filtering.
    original = planning.choose_joint_config(pose, JointConfig(np.zeros(6)))
    assert original is robot.options[0]


def test_collision_filter_fails_closed_when_all_options_collide(monkeypatch):
    import hoop_guide.planning as planning_module

    robot = FakeRobot()
    planning = Planning(robot)
    monkeypatch.setattr(
        planning_module,
        "check_candidate_transition",
        lambda start, end, interval: CollisionResult(
            CollisionObservation(True, "link J2-J3", "rod", -0.003),
            0.25, 4, 2.0,
        ),
    )
    with pytest.raises(NoJointConfigError, match="link J2-J3 vs rod"):
        planning.choose_joint_config_with_collision(
            Pose(
        np.array([
            [1.0, 0.0, 0.0, 0.4],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.6],
            [0.0, 0.0, 0.0, 1.0],
        ])
    ), JointConfig(np.zeros(6)), _context()
        )
    assert not robot.commands


def test_collision_aware_plan_step_uses_virtual_arrival_after_original_estimate(
    monkeypatch,
):
    """The new filter never uses the first 0.33-s timing guess alone."""
    import hoop_guide.planning as planning_module

    class StubPlanner:
        def get_hoop_pose(self, target_time, index, hoop_turn=None):
            pose = np.eye(4)
            pose[:3, 3] = [0.4, 0.0, 0.5]
            return Pose(pose)

    class StubKinematics:
        @property
        def joint_speeds(self):
            return JointSpeeds(np.ones(6))

    seen = []

    def fake_choose(planner, kinematics, index, arrival_time, q, **kwargs):
        interval = kwargs.get("collision_interval")
        seen.append((arrival_time, None if interval is None else interval))
        return planning_module.HoopTurn(), JointConfig(np.array([
            0.1, 0.0, 0.0, 0.0, 0.4, 0.0,
        ]))

    monkeypatch.setattr(planning_module, "choose_hoop_turn", fake_choose)
    scene = _context().scene
    sent = 100.0
    outcome = planning_module.plan_step(
        StubPlanner(), StubKinematics(), 1, sent,
        JointConfig(np.zeros(6)), hoop_turn=planning_module.HoopTurn(),
        collision_scene=scene,
    )
    assert outcome.arrival_time > sent
    assert seen[0][1] is None
    filtered_times = [interval for _, interval in seen if interval is not None]
    assert filtered_times
    assert filtered_times[0].sent_time == pytest.approx(sent)
    assert filtered_times[0].arrival_time > sent + 0.33
    assert all(item.arrival_time >= item.sent_time for item in filtered_times)
