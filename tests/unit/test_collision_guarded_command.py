"""Guarded motion never sends an unchecked or stale joint configuration."""

import numpy as np
import pytest

from hoop_guide import collision_planning
from hoop_guide import planning as planning_module
from hoop_guide.collision_geometry import CollisionObservation
from hoop_guide.collision_planning import CollisionResult
from hoop_guide.collision_planning import CollisionScene
from hoop_guide.estimation import TableMotion
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import Planning
from hoop_guide.plate import PlatePose
from hoop_guide.robot_geometry import joint_centers_and_flange
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig
from hoop_guide.types import JointSpeeds
from hoop_guide.types import Pose


class FakeRobot:
    def __init__(self):
        self.current = JointConfig(np.zeros(6))
        self.target = JointConfig(np.array([0.1, 0, 0, 0, 0.4, 0]))
        self.commands = []

    @property
    def joint_speeds(self):
        return JointSpeeds(np.ones(6))

    def get_joint_angles(self):
        return self.current

    def get_fk_pos(self):
        return joint_centers_and_flange(self.current)[1]

    def is_in_limits(self, q):
        return True

    def get_ik_options(self, pose):
        return [self.target]

    def set_joint_angles(self, q):
        self.commands.append(q)


def _scene():
    plate = PlatePose(0.45, 0, 0)
    return CollisionScene(TableMotion(0.45, 0, 0, 0, plate), 0.07, Puzzle.A1)


def test_disabled_guard_cannot_issue_command():
    robot = FakeRobot()
    planning = Planning(robot)
    with pytest.raises(NoJointConfigError, match="not lab-verified"):
        planning.move_to_checked_configuration(
            Pose(np.eye(4)), robot.target, robot.current, _scene(),
            start_time=0, arrival_time=20,
        )
    assert not robot.commands


def test_collision_blocks_real_command(monkeypatch):
    robot = FakeRobot()
    planning = Planning(robot)
    monkeypatch.setattr(collision_planning, "REAL_COLLISION_MODEL_VERIFIED", True)
    monkeypatch.setattr(planning.collision_check, "is_free", lambda q, p: True)
    monkeypatch.setattr(planning_module.time if hasattr(planning_module, "time") else __import__("time"), "monotonic", lambda: 10.0)
    monkeypatch.setattr(planning_module, "check_candidate_transition", lambda *args: CollisionResult(
        CollisionObservation(True, "J5-J6", "rod", 0.0), 0.5, 5, 1.0,
    ))
    with pytest.raises(NoJointConfigError, match="J5-J6 vs rod"):
        planning.move_to_checked_configuration(
            Pose(np.eye(4)), robot.target, robot.current, _scene(),
            start_time=10.0, arrival_time=12.0,
        )
    assert not robot.commands


def test_expired_time_blocks_command(monkeypatch):
    robot = FakeRobot()
    planning = Planning(robot)
    monkeypatch.setattr(collision_planning, "REAL_COLLISION_MODEL_VERIFIED", True)
    monkeypatch.setattr(planning.collision_check, "is_free", lambda q, p: True)
    monkeypatch.setattr(__import__("time"), "monotonic", lambda: 20.0)
    monkeypatch.setattr(planning_module, "check_candidate_transition", lambda *args: CollisionResult(
        None, None, 5, 1.0,
    ))
    with pytest.raises(NoJointConfigError, match="too long"):
        planning.move_to_checked_configuration(
            Pose(np.eye(4)), robot.target, robot.current, _scene(),
            start_time=18, arrival_time=20.1,
        )
    assert not robot.commands


def test_collision_guard_stops_puzzle_before_initial_movement():
    from hoop_guide.puzzle_mode import PuzzleMode

    class StubMotion:
        def __init__(self):
            self.moves = []

        def move_to_ik(self, pose):
            self.moves.append(pose)

    class Reporter:
        def __init__(self):
            self.warnings = []

        def warning(self, message):
            self.warnings.append(message)

    motion = StubMotion()
    reporter = Reporter()
    mode = PuzzleMode(
        motion, object(), None, None, reporter,
        homography=None, collision_guard=True,
    )
    mode.run(Puzzle.C)
    assert not motion.moves
    assert "not validated" in reporter.warnings[0]
