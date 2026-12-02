"""Schedule collision checks stay on virtual time and never command a robot."""

import numpy as np
import pytest

from hoop_guide import collision_schedule
from hoop_guide.collision_geometry import CollisionObservation
from hoop_guide.collision_planning import CollisionResult
from hoop_guide.collision_planning import CollisionScene
from hoop_guide.estimation import TableMotion
from hoop_guide.planning import HoopTurn
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.run_schedule import RunPhase
from hoop_guide.run_schedule import RunSchedule
from hoop_guide.run_schedule import SimulatedStep
from hoop_guide.types import JointConfig


def _scene():
    plate = PlatePose(0.45, 0, 0)
    return CollisionScene(TableMotion(0.45, 0, 0.1, 0, plate), 0.07, Puzzle.A1)


def _schedule(wait=0.0):
    q = JointConfig(np.full(6, 0.1))
    return RunSchedule(0.0, 0.2, (
        SimulatedStep(RunPhase.DOWN, 1, wait, wait + 1, HoopTurn(), q),
    ))


def test_detects_collision_during_move_and_preserves_virtual_interval(monkeypatch):
    intervals = []

    def fake_transition(start, end, interval):
        intervals.append((interval.sent_time, interval.arrival_time))
        return CollisionResult(
            CollisionObservation(True, "J4-J5", "rod", -0.003),
            0.5, 2, 1.0,
        )

    monkeypatch.setattr(collision_schedule, "check_candidate_transition", fake_transition)
    hit = collision_schedule.first_schedule_collision(
        _schedule(), JointConfig(np.zeros(6)), _scene()
    )
    assert hit is not None
    assert hit.path_index == 1
    assert "J4-J5 vs rod" in hit.message
    assert intervals == [(0.0, 1.0)]


def test_checks_stationary_wait_before_move(monkeypatch):
    intervals = []

    def fake_transition(start, end, interval):
        intervals.append((interval.sent_time, interval.arrival_time))
        hit = (CollisionObservation(True, "J5-J6", "rod", 0.0)
               if np.array_equal(start, end) else None)
        return CollisionResult(hit, 0.25 if hit else None, 2, 1.0)

    monkeypatch.setattr(collision_schedule, "check_candidate_transition", fake_transition)
    hit = collision_schedule.first_schedule_collision(
        _schedule(wait=0.5), JointConfig(np.zeros(6)), _scene()
    )
    assert hit is not None
    assert hit.message.startswith("waiting:")
    assert intervals == [(0.0, 0.5)]


def test_rejects_reversed_simulation_timestamps():
    schedule = RunSchedule(10.0, 0.0, (
        SimulatedStep(RunPhase.DOWN, 1, 9.0, 10.0, HoopTurn(),
                      JointConfig(np.zeros(6))),
    ))
    with pytest.raises(ValueError, match="nondecreasing"):
        collision_schedule.first_schedule_collision(
            schedule, JointConfig(np.zeros(6)), _scene()
        )


def test_schedule_search_tries_next_start_if_best_is_in_collision(monkeypatch):
    """The original search can fall back to another precomputed safe start."""
    from hoop_guide import run_schedule
    from hoop_guide.collision_schedule import ScheduleCollision

    class StubPlanner:
        pass

    class StubKinematics:
        pass

    def fake_turn(planner, robot, index, at_time, q, **kwargs):
        return HoopTurn(), q

    def fake_run(planner, robot, q, turn, start_time, **kwargs):
        return RunSchedule(start_time, 0.5, (
            SimulatedStep(RunPhase.DOWN, 1, start_time, start_time + 0.5,
                          turn, q),
        ))

    monkeypatch.setattr(run_schedule, "choose_hoop_turn", fake_turn)
    monkeypatch.setattr(run_schedule, "_simulate_run", fake_run)
    monkeypatch.setattr(run_schedule, "SEARCH_WINDOW", 1.0)

    observed = []

    def fake_schedule_collision(schedule, angles, scene):
        observed.append(schedule.start_time)
        if schedule.start_time == 0.0:
            return ScheduleCollision("down", 1, "J5-J6 vs rod")
        return None

    monkeypatch.setattr(
        collision_schedule, "first_schedule_collision", fake_schedule_collision
    )
    selected = run_schedule.find_run_schedule(
        StubPlanner(), StubKinematics(), JointConfig(np.zeros(6)),
        HoopTurn(), now=0.0, earliest_start=0.0,
        collision_scene=_scene(),
    )
    assert selected is not None
    assert selected.start_time == pytest.approx(0.5)
    assert observed == [0.0, 0.5]


def test_guarded_simulation_reserves_time_and_collision_checks_wait(monkeypatch):
    from hoop_guide import run_schedule
    from hoop_guide.guard_timing import GUARD_PREPARE_LEAD
    from hoop_guide.planning import StepPlan

    class Planner:
        def get_hoop_pose(self, *args):
            return np.eye(4)

    class Kinematics:
        @property
        def joint_limits(self):
            return JointConfig(-10 * np.ones(6)), JointConfig(10 * np.ones(6))

        def choose_joint_config(self, pose, q):
            return q

    sent = []
    angles = JointConfig(np.array([0, 0, 0, 0, 0.5, 0]))

    def fake_plan(planner, robot, index, at_time, q, **kwargs):
        sent.append(at_time)
        return StepPlan(at_time + 1.0, HoopTurn(), np.eye(4), angles)

    monkeypatch.setattr(run_schedule, "plan_step", fake_plan)
    step, _ = run_schedule._simulate_step(
        Planner(), Kinematics(), RunPhase.DOWN, 1, 10.0, angles,
        HoopTurn(), guarded=True,
    )
    assert sent == [pytest.approx(10.0 + GUARD_PREPARE_LEAD)]
    assert step.sent_time == pytest.approx(10.0 + GUARD_PREPARE_LEAD)
    assert step.arrival_time == pytest.approx(11.0 + GUARD_PREPARE_LEAD)
