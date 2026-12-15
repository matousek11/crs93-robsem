"""Start time of a run down the rod, found by simulating the whole run.

The simulation follows the steps of the real run with the predicted plate
poses and the step times of control.py. The real run then starts at the
found time and plans every step again from the real time and joint angles,
so small differences from the simulation do not add up.

Of the starts that go through, the one that keeps the joints farthest from
their limits and the wrist farthest from its singularity is chosen. The
failures seen in the lab on 2026-11-24 were the elbow joint reaching its
limit and the wrist getting straight, a run along either fails with a small
error of the prediction or of the step times.
"""

import concurrent.futures
import dataclasses
import enum
import functools
import math
from collections.abc import Callable
from collections.abc import Iterator
from typing import Protocol

import numpy as np

from hoop_guide import control
from hoop_guide.collision import is_clear_of_rod
from hoop_guide.estimation import TableMotion
from hoop_guide.planning import HoopTurn
from hoop_guide.planning import Kinematics
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import RodPlanner
from hoop_guide.planning import check_wrist_bend
from hoop_guide.planning import choose_hoop_turn
from hoop_guide.planning import get_joint_margin
from hoop_guide.planning import get_step_margin
from hoop_guide.planning import get_wrist_margin
from hoop_guide.planning import plan_step
from hoop_guide.swept_collision import RodClearance
from hoop_guide.swept_collision import get_move_clearance
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

BOTTOM_WAIT = 1.0
"""How long the hoop follows the last path point before going back [s]."""

SEARCH_WINDOW = 30.0
"""How far after now a start is searched for [s]."""

SEARCH_STEP = 0.5
"""Time between two tried starts [s]."""

MAX_WAITING_SEARCH_WINDOW = 60.0
"""Longest time starts are searched in when the hoop waits standing, see
find_waiting_run_schedules [s]."""

WAITING_SEARCH_STEP = 1.0
"""Time between two tried starts when the hoop waits standing [s]."""

WAITING_HANDLE_ANGLE_STEP = math.radians(60.0)
"""Spacing of the handle angles the hoop may wait with, see
find_waiting_run_schedules [rad]."""

WAIT_MARGIN = 2.0
"""Shortest planned time the hoop stands in the waiting pose before the
start, for a move to it that takes longer than expected [s]."""

ROD_CHECK_STEP = 0.1
"""Time between two checks that the rod passes the waiting hoop [s]."""

TIME_MARGIN = 0.2
"""Every path point must be reachable this long before and after the time
the simulation reaches it [s]."""

# From the third test of 2026-11-24, 55 steps: real time = move time +
# 0.24 s, MOVE_OVERHEAD already covers it.
READY_FLAG_DELAY = 0.0
"""Time from the robot arriving to the controller reporting it ready [s]."""

# In the lab on 2026-12-11 the check of every step on rod D took 52 ms, the
# real run fell 0.05 s a step behind the simulated one, 0.7 s in 11 steps.
STEP_CHECK_TIME = 0.05
"""Time from the arrival of a step on the rod to the next one being sent,
spent on the check in the log, see PuzzleMode._log_check [s]."""

# The search of rod D took 105 s on the lab computer on 2026-12-01, 7 times
# longer than on a laptop, and the plate was 15 deg off its prediction at
# the start, which came about 130 s after the measurement. Simulated offline
# at that table position with the wrist kept off the rod, 3 deg ended the
# search after 4.5 s in one direction of the table and after 17 s in the
# other, where no start before 39 s had a run of 3 deg.
# Runs of rod D with 0.7 and 1.2 deg failed on the rod in the lab on
# 2026-12-01, the joint configuration flipped, one with 5.3 deg went down.
# Lowered from 2 deg on 2026-12-15: with the table 7 cm nearer the robot and
# turning left the best run had 1.8 deg, no run was found.
MIN_JOINT_MARGIN = math.radians(1.5)
"""Smallest joint margin of a run of rod D that is used, see
find_waiting_run_schedules [rad]."""

GOOD_JOINT_MARGIN = math.radians(3.0)
"""Joint margin of a run of rod D after which no later start is tried, see
find_waiting_run_schedules [rad]."""

_SYNC_INDEX = 0


class SearchKinematics(Kinematics, RodClearance, Protocol):
    """Kinematics of the start search of rod D, see _is_run_clear."""


class RunPhase(enum.Enum):
    """Part of a run down the rod."""

    DOWN = "down"
    BOTTOM = "bottom"
    UP = "up"


@dataclasses.dataclass(frozen=True, eq=False)
class SimulatedStep:
    """One step of a simulated run.

    Attributes:
        phase: Part of the run the step belongs to.
        index: Path point of the step.
        sent_time: time.monotonic when the step is sent [s].
        arrival_time: time.monotonic when the robot arrives [s].
        hoop_turn: How the hoop is turned in the step, see HoopTurn.
        joint_angles: Joint angles the robot arrives with [rad].
    """

    phase: RunPhase
    index: int
    sent_time: float
    arrival_time: float
    hoop_turn: HoopTurn
    joint_angles: JointConfig


@dataclasses.dataclass(frozen=True, eq=False)
class RunSchedule:
    """The start of a run and its simulated steps.

    Attributes:
        start_time: time.monotonic when the hoop leaves the synchronization
            point [s].
        joint_margin: Smallest joint margin of the run, see
            find_run_schedule [rad].
        steps: Simulated steps from the start down the rod and at the
            bottom.
    """

    start_time: float
    joint_margin: float
    steps: tuple[SimulatedStep, ...]


@dataclasses.dataclass(frozen=True, eq=False)
class WaitingStart:
    """A run whose hoop waits standing, see find_waiting_run_schedules.

    The hoop stands where the synchronization point is at the start.

    Attributes:
        hoop_pose: Pose the hoop waits in, in the robot frame.
        hoop_turn: How the hoop is turned in the waiting pose, see HoopTurn.
        joint_angles: Joint angles in the waiting pose [rad].
        lead_time: Time of the move to the waiting pose from the joint
            angles the search started from, see control.get_lead_time [s].
        schedule: The run from the start on.
    """

    hoop_pose: Pose
    hoop_turn: HoopTurn
    joint_angles: JointConfig
    lead_time: float
    schedule: RunSchedule


def find_run_schedule(  # noqa: PLR0913
    planner: RodPlanner,
    kinematics: Kinematics,
    joint_angles: JointConfig,
    hoop_turn: HoopTurn,
    *,
    now: float,
    earliest_start: float,
) -> RunSchedule | None:
    """Returns the run down the rod with the most joint margin.

    Tried every SEARCH_STEP from earliest_start to now + SEARCH_WINDOW.
    Until the start the hoop follows the synchronization point, which must
    stay reachable from now on, later starts are not tried
    once it is not. From the start the run goes down the rod and follows the
    last point for BOTTOM_WAIT, every step planned by plan_step as
    PuzzleMode does. The way back up is not simulated, the puzzle is solved
    at the bottom and PuzzleMode goes up as far as it can. Every point must
    also be reachable with its hoop turn within TIME_MARGIN of the time it
    is reached.

    The margin of a run is the smallest distance of a joint from its limit,
    of the wrist from its singularity or of a joint step from MAX_JOINT_STEP
    on the rod. Waiting at the
    synchronization point does not count, a failure there only stops the
    run. The run with the largest margin wins, of equal ones the earliest.

    Args:
        planner: Path of the hoop.
        kinematics: Joint configurations and speeds of the robot.
        joint_angles: Joint angles now, with the hoop at the synchronization
            point [rad].
        hoop_turn: How the hoop is turned now, see HoopTurn.
        now: time.monotonic now [s].
        earliest_start: time.monotonic of the earliest start to try, after
            the search will have ended [s].

    Returns:
        The chosen run, None when no start goes through.
    """
    schedules: list[RunSchedule] = []
    for search_index in range(round(SEARCH_WINDOW / SEARCH_STEP) + 1):
        start_time = now + search_index * SEARCH_STEP
        try:
            # Waiting at the synchronization point until the start.
            hoop_turn, joint_angles = choose_hoop_turn(
                planner,
                kinematics,
                _SYNC_INDEX,
                start_time,
                joint_angles,
                previous_turn=hoop_turn,
            )
        except (NoJointConfigError, ValueError):
            break
        if start_time < earliest_start:
            continue
        schedule = _simulate_run(
            planner, kinematics, joint_angles, hoop_turn, start_time
        )
        if schedule is not None:
            schedules.append(schedule)
    return _choose_schedule(schedules)


def find_waiting_run_schedules(  # noqa: PLR0913
    planner: RodPlanner,
    kinematics: SearchKinematics,
    joint_angles: JointConfig,
    *,
    now: float,
    earliest_start: float,
    turn_time: float,
    executor: concurrent.futures.Executor | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[WaitingStart, ...]:
    """Returns the runs that go down with the hoop waiting standing.

    For rod D, whose synchronization point cannot be followed for long. The
    hoop moves to where the synchronization point is at the start and
    stands there, the rod turns toward it. Starts are tried every
    WAITING_SEARCH_STEP from earliest_start for one turn of the table, at
    most MAX_WAITING_SEARCH_WINDOW, each with every waiting turn, see
    _get_waiting_turns. A run goes when the hoop sent there now can stand
    there WAIT_MARGIN before the start, the joint margin of the run is at
    least MIN_JOINT_MARGIN, the rod passes the standing hoop in
    every heading of the table (is_clear_of_rod), so the hoop may stand
    there longer, and the run goes down and follows the bottom as in
    find_run_schedule without the rod touching the wrist, the flange or the
    hoop, see _is_run_clear. The way back up is not required, the puzzle is
    solved at the bottom and the hoop goes up as far as it can, see
    PuzzleMode.
    The search ends after the first start with a run of GOOD_JOINT_MARGIN.
    Which run to take is decided after the search, see choose_waiting_start.

    The starts do not depend on each other, so an executor with several
    processes tries them at the same time and the runs come out the same.
    One process took 15 to 50 s on the lab computer on 2026-12-11.

    Args:
        planner: Path of the hoop.
        kinematics: Joint configurations and speeds of the robot.
        joint_angles: Joint angles now, before the move to the waiting pose
            [rad].
        now: time.monotonic now [s].
        earliest_start: time.monotonic of the earliest start to try, when
            the search is expected to have ended [s].
        turn_time: Time of one turn of the table, see get_turn_time [s].
        executor: Runs the starts, e.g. a ProcessPoolExecutor, which gets
            copies of planner and kinematics. None tries one start after
            another here.
        should_stop: Asked after every start, True ends the search with the
            runs found so far, e.g. when the operator stops the run.

    Returns:
        The runs that go through, the earliest start first.
    """
    search_window = min(turn_time, MAX_WAITING_SEARCH_WINDOW)
    rod_points = _get_rod_points_during(planner, now, search_window)
    start_times = [
        earliest_start + search_index * WAITING_SEARCH_STEP
        for search_index in range(
            math.floor(search_window / WAITING_SEARCH_STEP) + 1
        )
    ]
    find_at = functools.partial(
        _find_waiting_starts_at,
        planner,
        kinematics,
        joint_angles,
        now,
        rod_points,
    )
    waiting_starts: list[WaitingStart] = []
    for found_starts in _find_at_every_start(find_at, start_times, executor):
        waiting_starts.extend(found_starts)
        if any(
            waiting_start.schedule.joint_margin >= GOOD_JOINT_MARGIN
            for waiting_start in waiting_starts
        ) or (should_stop is not None and should_stop()):
            break
    return tuple(waiting_starts)


def _find_at_every_start(
    find_at: Callable[[float], list[WaitingStart]],
    start_times: list[float],
    executor: concurrent.futures.Executor | None,
) -> Iterator[list[WaitingStart]]:
    """Yields find_at of every start, in the order of start_times.

    With an executor all starts are submitted at once. When the caller stops
    taking them, those that did not begin yet are cancelled.
    """
    if executor is None:
        yield from map(find_at, start_times)
        return
    futures = [
        executor.submit(find_at, start_time) for start_time in start_times
    ]
    try:
        for future in futures:
            yield future.result()
    finally:
        for future in futures:
            future.cancel()


def _find_waiting_starts_at(  # noqa: PLR0913, PLR0917
    planner: RodPlanner,
    kinematics: SearchKinematics,
    joint_angles: JointConfig,
    now: float,
    rod_points: Points3D,
    start_time: float,
) -> list[WaitingStart]:
    """Returns the runs of one start, see find_waiting_run_schedules."""
    waiting_starts: list[WaitingStart] = []
    for waiting_turn, waiting_angles in _get_waiting_turns(
        planner, kinematics, start_time, rod_points
    ):
        lead_time = control.get_lead_time(
            control.get_move_time(
                joint_angles, waiting_angles, kinematics.joint_speeds
            )
        )
        if now + lead_time + WAIT_MARGIN > start_time:
            continue
        waiting_pose = planner.get_hoop_pose(
            start_time, _SYNC_INDEX, waiting_turn
        )
        if not is_clear_of_rod(waiting_pose, rod_points):
            continue
        schedule = _simulate_run(
            planner, kinematics, waiting_angles, waiting_turn, start_time
        )
        if (
            schedule is not None
            and schedule.joint_margin >= MIN_JOINT_MARGIN
            and _is_run_clear(
                planner,
                kinematics,
                joint_angles,
                waiting_angles,
                rod_points,
                schedule,
            )
        ):
            waiting_starts.append(
                WaitingStart(
                    hoop_pose=waiting_pose,
                    hoop_turn=waiting_turn,
                    joint_angles=waiting_angles,
                    lead_time=lead_time,
                    schedule=schedule,
                )
            )
    return waiting_starts


def _is_run_clear(  # noqa: PLR0913, PLR0917
    planner: RodPlanner,
    kinematics: SearchKinematics,
    joint_angles: JointConfig,
    waiting_angles: JointConfig,
    rod_points: Points3D,
    schedule: RunSchedule,
) -> bool:
    """Returns True when the rod stays off the robot and the hoop in a run.

    The move to the waiting pose and the stand there are checked against
    the rod in every heading of rod_points, they may come a turn later, see
    choose_waiting_start. Every step from the start on is checked against
    the rod as it turns: the robot stands until the step is sent, then
    moves. See get_move_clearance.

    Args:
        planner: Path of the hoop, with the rod as it turns.
        kinematics: Clearance of the robot and the hoop from the rod.
        joint_angles: Joint angles before the move to the waiting pose
            [rad].
        waiting_angles: Joint angles in the waiting pose [rad].
        rod_points: Rod points in every heading of the table [m].
        schedule: The run from the start on.
    """
    if (
        get_move_clearance(
            kinematics,
            joint_angles,
            waiting_angles,
            start_time=0.0,
            end_time=0.0,
            get_rod_points=lambda time: rod_points,
        )
        <= 0.0
    ):
        return False
    angles, arrival_time = waiting_angles, schedule.start_time
    for step in schedule.steps:
        stand_clearance = get_move_clearance(
            kinematics,
            angles,
            angles,
            start_time=arrival_time,
            end_time=step.sent_time,
            get_rod_points=planner.get_rod_points,
        )
        move_clearance = get_move_clearance(
            kinematics,
            angles,
            step.joint_angles,
            start_time=step.sent_time,
            end_time=step.arrival_time,
            get_rod_points=planner.get_rod_points,
        )
        if min(stand_clearance, move_clearance) <= 0.0:
            return False
        angles, arrival_time = step.joint_angles, step.arrival_time
    return True


def get_turn_time(angular_velocity: float) -> float:
    """Returns the time of one turn of the table, inf when it stands [s].

    Args:
        angular_velocity: Of the table [rad/s], see TableMotion.
    """
    if angular_velocity == 0.0:
        return math.inf
    return 2 * math.pi / abs(angular_velocity)


def _get_waiting_turns(
    planner: RodPlanner,
    kinematics: Kinematics,
    start_time: float,
    rod_points: Points3D,
) -> list[tuple[HoopTurn, JointConfig]]:
    """Returns the ways the hoop can wait at the synchronization point.

    Every handle angle WAITING_HANDLE_ANGLE_STEP apart without a tilt, with
    every joint configuration that reaches it with the wrist away from its
    singularity and off the rod points. The choice of the run depends on
    it: from a turn nearest to the previous one the steps down the rod can
    reach only some poses.
    """
    waiting_turns: list[tuple[HoopTurn, JointConfig]] = []
    for handle_index in range(round(2 * math.pi / WAITING_HANDLE_ANGLE_STEP)):
        hoop_turn = HoopTurn(
            handle_angle=math.remainder(
                handle_index * WAITING_HANDLE_ANGLE_STEP, 2 * math.pi
            )
        )
        hoop_pose = planner.get_hoop_pose(start_time, _SYNC_INDEX, hoop_turn)
        waiting_turns.extend(
            (hoop_turn, joint_config)
            for joint_config in kinematics.get_joint_configs(
                hoop_pose, rod_points
            )
            if get_wrist_margin(joint_config) >= 0.0
        )
    return waiting_turns


def choose_waiting_start(
    waiting_starts: tuple[WaitingStart, ...],
    sent_time: float,
    turn_time: float,
) -> WaitingStart | None:
    """Returns the run to take when the move to it is sent at sent_time.

    A run whose hoop would not stand WAIT_MARGIN in the waiting pose before
    the start is moved by whole turns of the table, the same run goes
    through then, the rod was checked in every heading. Without a turn
    within MAX_WAITING_SEARCH_WINDOW it is left out. Of the runs, the one
    with the largest joint margin, as in find_run_schedule.

    Args:
        waiting_starts: Runs from find_waiting_run_schedules.
        sent_time: time.monotonic when the move to the waiting pose is sent
            [s].
        turn_time: Time of one turn of the table, see get_turn_time [s].

    Returns:
        The chosen run, None when there is none in time.
    """
    in_time = []
    for waiting_start in waiting_starts:
        lateness = (
            sent_time
            + waiting_start.lead_time
            + WAIT_MARGIN
            - waiting_start.schedule.start_time
        )
        if lateness <= 0.0:
            in_time.append(waiting_start)
        elif turn_time <= MAX_WAITING_SEARCH_WINDOW:
            turn_count = math.ceil(lateness / turn_time)
            in_time.append(_shift(waiting_start, turn_count * turn_time))
    in_time.sort(key=lambda waiting_start: waiting_start.schedule.start_time)
    chosen = _choose_schedule(
        [waiting_start.schedule for waiting_start in in_time]
    )
    return next(
        (
            waiting_start
            for waiting_start in in_time
            if waiting_start.schedule is chosen
        ),
        None,
    )


def retime_waiting_start(  # noqa: PLR0913
    waiting_start: WaitingStart,
    searched_planner: RodPlanner,
    planner: RodPlanner,
    kinematics: Kinematics,
    *,
    joint_angles: JointConfig,
    sent_time: float,
) -> WaitingStart:
    """Returns the run moved to the plate heading it was planned for.

    The run was found with the table motion of searched_planner, planner
    has a more accurate one. The start moves to when the plate has, by the
    new motion, the heading the old one gave it at the start, the run then
    goes the same way. When the hoop would not stand WAIT_MARGIN there
    before it, the start moves by whole turns. The waiting pose and its
    joint angles are those of the new motion, nearest to the planned ones.

    Args:
        waiting_start: Run from choose_waiting_start.
        searched_planner: Path the run was found with.
        planner: The same path with a more accurate table motion.
        kinematics: Joint configurations and speeds of the robot.
        joint_angles: Joint angles now, before the move to the waiting pose
            [rad].
        sent_time: time.monotonic when the move to the waiting pose is sent
            [s].

    Raises:
        NoJointConfigError: The waiting pose of the new motion is out of
            reach.
    """
    start_time = waiting_start.schedule.start_time
    table_motion = planner.table_motion
    time_shift = get_heading_time_shift(
        searched_planner.table_motion, table_motion, start_time
    )
    waiting_turn = waiting_start.hoop_turn
    waiting_pose = planner.get_hoop_pose(
        start_time + time_shift, _SYNC_INDEX, waiting_turn
    )
    waiting_angles = kinematics.choose_joint_config(
        waiting_pose,
        waiting_start.joint_angles,
        _get_rod_points_during(
            planner,
            sent_time,
            min(
                get_turn_time(table_motion.angular_velocity),
                MAX_WAITING_SEARCH_WINDOW,
            ),
        ),
    )
    check_wrist_bend(waiting_angles)
    lead_time = control.get_lead_time(
        control.get_move_time(
            joint_angles, waiting_angles, kinematics.joint_speeds
        )
    )
    lateness = sent_time + lead_time + WAIT_MARGIN - (start_time + time_shift)
    if lateness > 0.0:
        turn_time = get_turn_time(table_motion.angular_velocity)
        time_shift += math.ceil(lateness / turn_time) * turn_time
    return dataclasses.replace(
        _shift(waiting_start, time_shift),
        hoop_pose=waiting_pose,
        joint_angles=waiting_angles,
        lead_time=lead_time,
    )


def get_heading_time_shift(
    planned_motion: TableMotion, table_motion: TableMotion, time: float
) -> float:
    """Returns when the plate has the heading planned for time, from it [s].

    By table_motion, the plate has the heading planned_motion gives it at
    time this much later, negative for earlier, the nearest such moment. 0
    when the table stands.

    Args:
        planned_motion: Motion the heading was planned with.
        table_motion: More accurate motion of the table.
        time: time.monotonic the heading was planned for [s].
    """
    if table_motion.angular_velocity == 0.0:
        return 0.0
    heading_error = math.remainder(
        planned_motion.predict(time).heading
        - table_motion.predict(time).heading,
        2 * math.pi,
    )
    return heading_error / table_motion.angular_velocity


def _shift(waiting_start: WaitingStart, time_shift: float) -> WaitingStart:
    """Returns the run time_shift later [s]."""
    schedule = waiting_start.schedule
    return dataclasses.replace(
        waiting_start,
        schedule=dataclasses.replace(
            schedule,
            start_time=schedule.start_time + time_shift,
            steps=tuple(
                dataclasses.replace(
                    step,
                    sent_time=step.sent_time + time_shift,
                    arrival_time=step.arrival_time + time_shift,
                )
                for step in schedule.steps
            ),
        ),
    )


def _choose_schedule(schedules: list[RunSchedule]) -> RunSchedule | None:
    """Returns the run with the largest joint margin.

    Of equal margins the first, the earliest start. None when there is no
    run. Until 2026-12-01 the earliest run within 2 deg of the largest
    margin was taken, it took 0.9 deg over 2.9 deg.
    """
    if not schedules:
        return None
    return max(schedules, key=lambda schedule: schedule.joint_margin)


def _get_rod_points_during(
    planner: RodPlanner, now: float, duration: float
) -> Points3D:
    """Returns the rod points every ROD_CHECK_STEP from now for duration.

    Shape (N, 3) in the robot frame [m], see RodPlanner.get_rod_points.
    """
    check_times = np.append(
        np.arange(now, now + duration, ROD_CHECK_STEP), now + duration
    )
    return Points3D(
        np.concatenate(
            [planner.get_rod_points(float(time)) for time in check_times]
        )
    )


def _simulate_run(
    planner: RodPlanner,
    kinematics: Kinematics,
    joint_angles: JointConfig,
    hoop_turn: HoopTurn,
    start_time: float,
) -> RunSchedule | None:
    """Simulates the run from start_time down to the bottom.

    None when a step does not go.
    """
    last_index = planner.point_count - 1
    time, angles, turn = start_time, joint_angles, hoop_turn
    steps: list[SimulatedStep] = []
    margin = math.inf

    def simulate(phase: RunPhase, index: int) -> None:
        nonlocal time, angles, turn, margin
        step, step_margin = _simulate_step(
            planner, kinematics, phase, index, time, angles, turn
        )
        steps.append(step)
        margin = min(margin, step_margin)
        time = step.arrival_time + READY_FLAG_DELAY + STEP_CHECK_TIME
        angles, turn = step.joint_angles, step.hoop_turn

    try:
        for index in range(_SYNC_INDEX + 1, last_index + 1):
            simulate(RunPhase.DOWN, index)
        wait_end = time + BOTTOM_WAIT
        while time < wait_end:
            simulate(RunPhase.BOTTOM, last_index)
    except (NoJointConfigError, ValueError):
        return None
    return RunSchedule(start_time, margin, tuple(steps))


def _simulate_step(  # noqa: PLR0913, PLR0917
    planner: RodPlanner,
    kinematics: Kinematics,
    phase: RunPhase,
    index: int,
    sent_time: float,
    joint_angles: JointConfig,
    hoop_turn: HoopTurn,
) -> tuple[SimulatedStep, float]:
    """Simulates PuzzleMode._step.

    Returns:
        The step and the smallest joint margin around its arrival, see
        get_joint_margin, or step margin, see get_step_margin [rad].

    Raises:
        NoJointConfigError: The point is not reachable around the arrival.
        ValueError: The planner cannot give a pose for the point.
    """
    step = plan_step(
        planner,
        kinematics,
        index,
        sent_time,
        joint_angles,
        hoop_turn=hoop_turn,
    )
    joint_margin = min(
        get_joint_margin(step.joint_angles, kinematics.joint_limits),
        get_step_margin(joint_angles, step.joint_angles),
    )
    for time_offset in (-TIME_MARGIN, TIME_MARGIN):
        nearby_pose = planner.get_hoop_pose(
            step.arrival_time + time_offset, index, step.hoop_turn
        )
        nearby_angles = kinematics.choose_joint_config(
            nearby_pose,
            joint_angles,
            planner.get_rod_points(step.arrival_time + time_offset),
        )
        check_wrist_bend(nearby_angles)
        joint_margin = min(
            joint_margin,
            get_joint_margin(nearby_angles, kinematics.joint_limits),
            get_step_margin(joint_angles, nearby_angles),
        )
    simulated_step = SimulatedStep(
        phase=phase,
        index=index,
        sent_time=sent_time,
        arrival_time=step.arrival_time,
        hoop_turn=step.hoop_turn,
        joint_angles=step.joint_angles,
    )
    return simulated_step, joint_margin
