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

import dataclasses
import enum
import math

import numpy as np

from hoop_guide import control
from hoop_guide.collision import is_clear_of_rod
from hoop_guide.planning import HoopTurn
from hoop_guide.planning import Kinematics
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import RodPlanner
from hoop_guide.planning import check_wrist_bend
from hoop_guide.planning import choose_hoop_turn
from hoop_guide.planning import get_joint_margin
from hoop_guide.planning import get_wrist_margin
from hoop_guide.planning import plan_step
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

# About one turn of the table at 0.22 rad/s, by then every heading came.
MAX_BOTTOM_HOLD = 30.0
"""Longest time the simulated hoop follows the bottom waiting for a way up,
see plan_way_up [s]."""

WAY_UP_TRY_STEP = 1.0
"""Time between two tries of the way up while the simulated hoop follows
the bottom, see plan_way_up [s]."""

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

# The search of rod D took 105 s on the lab computer on 2026-12-01, 7 times
# longer than on a laptop, and the plate was 15 deg off its prediction at
# the start, which came about 130 s after the measurement. Simulated offline
# at that table position with the wrist kept off the rod, 3 deg ended the
# search after 4.5 s in one direction of the table and after 17 s in the
# other, where no start before 39 s had a run of 3 deg.
GOOD_JOINT_MARGIN = math.radians(3.0)
"""Joint margin of a run of rod D after which no later start is tried, see
find_waiting_run_schedules [rad]."""

JOINT_MARGIN_TOLERANCE = math.radians(2.0)
"""Starts whose joint limit margin is at most this much smaller than the
best one count as equally good, the earliest of them is chosen, because
the prediction gets worse with time [rad]."""

_SYNC_INDEX = 0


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
        steps: Simulated steps from the start back to the synchronization
            point, or to the bottom when the way up is not simulated.
    """

    start_time: float
    joint_margin: float
    steps: tuple[SimulatedStep, ...]

    @property
    def departure_time(self) -> float | None:
        """time.monotonic when the hoop leaves the bottom up the rod.

        None when the way up is not simulated [s].
        """
        return next(
            (
                step.sent_time
                for step in self.steps
                if step.phase is RunPhase.UP
            ),
            None,
        )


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
    once it is not. From the start the run goes down the rod, follows the
    last point for BOTTOM_WAIT and goes back up to the synchronization
    point, every step planned by plan_step as PuzzleMode does. Every point
    must also be reachable with its hoop turn within TIME_MARGIN of the
    time it is reached.

    The margin of a run is the smallest distance of a joint from its limit
    or of the wrist from its singularity on the rod. Waiting at the
    synchronization point does not count, a failure there only stops the
    run. The earliest start within JOINT_MARGIN_TOLERANCE of the largest
    margin wins.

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
    kinematics: Kinematics,
    joint_angles: JointConfig,
    *,
    now: float,
    earliest_start: float,
    turn_time: float,
) -> tuple[WaitingStart, ...]:
    """Returns the runs that go down with the hoop waiting standing.

    For rod D, whose synchronization point cannot be followed for long. The
    hoop moves to where the synchronization point is at the start and
    stands there, the rod turns toward it. Starts are tried every
    WAITING_SEARCH_STEP from earliest_start for one turn of the table, at
    most MAX_WAITING_SEARCH_WINDOW, each with every waiting turn, see
    _get_waiting_turns. A run goes when the hoop sent there now can stand
    there WAIT_MARGIN before the start, the rod passes the standing hoop in
    every heading of the table (is_clear_of_rod), so the hoop may stand
    there longer, and the run goes down and follows the bottom as in
    find_run_schedule. The way back up is not required, the puzzle is solved
    at the bottom and the hoop goes up as far as it can, see PuzzleMode.
    The search ends after the first start with a run of GOOD_JOINT_MARGIN.
    The way back up of the chosen run is planned by plan_way_up.
    Which run to take is decided after the search, see choose_waiting_start.

    Args:
        planner: Path of the hoop.
        kinematics: Joint configurations and speeds of the robot.
        joint_angles: Joint angles now, before the move to the waiting pose
            [rad].
        now: time.monotonic now [s].
        earliest_start: time.monotonic of the earliest start to try, when
            the search is expected to have ended [s].
        turn_time: Time of one turn of the table, see get_turn_time [s].

    Returns:
        The runs that go through, the earliest start first.
    """
    search_window = min(turn_time, MAX_WAITING_SEARCH_WINDOW)
    rod_points = _get_rod_points_during(planner, now, search_window)
    waiting_starts: list[WaitingStart] = []
    for search_index in range(
        math.floor(search_window / WAITING_SEARCH_STEP) + 1
    ):
        start_time = earliest_start + search_index * WAITING_SEARCH_STEP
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
                planner,
                kinematics,
                waiting_angles,
                waiting_turn,
                start_time,
                should_go_back_up=False,
            )
            if schedule is not None:
                waiting_starts.append(
                    WaitingStart(
                        hoop_pose=waiting_pose,
                        hoop_turn=waiting_turn,
                        joint_angles=waiting_angles,
                        lead_time=lead_time,
                        schedule=schedule,
                    )
                )
        if any(
            waiting_start.schedule.joint_margin >= GOOD_JOINT_MARGIN
            for waiting_start in waiting_starts
        ):
            break
    return tuple(waiting_starts)


def plan_way_up(
    planner: RodPlanner, kinematics: Kinematics, waiting_start: WaitingStart
) -> WaitingStart:
    """Returns the run with the way back up when one goes, else unchanged.

    After the bottom the hoop keeps following the last path point. Every
    WAY_UP_TRY_STEP it is tried whether the whole way up to the
    synchronization point goes from there, for at most MAX_BOTTOM_HOLD.
    Going up right away did not go in any run of rod D at the lab table
    position of 2026-12-01, waiting at the bottom did in some. Done for the
    chosen run only, for all runs found it made the search 3 times longer.
    The joint margin of the run then counts the steps up too.

    Args:
        planner: Path of the hoop.
        kinematics: Joint configurations and speeds of the robot.
        waiting_start: Run that ends at the bottom, see
            find_waiting_run_schedules.
    """
    schedule = waiting_start.schedule
    last_step = schedule.steps[-1]
    last_index = planner.point_count - 1
    time = last_step.arrival_time + READY_FLAG_DELAY
    angles, turn = last_step.joint_angles, last_step.hoop_turn
    hold_steps: list[SimulatedStep] = []
    margin = schedule.joint_margin
    next_try_time = time
    while time <= last_step.arrival_time + MAX_BOTTOM_HOLD:
        if time >= next_try_time:
            way_up = _simulate_way_up(planner, kinematics, time, angles, turn)
            if way_up is not None:
                up_steps, up_margin = way_up
                return dataclasses.replace(
                    waiting_start,
                    schedule=dataclasses.replace(
                        schedule,
                        joint_margin=min(margin, up_margin),
                        steps=(*schedule.steps, *hold_steps, *up_steps),
                    ),
                )
            next_try_time = time + WAY_UP_TRY_STEP
        try:
            step, step_margin = _simulate_step(
                planner,
                kinematics,
                RunPhase.BOTTOM,
                last_index,
                time,
                angles,
                turn,
            )
        except (NoJointConfigError, ValueError):
            return waiting_start
        hold_steps.append(step)
        margin = min(margin, step_margin)
        time = step.arrival_time + READY_FLAG_DELAY
        angles, turn = step.joint_angles, step.hoop_turn
    return waiting_start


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
    within MAX_WAITING_SEARCH_WINDOW it is left out. Of the runs, the
    earliest within JOINT_MARGIN_TOLERANCE of the largest joint margin, as
    in find_run_schedule.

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
    planned_heading = searched_planner.table_motion.predict(start_time).heading
    table_motion = planner.table_motion
    time_shift = 0.0
    if table_motion.angular_velocity != 0.0:
        heading_error = math.remainder(
            planned_heading - table_motion.predict(start_time).heading,
            2 * math.pi,
        )
        time_shift = heading_error / table_motion.angular_velocity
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
    """Returns the earliest run with about the largest joint margin.

    Within JOINT_MARGIN_TOLERANCE of it, None when there is no run.
    """
    if not schedules:
        return None
    good_enough = (
        max(schedule.joint_margin for schedule in schedules)
        - JOINT_MARGIN_TOLERANCE
    )
    return next(
        schedule
        for schedule in schedules
        if schedule.joint_margin >= good_enough
    )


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


def _simulate_run(  # noqa: PLR0913
    planner: RodPlanner,
    kinematics: Kinematics,
    joint_angles: JointConfig,
    hoop_turn: HoopTurn,
    start_time: float,
    *,
    should_go_back_up: bool = True,
) -> RunSchedule | None:
    """Simulates the run from start_time, None when a step does not go.

    Without should_go_back_up the run ends at the bottom.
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
        time = step.arrival_time + READY_FLAG_DELAY
        angles, turn = step.joint_angles, step.hoop_turn

    try:
        for index in range(_SYNC_INDEX + 1, last_index + 1):
            simulate(RunPhase.DOWN, index)
        wait_end = time + BOTTOM_WAIT
        while time < wait_end:
            simulate(RunPhase.BOTTOM, last_index)
    except (NoJointConfigError, ValueError):
        return None
    if should_go_back_up:
        way_up = _simulate_way_up(planner, kinematics, time, angles, turn)
        if way_up is None:
            return None
        up_steps, up_margin = way_up
        steps.extend(up_steps)
        margin = min(margin, up_margin)
    return RunSchedule(start_time, margin, tuple(steps))


def _simulate_way_up(
    planner: RodPlanner,
    kinematics: Kinematics,
    time: float,
    joint_angles: JointConfig,
    hoop_turn: HoopTurn,
) -> tuple[tuple[SimulatedStep, ...], float] | None:
    """Simulates the way up from the bottom, sent at time [s].

    Returns:
        The steps up to the synchronization point and their smallest joint
        margin [rad], None when a step does not go.
    """
    steps: list[SimulatedStep] = []
    margin = math.inf
    angles, turn = joint_angles, hoop_turn
    try:
        for index in range(planner.point_count - 2, _SYNC_INDEX - 1, -1):
            step, step_margin = _simulate_step(
                planner, kinematics, RunPhase.UP, index, time, angles, turn
            )
            steps.append(step)
            margin = min(margin, step_margin)
            time = step.arrival_time + READY_FLAG_DELAY
            angles, turn = step.joint_angles, step.hoop_turn
    except (NoJointConfigError, ValueError):
        return None
    return tuple(steps), margin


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
        get_joint_margin [rad].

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
    joint_margin = get_joint_margin(step.joint_angles, kinematics.joint_limits)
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
