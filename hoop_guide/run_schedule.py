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
from collections import Counter
import enum
import math
import logging
from typing import TYPE_CHECKING

import numpy as np

from hoop_guide import control
from hoop_guide.guard_timing import GUARD_PREPARE_LEAD
from hoop_guide.collision import is_clear_of_rod
from hoop_guide.planning import HoopTurn
from hoop_guide.planning import Kinematics
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import RodPlanner
from hoop_guide.planning import check_wrist_bend
from hoop_guide.planning import choose_hoop_turn
from hoop_guide.planning import get_wrist_margin
from hoop_guide.planning import plan_step
from hoop_guide.types import JointConfig
from hoop_guide.types import Pose

if TYPE_CHECKING:
    from hoop_guide.collision_planning import CollisionScene

_LOGGER = logging.getLogger(__name__)

BOTTOM_WAIT = 1.0
"""How long the hoop follows the last path point before going back [s]."""

SEARCH_WINDOW = 30.0
"""How far after now a start is searched for [s]."""

SEARCH_STEP = 0.5
"""Time between two tried starts [s]."""

WAITING_SEARCH_WINDOW = 60.0
"""How far after now a start is searched for when the hoop waits standing,
see find_waiting_run_schedules. Longer than SEARCH_WINDOW, the waiting pose
may be reachable only in a short part of a turn of the table [s]."""

WAITING_SEARCH_STEP = 1.0
"""Time between two tried starts when the hoop waits standing. Twice
SEARCH_STEP, so the twice longer window tries as many starts [s]."""

WAIT_MARGIN = 2.0
"""Shortest planned time the hoop stands in the waiting pose before the
start, for a move to it that takes longer than expected [s]."""

ROD_CHECK_STEP = 0.1
"""Longest time between two checks that the rod passes the waiting hoop
[s]."""

TIME_MARGIN = 0.2
"""Every path point must be reachable this long before and after the time
the simulation reaches it [s]."""

# From the third test of 2026-11-24, 55 steps: real time = move time +
# 0.24 s, MOVE_OVERHEAD already covers it.
READY_FLAG_DELAY = 0.0
"""Time from the robot arriving to the controller reporting it ready [s]."""

JOINT_MARGIN_TOLERANCE = math.radians(2.0)

B_TRACK_SECONDS = 5.0
"""Planned time between reaching the moving sync point and descending [s]."""

B_TRACK_SAMPLE_STEP = 1.25
"""Offline spacing of point-0 tracking feasibility checks [s]."""

B_APPROACH_EARLY_MARGIN = 0.30
"""Nominal early completion margin for the initial approach [s]."""

B_DISPATCH_MARGIN = 0.50
"""Time reserved between finishing the search and first motion [s]."""

B_START_SEARCH_STEP = 0.5
"""Time between B start-phase candidates [s]."""

B_START_SEARCH_WINDOW = 30.0
"""B searches approximately one full plate revolution after earliest_start [s]."""

B_MIN_JOINT_MARGIN = math.radians(2.0)
"""Reject B schedules with a smaller margin to the joint/wrist limits."""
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
            point.
    """

    start_time: float
    joint_margin: float
    steps: tuple[SimulatedStep, ...]


@dataclasses.dataclass(frozen=True, eq=False)
class AutomaticBRun:
    """B preflight: timed approach, five-second tracking and descent.

    The return is handled online, as in the improved trajectory branch.
    This is NOT a collision-clearance or safe-return guarantee.
    """

    initial_angles: JointConfig
    approach_send_time: float
    sync_time: float
    approach_pose: Pose
    approach_angles: JointConfig
    approach_turn: HoopTurn
    start_angles: JointConfig
    start_turn: HoopTurn
    run: RunSchedule
    joint_margin: float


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


def find_automatic_b_run(  # noqa: PLR0913
    planner: RodPlanner,
    kinematics: Kinematics,
    initial_angles: JointConfig,
    initial_turn: HoopTurn,
    *,
    now: float,
    earliest_start: float,
    lead_time_bias: float = 0.0,
    table_angular_speed: float = 0.2,
) -> AutomaticBRun | None:
    """Choose a B start using the short descent search from the older branch.

    The timed approach and five-second tracking are still preflighted. The
    simulated run checks the descent and bottom wait, but NOT the return.
    Returning is handled online by PuzzleMode, as in the improved branch.
    This is no assurance that the arm can exit the rotating rod safely.
    """
    candidates: list[AutomaticBRun] = []
    best_short_margin = -math.inf
    rejected: Counter[str] = Counter()
    examples: dict[str, str] = {}

    def record_rejection(stage: str, reason: str) -> None:
        rejected[stage] += 1
        examples.setdefault(stage, reason)

    rotation_period = 2 * math.pi / max(0.02, abs(table_angular_speed))
    # One full table revolution is enough to test every unique phase.
    horizon = earliest_start + min(B_START_SEARCH_WINDOW, rotation_period)
    candidate_count = math.floor((horizon - earliest_start) /
                                 B_START_SEARCH_STEP) + 1
    for index in range(candidate_count):
        start_time = earliest_start + index * B_START_SEARCH_STEP
        sync_time = start_time - B_TRACK_SECONDS
        stage = "approach IK"
        try:
            approach_turn, approach_angles = choose_hoop_turn(
                planner, kinematics, _SYNC_INDEX, sync_time, initial_angles,
                previous_turn=initial_turn, can_flip=True,
            )
            approach_pose = planner.get_hoop_pose(
                sync_time, _SYNC_INDEX, approach_turn
            )
            approach_duration = control.get_lead_time(control.get_move_time(
                initial_angles, approach_angles, kinematics.joint_speeds,
            )) + max(0.0, lead_time_bias)
            approach_send_time = (
                sync_time - approach_duration - B_APPROACH_EARLY_MARGIN
            )
            if approach_send_time < now + B_DISPATCH_MARGIN:
                record_rejection(
                    "approach timing",
                    f"need send at {approach_send_time - now:+.2f}s "
                    f"relative to search start, require >= "
                    f"{B_DISPATCH_MARGIN:.2f}s",
                )
                continue
            margin = _get_joint_margin(approach_angles, kinematics.joint_limits)
            angles, turn = approach_angles, approach_turn
            previous_time = sync_time
            for sample in range(1, round(B_TRACK_SECONDS /
                                         B_TRACK_SAMPLE_STEP) + 1):
                stage = f"tracking sample {sample}"
                sample_time = sync_time + sample * B_TRACK_SAMPLE_STEP
                turn, next_angles = choose_hoop_turn(
                    planner, kinematics, _SYNC_INDEX, sample_time, angles,
                    previous_turn=turn,
                )
                duration = control.get_lead_time(control.get_move_time(
                    angles, next_angles, kinematics.joint_speeds,
                )) + max(0.0, lead_time_bias)
                if duration > sample_time - previous_time:
                    raise NoJointConfigError(
                        "Robot cannot keep up with point 0 during B tracking."
                    )
                margin = min(margin, _get_joint_margin(
                    next_angles, kinematics.joint_limits,
                ))
                angles, previous_time = next_angles, sample_time
            stage = "descent (better-branch search)"
            run_failures: list[str] = []
            run = _simulate_run(
                planner, kinematics, angles, turn, start_time,
                lead_time_bias=lead_time_bias,
                rejection_details=run_failures,
                include_return=False,
            )
            if run is None:
                record_rejection(stage, run_failures[0] if run_failures
                                 else "simulation rejected without details")
                continue
            margin = min(margin, run.joint_margin)
            if margin < B_MIN_JOINT_MARGIN:
                best_short_margin = max(best_short_margin, margin)
                record_rejection(
                    "joint/wrist margin",
                    f"minimum {math.degrees(margin):.2f} deg, "
                    f"required {math.degrees(B_MIN_JOINT_MARGIN):.2f} deg",
                )
                continue
        except (NoJointConfigError, ValueError) as error:
            record_rejection(stage, str(error))
            continue
        candidates.append(AutomaticBRun(
            initial_angles=JointConfig(np.asarray(initial_angles).copy()),
            approach_send_time=approach_send_time,
            sync_time=sync_time,
            approach_pose=approach_pose,
            approach_angles=JointConfig(np.asarray(approach_angles).copy()),
            approach_turn=approach_turn,
            start_angles=JointConfig(np.asarray(angles).copy()),
            start_turn=turn,
            run=run,
            joint_margin=margin,
        ))
    _LOGGER.warning(
        "B preflight diagnostic: %d candidates checked; %d accepted.",
        candidate_count, len(candidates),
    )
    for stage, count in rejected.most_common():
        _LOGGER.warning(
            "B preflight rejected %d at %s; example: %s",
            count, stage, examples[stage],
        )
    if not candidates:
        if best_short_margin > -math.inf:
            _LOGGER.warning(
                "B best rejected joint/wrist margin: %.2f deg; "
                "the required minimum remains %.2f deg.",
                math.degrees(best_short_margin),
                math.degrees(B_MIN_JOINT_MARGIN),
            )
        return None
    # Prefer the earliest of the starts whose joint margin is near the best.
    best_margin = max(candidate.joint_margin for candidate in candidates)
    return next(
        candidate for candidate in candidates
        if candidate.joint_margin >= best_margin - JOINT_MARGIN_TOLERANCE
    )


def find_run_schedule(  # noqa: PLR0913
    planner: RodPlanner,
    kinematics: Kinematics,
    joint_angles: JointConfig,
    hoop_turn: HoopTurn,
    *,
    now: float,
    earliest_start: float,
    collision_scene: "CollisionScene | None" = None,
    lead_time_bias: float = 0.0,
    guard_prepare_lead: float = GUARD_PREPARE_LEAD,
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
    # Keep the original schedule search and timing unchanged. When requested,
    # only validate the already planned trajectories, in preferred order.
    start_angles_at_each_time: dict[int, JointConfig] = {}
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
        candidate_start_angles = JointConfig(np.asarray(joint_angles).copy())
        if collision_scene is None:
            schedule = _simulate_run(
                planner, kinematics, joint_angles, hoop_turn, start_time,
                lead_time_bias=lead_time_bias,
                guard_prepare_lead=guard_prepare_lead,
            )
        else:
            schedule = _simulate_run(
                planner, kinematics, joint_angles, hoop_turn, start_time,
                guarded=True, lead_time_bias=lead_time_bias,
                guard_prepare_lead=guard_prepare_lead,
            )
        if schedule is not None:
            schedules.append(schedule)
            start_angles_at_each_time[id(schedule)] = candidate_start_angles
    if collision_scene is None:
        return _choose_schedule(schedules)
    from hoop_guide.collision_schedule import first_schedule_collision

    while schedules:
        chosen = _choose_schedule(schedules)
        assert chosen is not None
        collision = first_schedule_collision(
            chosen, start_angles_at_each_time[id(chosen)], collision_scene
        )
        if collision is None:
            return chosen
        _LOGGER.info(
            "Schedule starting at %.3f rejected: %s index %d, %s",
            chosen.start_time, collision.phase, collision.path_index,
            collision.message,
        )
        schedules.remove(chosen)
    return None


def find_waiting_run_schedules(
    planner: RodPlanner,
    kinematics: Kinematics,
    joint_angles: JointConfig,
    hoop_turn: HoopTurn,
    *,
    now: float,
    collision_scene: "CollisionScene | None" = None,
) -> tuple[WaitingStart, ...]:
    """Returns the runs that go through with the hoop waiting standing.

    For rod D, whose synchronization point cannot be followed for long. The
    hoop moves to where the synchronization point is at the start and
    stands there, the rod turns toward it. Starts are tried every
    WAITING_SEARCH_STEP up to now + WAITING_SEARCH_WINDOW. A start goes when
    the hoop sent there now can stand there WAIT_MARGIN before it, the rod
    passes the standing hoop from its earliest arrival on (is_clear_of_rod)
    and the run from the start goes through as in find_run_schedule. Which
    one to take is decided after the search, see choose_waiting_start.

    Args:
        planner: Path of the hoop.
        kinematics: Joint configurations and speeds of the robot.
        joint_angles: Joint angles now, before the move to the waiting pose
            [rad].
        hoop_turn: How the hoop is turned now, see HoopTurn.
        now: time.monotonic now [s].

    Returns:
        The runs that go through, the earliest first.
    """
    waiting_starts: list[WaitingStart] = []
    for search_index in range(
        1, round(WAITING_SEARCH_WINDOW / WAITING_SEARCH_STEP) + 1
    ):
        start_time = now + search_index * WAITING_SEARCH_STEP
        try:
            waiting_turn, waiting_angles = choose_hoop_turn(
                planner,
                kinematics,
                _SYNC_INDEX,
                start_time,
                joint_angles,
                previous_turn=hoop_turn,
                can_flip=True,
            )
        except (NoJointConfigError, ValueError):
            continue
        lead_time = control.get_lead_time(
            control.get_move_time(
                joint_angles, waiting_angles, kinematics.joint_speeds
            )
        ) + (GUARD_PREPARE_LEAD if collision_scene is not None else 0.0)
        if now + lead_time + WAIT_MARGIN > start_time:
            continue
        waiting_pose = planner.get_hoop_pose(
            start_time, _SYNC_INDEX, waiting_turn
        )
        if not _is_rod_clear_while_waiting(
            planner, waiting_pose, now + lead_time, start_time
        ):
            continue
        if collision_scene is None:
            schedule = _simulate_run(
                planner, kinematics, waiting_angles, waiting_turn, start_time
            )
        else:
            schedule = _simulate_run(
                planner, kinematics, waiting_angles, waiting_turn, start_time,
                guarded=True,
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
    return tuple(waiting_starts)


def choose_waiting_start(
    waiting_starts: tuple[WaitingStart, ...], sent_time: float,
    *,
    collision_scene: "CollisionScene | None" = None,
    starting_angles: JointConfig | None = None,
) -> WaitingStart | None:
    """Returns the run to take when the move to it is sent at sent_time.

    Of the runs whose hoop still stands WAIT_MARGIN in the waiting pose
    before the start, the earliest within JOINT_MARGIN_TOLERANCE of the
    largest joint margin, as in find_run_schedule.

    Args:
        waiting_starts: Runs from find_waiting_run_schedules.
        sent_time: time.monotonic when the move to the waiting pose is sent
            [s].

    Returns:
        The chosen run, None when every start is too near.
    """
    in_time = [
        waiting_start
        for waiting_start in waiting_starts
        if sent_time + waiting_start.lead_time + WAIT_MARGIN
        <= waiting_start.schedule.start_time
    ]
    if collision_scene is not None:
        if starting_angles is None:
            raise ValueError("Missing starting angles for waiting collision check.")
        from hoop_guide.collision_planning import CollisionInterval
        from hoop_guide.collision_planning import check_candidate_transition
        from hoop_guide.collision_schedule import first_schedule_collision

        while in_time:
            chosen = _choose_schedule([item.schedule for item in in_time])
            assert chosen is not None
            waiting = next(item for item in in_time if item.schedule is chosen)
            arrival = sent_time + waiting.lead_time
            preparation_end = sent_time + GUARD_PREPARE_LEAD
            preparation = check_candidate_transition(
                starting_angles, starting_angles,
                CollisionInterval(collision_scene, sent_time, preparation_end),
            )
            movement = (
                check_candidate_transition(
                    starting_angles, waiting.joint_angles,
                    CollisionInterval(collision_scene, preparation_end, arrival),
                ) if preparation.collision is None else preparation
            )
            stationary = None
            if movement.collision is None and arrival < chosen.start_time:
                stationary = check_candidate_transition(
                    waiting.joint_angles, waiting.joint_angles,
                    CollisionInterval(collision_scene, arrival, chosen.start_time),
                )
            collision = first_schedule_collision(
                chosen, waiting.joint_angles, collision_scene
            ) if movement.collision is None and (
                stationary is None or stationary.collision is None
            ) else None
            if (movement.collision is None and
                    (stationary is None or stationary.collision is None) and
                    collision is None):
                return waiting
            _LOGGER.info(
                "Waiting start %.3f rejected by sampled robot collision check",
                chosen.start_time,
            )
            in_time.remove(waiting)
        return None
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


def _is_rod_clear_while_waiting(
    planner: RodPlanner, hoop_pose: Pose, first_time: float, start_time: float
) -> bool:
    """Returns True when the rod passes the hoop standing in the pose.

    Checked every ROD_CHECK_STEP at most, from first_time to start_time.
    """
    check_count = max(1, math.ceil((start_time - first_time) / ROD_CHECK_STEP))
    return all(
        is_clear_of_rod(hoop_pose, planner.get_rod_points(float(time)))
        for time in np.linspace(first_time, start_time, check_count + 1)
    )


def _simulate_run(
    planner: RodPlanner,
    kinematics: Kinematics,
    joint_angles: JointConfig,
    hoop_turn: HoopTurn,
    start_time: float,
    *,
    guarded: bool = False,
    lead_time_bias: float = 0.0,
    guard_prepare_lead: float = GUARD_PREPARE_LEAD,
    rejection_details: list[str] | None = None,
    include_return: bool = True,
) -> RunSchedule | None:
    """Simulates the run; optionally skips ascent, as in the older branch."""
    last_index = planner.point_count - 1
    time, angles, turn = start_time, joint_angles, hoop_turn
    steps: list[SimulatedStep] = []
    margin = math.inf

    def simulate(phase: RunPhase, index: int) -> None:
        nonlocal time, angles, turn, margin
        try:
            step, step_margin = _simulate_step(
                planner, kinematics, phase, index, time, angles, turn,
                guarded=guarded, lead_time_bias=lead_time_bias,
                guard_prepare_lead=guard_prepare_lead,
            )
        except (NoJointConfigError, ValueError) as error:
            if rejection_details is not None:
                rejection_details.append(
                    f"{phase.value} point {index}: {error}"
                )
            raise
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
        if include_return:
            for index in range(last_index - 1, _SYNC_INDEX - 1, -1):
                simulate(RunPhase.UP, index)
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
    *,
    guarded: bool = False,
    lead_time_bias: float = 0.0,
    guard_prepare_lead: float = GUARD_PREPARE_LEAD,
) -> tuple[SimulatedStep, float]:
    """Simulates PuzzleMode._step.

    Returns:
        The step and the smallest joint margin around its arrival, see
        _get_joint_margin [rad].

    Raises:
        NoJointConfigError: The point is not reachable around the arrival.
        ValueError: The planner cannot give a pose for the point.
    """
    # In guarded mode actual dispatch is reserved for after preparation.
    # The simulation stores the command time (not preparation time), so
    # collision_schedule checks the intervening stationary wait separately.
    if guarded:
        sent_time += guard_prepare_lead
    step = plan_step(
        planner,
        kinematics,
        index,
        sent_time,
        joint_angles,
        hoop_turn=hoop_turn,
        lead_time_bias=lead_time_bias,
    )
    joint_margin = _get_joint_margin(step.joint_angles, kinematics.joint_limits)
    for time_offset in (-TIME_MARGIN, TIME_MARGIN):
        nearby_pose = planner.get_hoop_pose(
            step.arrival_time + time_offset, index, step.hoop_turn
        )
        nearby_angles = kinematics.choose_joint_config(
            nearby_pose, joint_angles
        )
        check_wrist_bend(nearby_angles)
        joint_margin = min(
            joint_margin,
            _get_joint_margin(nearby_angles, kinematics.joint_limits),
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


def _get_joint_margin(
    joint_angles: JointConfig, joint_limits: tuple[JointConfig, JointConfig]
) -> float:
    """Returns how far the joints are from where they must not get [rad].

    The smaller of the smallest distance of a joint from its limit and of
    the distance of the wrist from its singularity, see get_wrist_margin.
    """
    lowest, highest = joint_limits
    limit_margin = float(
        np.min(np.minimum(joint_angles - lowest, highest - joint_angles))
    )
    return min(limit_margin, get_wrist_margin(joint_angles))
