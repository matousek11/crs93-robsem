"""Run of one puzzle: the hoop goes through the rod of the rotating plate."""

import logging
import math
import time
from collections.abc import Callable
from types import TracebackType
from typing import Protocol
from typing import Self

from hoop_guide.estimation import TableMotion
from hoop_guide.estimation import refine_table_motion
from hoop_guide.keyboard import Key
from hoop_guide.planning import HoopTurn
from hoop_guide.planning import Kinematics
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import Planning
from hoop_guide.planning import RodPlanner
from hoop_guide.planning import plan_step
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.plate import PlatePose
from hoop_guide.plate import estimate_plate_pose
from hoop_guide.plate import estimate_marker_plate_poses
from hoop_guide.plate_tracker import CAMERA_LATENCY
from hoop_guide.plate_tracker import PLATE_SAMPLE_COUNT
from hoop_guide.plate_tracker import PlateTracker
from hoop_guide.rods import Puzzle
from hoop_guide.run_check import get_hoop_offset
from hoop_guide.run_check import get_plate_error
from hoop_guide.run_schedule import BOTTOM_WAIT
from hoop_guide.run_schedule import MIN_JOINT_MARGIN
from hoop_guide.run_schedule import SEARCH_WINDOW
from hoop_guide.run_schedule import WAIT_MARGIN
from hoop_guide.run_schedule import RunPhase
from hoop_guide.run_schedule import RunSchedule
from hoop_guide.run_schedule import WaitingStart
from hoop_guide.run_schedule import choose_waiting_start
from hoop_guide.run_schedule import find_run_schedule
from hoop_guide.run_schedule import find_waiting_run_schedules
from hoop_guide.run_schedule import get_heading_time_shift
from hoop_guide.run_schedule import get_turn_time
from hoop_guide.run_schedule import retime_waiting_start
from hoop_guide.swept_collision import CollisionCorridor
from hoop_guide.swept_collision import certify_descent
from hoop_guide.types import Homography
from hoop_guide.types import JointConfig
from hoop_guide.types import Pose
from hoop_guide.vision import Frame

logger = logging.getLogger(__name__)


class CollisionCorridorError(RuntimeError):
    """The new motion leaves the offline-checked D collision corridor."""


MEASUREMENT_TIMEOUT = 35.0
"""Longest wait for the frames the table motion is measured from [s].

PLATE_SAMPLE_COUNT frames take about 11.5 s, the rest is for frames where
the markers are hidden.
"""

FRAME_POLL_PERIOD = 0.02
"""Time between two looks for a new camera frame [s]."""

MOTION_POLL_PERIOD = 0.02
"""Time between two questions whether the robot still moves [s]."""

# The table turned once in 28 s in the lab on 2026-12-01, at 0.22 rad/s.
BACK_OUT_HOLD_TIMEOUT = 30.0
"""Longest time the hoop follows a path point on the way up while the next
one is out of reach, about one turn of the table [s]."""

# The plate was 15 deg ahead of its prediction at the start of rod D in the
# lab on 2026-12-01, 130 s after the measurement: the angular velocity was
# about 0.9 % low.
REFINE_SAMPLE_COUNT = 10
"""Number of new plate poses the table motion is refined with before the
hoop moves to the start of rod D, about 2 s of frames."""

REFINE_TIMEOUT = 5.0
"""Longest wait for the REFINE_SAMPLE_COUNT plate poses [s]."""

# The search of 2026-12-01 simulated with the motion of 14 s of frames, the
# start then moved by up to 25 deg. The error of the fitted slope falls with
# the measured time to the power of 1.5.
SEARCH_BASELINE = 30.0
"""Time the plate poses span before the search of rod D [s]."""

FINAL_REFINE_LEAD = 1.0
"""How long before the start of rod D the table motion is refined from the
frames seen while the hoop waits [s]."""

MIN_WAITING_SAMPLES = 3
"""Fewest plate poses seen while the hoop waits that refine the motion."""

KEY_POLL_PERIOD = 0.02
"""Time between two looks for a key press while the robot stands [s]."""

D_SEARCH_TIME_LIMIT = 120.0
"""Maximum wall-clock budget for rod D planning after the measurement [s]."""

# Measured on 2026-11-25: with tilts the search took up to 8.3 s on a
# laptop, the lab computer was about twice slower.
INITIAL_SEARCH_TIME = 10.0
"""Expected time of the first start search [s]. Later searches expect the
time the previous one took."""

SEARCH_TIME_MARGIN = 1.5
"""How many times the expected search time the earliest tried start is
after the search begins."""

MIN_START_DELAY = 1.0
"""Shortest time from the search to the earliest tried start [s]."""

ROD_VELOCITY_TIME = 0.1
"""Time over which the velocity of the rod is taken for the log [s]."""

_SYNC_INDEX = 0
_MILLIMETERS_PER_METER = 1000.0


class PuzzleMotion(Kinematics, Protocol):
    """Moving the hoop."""

    def get_joint_angles(self) -> JointConfig:
        """Returns the joint angles measured by the controller."""

    def get_hoop_pose(self) -> Pose:
        """Returns the hoop pose computed from the measured joint angles."""

    def move_to_ik(self, hoop_pose: Pose) -> None:
        """Starts a move that puts the hoop into the pose.

        Raises:
            NoJointConfigError: The pose cannot be reached, nothing is sent
                to the robot.
        """

    def move_to_joint_config(self, joint_config: JointConfig) -> None:
        """Starts a move to the joint angles.

        Raises:
            ValueError: The joint angles are outside the limits of the robot,
                nothing is sent.
        """

    def is_in_motion(self) -> bool:
        """Returns True while the robot is still moving."""


class HomeRobot(Protocol):
    """Robot that can return to its home position."""

    def soft_home(self) -> None:
        """Moves the robot to the home position."""


class FrameSource(Protocol):
    """Source of camera frames."""

    @property
    def latest(self) -> Frame | None:
        """The newest Frame, None before the first one arrives."""


class KeyPoller(Protocol):
    """Key presses of the operator, read while used as a context."""

    def __enter__(self) -> Self:
        """Starts reading single key presses."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stops reading single key presses."""

    def poll_key(self) -> Key | None:
        """Returns a waiting key press at once, None when there is none."""

    def discard_pending(self) -> None:
        """Drops key presses that arrived while nobody was reading."""


class Reporter(Protocol):
    """Messages for the operator."""

    def info(self, message: str) -> None:
        """Shows an information message."""

    def warning(self, message: str) -> None:
        """Shows a warning."""


class Clock(Protocol):
    """Time on the clock of the camera frames."""

    def now(self) -> float:
        """Returns time.monotonic [s]."""

    def sleep(self, seconds: float) -> None:
        """Waits for the time [s]."""


class SystemClock:
    """time.monotonic and time.sleep."""

    def now(self) -> float:
        """Returns time.monotonic [s]."""
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        """Waits for the time [s]."""
        time.sleep(seconds)


class PuzzleMode:
    """Guides the hoop through the rod of the chosen puzzle.

    A run measures the table motion from the first PLATE_SAMPLE_COUNT frames
    with the plate, moves the hoop to the synchronization point above the
    rod and follows the rotation there. Enter searches for a start whose
    whole run goes through, see find_run_schedule, the hoop keeps following
    the point until then. Then it goes down the rod point by point, follows
    the last point for BOTTOM_WAIT, goes back out to the synchronization
    point and returns home. Every step is aimed where the rod is when the
    robot arrives, the time of the move at full joint speeds times
    MOVE_TIME_FACTOR plus MOVE_OVERHEAD, and waits until the robot stands
    still.

    The synchronization point of rod D cannot be followed for long. It
    searches automatically for at most 120 s after measuring the table,
    moves to the waiting pose and stands still until the selected start.

    The c key stops the run where it is before the hoop goes down. On the
    rod it and an unreachable point both turn the hoop back out of the rod,
    because the rotating rod would push a standing hoop. Going back out is
    not stopped by c.

    Args:
        motion: Moves the hoop.
        robot: Returns the robot home at the end.
        frames: Camera frames, None without a camera.
        keyboard: Key presses of the operator.
        reporter: Messages for the operator.
        homography: Calibrated image to table plane homography, None when
            none is saved.
        plate_height: Height of the plate top surface above the robot base
            [m], None when not measured.
        clock: Time of the camera frames.
    """

    def __init__(  # noqa: PLR0913
        self,
        motion: PuzzleMotion,
        robot: HomeRobot,
        frames: FrameSource | None,
        keyboard: KeyPoller,
        reporter: Reporter,
        *,
        homography: Homography | None,
        plate_height: float | None = PLATE_HEIGHT,
        clock: Clock | None = None,
    ) -> None:
        self._motion = motion
        self._robot = robot
        self._frames = frames
        self._keyboard = keyboard
        self._reporter = reporter
        self._homography = homography
        self._plate_height = plate_height
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._hoop_turn = HoopTurn()
        self._expected_search_time = INITIAL_SEARCH_TIME
        self._table_motion: TableMotion | None = None
        self._plate_samples: tuple[tuple[float, PlatePose], ...] = ()
        self._planned_sent_times: dict[tuple[RunPhase, int], float] = {}
        self._search_cancelled = False
        self._collision_corridor: CollisionCorridor | None = None
        self._corridor_occurrences: dict[tuple[RunPhase, int], int] = {}

    def run(self, puzzle: Puzzle) -> None:
        """Goes through the rod of the puzzle, until done or stopped.

        Args:
            puzzle: Puzzle whose rod the hoop goes through.
        """
        logger.info("Puzzle %s started.", puzzle.value)
        frames, homography = self._frames, self._homography
        plate_height = self._plate_height
        if frames is None or homography is None or plate_height is None:
            self._warn(self._missing_requirement())
            return
        self._hoop_turn = HoopTurn()
        with self._keyboard:
            self._keyboard.discard_pending()
            table_motion = self._measure_table_motion(frames, homography)
            if table_motion is None:
                return
            self._table_motion = table_motion
            if puzzle is Puzzle.D:
                logger.info(
                    "D plate measurement quality: %s",
                    self._describe_plate_error(),
                )
            self._planned_sent_times = {}
            self._collision_corridor = None
            self._corridor_occurrences = {}
            planner = RodPlanner(puzzle, table_motion, plate_height)
            if puzzle is Puzzle.D:
                started_planner = self._wait_at_the_start(planner)
                if started_planner is None:
                    return
                planner = started_planner
            elif not self._synchronize(planner):
                return
            last_index = planner.point_count - 1
            try:
                reached_index = self._go_down(planner, last_index)
                if not self._go_back_out(planner, reached_index):
                    return
            except CollisionCorridorError as error:
                self._warn(
                    "D collision corridor no longer valid:"
                    f" {error}. No further automatic motion commanded."
                    " Stop the rotating table and use the emergency stop"
                    " if contact is imminent; recovery is not prevalidated."
                )
                return
        self._info("Puzzle done, returning home.")
        self._robot.soft_home()

    def _missing_requirement(self) -> str:
        """Returns what a run misses, called when something is missing."""
        if self._frames is None:
            return "Puzzle modes need the camera of the real robot."
        if self._homography is None:
            return "No homography is saved, calibrate in Manual move first."
        return "Plate height is not set, fill PLATE_HEIGHT in."

    def _measure_table_motion(
        self, frames: FrameSource, homography: Homography
    ) -> TableMotion | None:
        """Collects plate poses from new frames, None when stopped or late."""
        self._info(
            f"Measuring the table motion from {PLATE_SAMPLE_COUNT} frames..."
        )
        tracker = PlateTracker(homography)
        deadline = self._clock.now() + MEASUREMENT_TIMEOUT
        last_timestamp: float | None = None
        while tracker.motion is None:
            if self._keyboard.poll_key() is Key.STOP:
                self._info("Stopped.")
                return None
            if self._clock.now() > deadline:
                self._warn(
                    f"The plate was not seen in {PLATE_SAMPLE_COUNT} frames"
                    f" within {MEASUREMENT_TIMEOUT:.0f} s, check the markers."
                )
                return None
            frame = frames.latest
            if frame is not None and frame.timestamp != last_timestamp:
                tracker.update(frame)
                last_timestamp = frame.timestamp
            self._clock.sleep(FRAME_POLL_PERIOD)
        self._plate_samples = tracker.samples
        direction = "left" if tracker.motion.is_rotating_leftwise else "right"
        self._info(
            f"The table turns {direction} at"
            f" {abs(tracker.motion.angular_velocity):.3f} rad/s."
        )
        return tracker.motion

    def _synchronize(self, planner: RodPlanner) -> bool:
        """Follows the synchronization point until the start, False if stopped.

        Enter searches for a start whose whole run goes through, see
        find_run_schedule. The hoop keeps following the point until then.
        """
        self._info("Moving to the synchronization point.")
        try:
            self._step(planner, _SYNC_INDEX, can_flip=True)
            self._info(
                "At the synchronization point. Press Enter to go down the rod,"
                " c to stop."
            )
            start_time: float | None = None
            while start_time is None or self._clock.now() < start_time:
                key = self._keyboard.poll_key()
                if key is Key.STOP:
                    self._info("Stopped.")
                    return False
                if key is Key.ENTER and start_time is None:
                    start_time = self._find_start_time(planner)
                self._step(planner, _SYNC_INDEX)
            return True
        except (NoJointConfigError, ValueError) as error:
            self._warn(f"Synchronization point is out of reach: {error}")
            return False

    def _find_start_time(self, planner: RodPlanner) -> float | None:
        """Searches for a safe start and reports it, None when there is none.

        The earliest tried start is SEARCH_TIME_MARGIN times the time of the
        previous search after now, so the search ends before it. The
        simulated steps of the chosen run go to the log, and their send
        times are kept to compare the real steps with them.
        """
        search_start = self._clock.now()
        start_delay = max(
            MIN_START_DELAY, SEARCH_TIME_MARGIN * self._expected_search_time
        )
        schedule = find_run_schedule(
            planner,
            self._motion,
            self._motion.get_joint_angles(),
            self._hoop_turn,
            now=search_start,
            earliest_start=search_start + start_delay,
        )
        search_time = self._clock.now() - search_start
        self._expected_search_time = search_time
        if schedule is None:
            self._warn(
                f"No run down the rod goes through within {SEARCH_WINDOW:.0f}"
                " s, the hoop stays at the synchronization point. Press Enter"
                " to search again, c to stop."
            )
            return None
        if schedule.start_time < self._clock.now():
            self._warn(
                f"The search took {search_time:.1f} s, longer than the"
                f" {start_delay:.1f} s expected, and the start has passed."
                " Press Enter to search again, c to stop."
            )
            return None
        self._accept_schedule(schedule, search_time)
        remaining_time = schedule.start_time - self._clock.now()
        self._info(f"Going down the rod in {remaining_time:.1f} s.")
        return schedule.start_time

    def _wait_at_the_start(self, planner: RodPlanner) -> RodPlanner | None:
        """Automatically plans rod D, then waits at its stationary start.

        The planning budget includes the baseline refinement, simulated
        runs and re-timing the chosen pose. No robot move is sent until all
        these checks finish within D_SEARCH_TIME_LIMIT. A stop key can also
        cancel the search. While waiting, the start phase is refined as in
        the original implementation.
        """
        deadline = self._clock.now() + D_SEARCH_TIME_LIMIT
        self._search_cancelled = False
        self._info(
            f"Searching automatically for rod D for at most"
            f" {D_SEARCH_TIME_LIMIT:.0f} s; press c to cancel."
        )
        found = self._find_waiting_start(planner, deadline)
        if self._search_cancelled:
            self._info("Stopped before the approach.")
            return None
        if found is None or self._clock.now() >= deadline:
            self._warn(
                "No feasible rod D start found and validated within"
                f" the {D_SEARCH_TIME_LIMIT:.0f} s planning budget."
                " No move commanded."
            )
            return None
        waiting_start, planner = found
        if self._poll_search_stop():
            self._info("Stopped before the approach.")
            return None
        # All planning, including camera refinement, must finish BEFORE
        # the first motion. Do not send an expired waiting configuration.
        if self._clock.now() >= deadline:
            self._warn("Rod D planning expired. No move commanded.")
            return None
        try:
            self._motion.move_to_joint_config(waiting_start.joint_angles)
        except ValueError as error:
            self._warn(f"Waiting pose is out of reach: {error}")
            return None
        self._hoop_turn = waiting_start.hoop_turn
        while self._motion.is_in_motion():
            self._clock.sleep(MOTION_POLL_PERIOD)
        start_time = waiting_start.schedule.start_time
        if self._collision_corridor is not None:
            if max(abs(
                self._motion.get_joint_angles() - waiting_start.joint_angles
            )) > math.radians(1.0):
                self._warn(
                    "D waiting joints differ from collision preflight."
                    " No descent; stop the table before any recovery."
                )
                return None
        time_to_start = start_time - self._clock.now()
        if time_to_start < 0.0:
            self._warn(
                f"The hoop reached the waiting pose"
                f" {-time_to_start:.1f} s after the start, returning home."
            )
            self._robot.soft_home()
            return None
        if time_to_start < WAIT_MARGIN:
            self._warn(
                f"The hoop reached the waiting pose only"
                f" {time_to_start:.1f} s before the start;"
                f" at least {WAIT_MARGIN:.0f} s is required."
                " No descent, returning home."
            )
            self._robot.soft_home()
            return None
        new_samples: list[tuple[float, PlatePose]] = []
        is_refined = False
        while self._clock.now() < start_time:
            if self._keyboard.poll_key() is Key.STOP:
                self._info("Stopped, returning home.")
                self._robot.soft_home()
                return None
            self._take_plate_sample(new_samples)
            if not is_refined and start_time - self._clock.now() <= (
                FINAL_REFINE_LEAD
            ):
                is_refined = True
                if (self._collision_corridor is not None
                        and len(new_samples) < MIN_WAITING_SAMPLES):
                    self._warn(
                        "D cannot revalidate collision preflight:"
                        " too few visible plate frames. Stop the table"
                        " before recovery; no descent."
                    )
                    return None
                old_start = start_time
                planner, start_time = self._refine_start(
                    planner, start_time, new_samples
                )
                if self._collision_corridor is not None:
                    shifted = self._collision_corridor.shifted(
                        start_time - old_start
                    )
                    expected = shifted.start_heading
                    plate_now = planner.table_motion.predict(start_time)
                    actual = plate_now.heading
                    if shifted.start_plate_xy is not None and math.hypot(
                        plate_now.x - shifted.start_plate_xy[0],
                        plate_now.y - shifted.start_plate_xy[1],
                    ) > 0.003:
                        self._warn(
                            "D plate center moved beyond the collision"
                            " preflight tolerance; no descent."
                            " Stop the table before recovery."
                        )
                        return None
                    if abs(math.remainder(
                        expected - actual, 2 * math.pi
                    )) > math.radians(1.0):
                        self._warn(
                            "D camera phase changed beyond the collision"
                            " preflight tolerance; no descent."
                            " Stop the table before recovery."
                        )
                        return None
                    if start_time <= self._clock.now():
                        self._warn(
                            "D final phase correction moved start into the"
                            " past; no descent. Stop the table before recovery."
                        )
                        return None
                    self._collision_corridor = shifted
            self._clock.sleep(KEY_POLL_PERIOD)
        if self._collision_corridor is not None and not is_refined:
            self._warn(
                "D start passed before collision phase revalidation;"
                " no descent. Stop the table before recovery."
            )
            return None
        return planner

    def _poll_search_stop(self) -> bool:
        """Records a c key pressed during the automatic D search."""
        if self._search_cancelled:
            return True
        if self._keyboard.poll_key() is Key.STOP:
            self._search_cancelled = True
        return self._search_cancelled

    def _refine_start(
        self,
        planner: RodPlanner,
        start_time: float,
        new_samples: list[tuple[float, PlatePose]],
    ) -> tuple[RodPlanner, float]:
        """Refines the table motion while the hoop waits, moves the start.

        The frames seen while the hoop stands give the longest time since the
        measurement. The start moves to when the plate has, by the refined
        motion, the heading it was planned for, see get_heading_time_shift.
        With fewer than MIN_WAITING_SAMPLES plate poses, the arm may hide
        the markers, nothing changes.

        Returns:
            The path with the refined table motion and the start [s].
        """
        planned_motion = planner.table_motion
        if len(new_samples) < MIN_WAITING_SAMPLES:
            self._info(
                f"The plate was seen in {len(new_samples)} frames while the"
                " hoop waited, the table motion is not refined."
            )
            return planner, start_time
        planner = self._fit_refined_motion(
            planner, new_samples, "at the start", start_time
        )
        time_shift = get_heading_time_shift(
            planned_motion, planner.table_motion, start_time
        )
        self._planned_sent_times = {
            key: sent_time + time_shift
            for key, sent_time in self._planned_sent_times.items()
        }
        return planner, start_time + time_shift

    def _find_waiting_start(
        self, planner: RodPlanner, deadline: float
    ) -> tuple[WaitingStart, RodPlanner] | None:
        """Searches for a start of rod D, None when there is none in time.

        The table motion is refined from new frames first, until they span
        SEARCH_BASELINE from the measurement, so the search simulates the
        table as it turns: on 2026-12-01 the motion measured
        from PLATE_SAMPLE_COUNT frames was up to 4 % off and the real runs
        went other ways than the simulated ones. Starts are tried for one
        turn of the table from SEARCH_TIME_MARGIN times the time of the
        previous search after now. The start is chosen when the search has
        ended, see choose_waiting_start. Then the motion is refined again and
        the start moved to the plate heading it was planned for, see
        retime_waiting_start.

        Returns:
            The run and the path with the refined table motion.
        """
        def should_abort() -> bool:
            return self._clock.now() >= deadline or self._poll_search_stop()

        if should_abort():
            return None
        planner = self._refine_table_motion(
            planner,
            "now",
            min_baseline=SEARCH_BASELINE,
            deadline=deadline,
            should_abort=should_abort,
        )
        if should_abort():
            return None
        search_start = self._clock.now()
        turn_time = get_turn_time(
            self._table_motion.angular_velocity
            if self._table_motion is not None
            else 0.0
        )
        waiting_starts = find_waiting_run_schedules(
            planner,
            self._motion,
            self._motion.get_joint_angles(),
            now=search_start,
            earliest_start=search_start
            + max(
                MIN_START_DELAY,
                SEARCH_TIME_MARGIN * self._expected_search_time,
            ),
            turn_time=turn_time,
            should_abort=should_abort,
        )
        search_time = self._clock.now() - search_start
        if should_abort():
            return None
        self._expected_search_time = search_time
        if not waiting_starts:
            self._warn(
                "No run down the rod with the joints"
                f" {math.degrees(MIN_JOINT_MARGIN):.0f} deg from their limits"
                " in one turn of the table."
            )
            return None
        waiting_start = choose_waiting_start(
            waiting_starts, self._clock.now(), turn_time
        )
        if waiting_start is None:
            self._warn(
                f"The search took {search_time:.1f} s, the hoop would not"
                " reach any start it found in time."
            )
            return None
        refined_planner = self._refine_table_motion(
            planner,
            "at the planned start",
            waiting_start.schedule.start_time,
            deadline=deadline,
            should_abort=should_abort,
        )
        if should_abort():
            return None
        # First consider the best joint-margin run. On a swept collision,
        # try the next good run without repeating expensive IK search.
        remaining = list(waiting_starts)
        rejected = 0
        last_retime_error: NoJointConfigError | None = None
        while remaining and not should_abort():
            original = choose_waiting_start(
                tuple(remaining), self._clock.now(), turn_time
            )
            if original is None:
                break
            # Remove the corresponding unshifted candidate exactly once.
            matching = next((
                index for index, candidate in enumerate(remaining)
                if candidate.hoop_turn == original.hoop_turn
                and abs(math.remainder(
                    candidate.schedule.start_time
                    - original.schedule.start_time,
                    turn_time,
                )) < 1e-4
                and max(abs(
                    candidate.joint_angles - original.joint_angles
                )) < 1e-5
            ), None)
            if matching is None:
                # Choose-with-shift can also choose a schedule after turns.
                matching = min(range(len(remaining)), key=lambda index: (
                    abs(remaining[index].schedule.joint_margin
                        - original.schedule.joint_margin)
                ))
            remaining.pop(matching)
            try:
                candidate = retime_waiting_start(
                    original, planner, refined_planner, self._motion,
                    joint_angles=self._motion.get_joint_angles(),
                    sent_time=self._clock.now(),
                )
            except NoJointConfigError as error:
                last_retime_error = error
                rejected += 1
                continue
            if should_abort():
                return None
            if not isinstance(self._motion, Planning) and getattr(
                self._robot, "is_real", False
            ):
                self._warn(
                    "Real robot has no supported collision preflight"
                    " kinematics. No move commanded."
                )
                return None
            if isinstance(self._motion, Planning):
                preflight_started = self._clock.now()
                corridor = certify_descent(
                    self._motion, refined_planner,
                    self._motion.get_joint_angles(), candidate.joint_angles,
                    preflight_started,
                    preflight_started + candidate.lead_time,
                    candidate.schedule.start_time,
                    candidate.schedule.steps,
                    should_abort=should_abort,
                )
                preflight_duration = (
                    self._clock.now() - preflight_started
                )
                if corridor is None:
                    logger.info(
                        "D J4-J6/hoop collision preflight rejected candidate"
                        " (%.2f s).", preflight_duration,
                    )
                    rejected += 1
                    continue
                self._collision_corridor = corridor
                logger.info(
                    "D J4-J6/hoop collision preflight passed:"
                    " minimum sampled clearance %.1f mm; checked"
                    " approach, wait, down and bottom in %.2f s.",
                    1000.0 * corridor.minimum_clearance,
                    preflight_duration,
                )
            self._accept_schedule(candidate.schedule, search_time)
            remaining_time = candidate.schedule.start_time - self._clock.now()
            self._info(
                "Moving to the start, going down the rod in"
                f" {remaining_time:.1f} s. Press c to stop and return home."
            )
            return candidate, refined_planner
        if last_retime_error is not None:
            self._warn(
                "The waiting pose of the refined table motion is out of"
                f" reach: {last_retime_error}"
            )
        if rejected:
            self._warn(
                f"D preflight rejected {rejected} candidate(s) for"
                " updated IK or J4-J6/hoop swept collisions."
                " No move commanded."
            )
        return None

    def _refine_table_motion(
        self,
        planner: RodPlanner,
        check_name: str,
        check_time: float | None = None,
        min_baseline: float = 0.0,
        deadline: float | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> RodPlanner:
        """Returns the path with the table motion refined from new frames.

        Collects at least REFINE_SAMPLE_COUNT new plate poses, and more until
        the plate poses span min_baseline from the first measured one, and
        fits the motion to them and all collected before, see
        refine_table_motion. Without them the path is returned unchanged.

        Args:
            planner: Path with the table motion so far.
            check_name: When the plate is compared for the log, e.g. "now".
            check_time: time.monotonic of that moment, now when None [s].
            min_baseline: Time the plate poses must span [s].
        """
        if not self._plate_samples:
            return planner
        baseline_end = self._plate_samples[0][0] + min_baseline
        remaining_time = baseline_end - self._clock.now()
        if remaining_time > 1.0:
            self._info(
                f"Collecting frames for {remaining_time:.0f} s, so the table"
                " motion is measured over a longer time..."
            )
        new_samples: list[tuple[float, PlatePose]] = []
        refine_deadline = max(self._clock.now(), baseline_end) + REFINE_TIMEOUT
        if deadline is not None:
            refine_deadline = min(refine_deadline, deadline)
        while (
            len(new_samples) < REFINE_SAMPLE_COUNT
            or new_samples[-1][0] < baseline_end
        ) and self._clock.now() < refine_deadline:
            if should_abort is not None and should_abort():
                break
            self._take_plate_sample(new_samples)
            self._clock.sleep(FRAME_POLL_PERIOD)
        if len(new_samples) < REFINE_SAMPLE_COUNT:
            self._info(
                f"The plate was seen in {len(new_samples)} new frames, the"
                " table motion is not refined."
            )
            return planner
        return self._fit_refined_motion(
            planner, new_samples, check_name, check_time
        )

    def _take_plate_sample(
        self, new_samples: list[tuple[float, PlatePose]]
    ) -> None:
        """Adds the plate pose of the newest frame, when it is new.

        Only a frame newer than every plate pose collected before, with the
        plate seen. Its time is the exposure, see CAMERA_LATENCY.
        """
        if self._frames is None or self._homography is None:
            return
        frame = self._frames.latest
        if frame is None:
            return
        exposure_time = frame.timestamp - CAMERA_LATENCY
        last_samples = new_samples or self._plate_samples
        if last_samples and exposure_time <= last_samples[-1][0]:
            return
        plate_pose = estimate_plate_pose(frame.markers, self._homography)
        if plate_pose is not None:
            new_samples.append((exposure_time, plate_pose))

    def _fit_refined_motion(
        self,
        planner: RodPlanner,
        new_samples: list[tuple[float, PlatePose]],
        check_name: str,
        check_time: float | None,
    ) -> RodPlanner:
        """Fits the motion to every plate pose and logs how it changed.

        Args:
            planner: Path with the table motion so far.
            new_samples: Plate poses not fitted yet, newer than the others.
            check_name: When the plate is compared for the log, e.g. "now".
            check_time: time.monotonic of that moment, now when None [s].

        Returns:
            The path with the refined motion.
        """
        table_motion = planner.table_motion
        self._plate_samples = (*self._plate_samples, *new_samples)
        refined_motion = refine_table_motion(table_motion, self._plate_samples)
        if check_time is None:
            check_time = self._clock.now()
        heading_change = math.remainder(
            refined_motion.predict(check_time).heading
            - table_motion.predict(check_time).heading,
            2 * math.pi,
        )
        baseline = self._plate_samples[-1][0] - self._plate_samples[0][0]
        self._info(
            "Table motion refined over"
            f" {baseline:.0f} s: {abs(refined_motion.angular_velocity):.4f}"
            f" rad/s instead of {abs(table_motion.angular_velocity):.4f}, the"
            f" plate {check_name} is {math.degrees(heading_change):+.1f} deg"
            " off the previous prediction."
        )
        self._table_motion = refined_motion
        logger.info(
            "D plate refinement quality: %s", self._describe_plate_error()
        )
        return planner.with_table_motion(refined_motion)

    def _accept_schedule(
        self, schedule: RunSchedule, search_time: float
    ) -> None:
        """Logs the simulated steps and keeps their send times.

        The real steps on the rod are compared with them, see _log_check.
        """
        self._log_schedule(schedule, search_time)
        self._planned_sent_times = {}
        for step in schedule.steps:
            self._planned_sent_times.setdefault(
                (step.phase, step.index), step.sent_time
            )

    def _log_schedule(self, schedule: RunSchedule, search_time: float) -> None:
        """Writes the simulated steps of a run to the log."""
        for step in schedule.steps:
            logger.info(
                "Simulated step %s to path point %d: sent at %+.3f s, arrives"
                " at %+.3f s, %s, joints %s deg.",
                step.phase.value,
                step.index,
                step.sent_time - schedule.start_time,
                step.arrival_time - schedule.start_time,
                _describe_turn(step.hoop_turn),
                [round(math.degrees(angle), 1) for angle in step.joint_angles],
            )
        logger.info(
            "Simulated run: %d steps, %.2f s from the start back to the"
            " synchronization point, joint margin %.1f deg, search took"
            " %.2f s.",
            len(schedule.steps),
            schedule.steps[-1].arrival_time - schedule.start_time,
            math.degrees(schedule.joint_margin),
            search_time,
        )

    def _go_down(self, planner: RodPlanner, last_index: int) -> int:
        """Goes down the rod, returns the last path point reached."""
        self._info("Going down the rod, press c to go back out.")
        reached_index = _SYNC_INDEX
        try:
            for index in range(_SYNC_INDEX + 1, last_index + 1):
                if self._keyboard.poll_key() is Key.STOP:
                    self._info("Stopped, going back out.")
                    return reached_index
                self._step(planner, index, phase=RunPhase.DOWN)
                reached_index = index
            wait_end = self._clock.now() + BOTTOM_WAIT
            while self._clock.now() < wait_end:
                if self._keyboard.poll_key() is Key.STOP:
                    self._info("Stopped, going back out.")
                    return reached_index
                self._step(planner, last_index, phase=RunPhase.BOTTOM)
        except (NoJointConfigError, ValueError) as error:
            self._warn(f"Path point is out of reach, going back out: {error}")
        return reached_index

    def _go_back_out(self, planner: RodPlanner, reached_index: int) -> bool:
        """Goes up the rod to the synchronization point, False when it fails.

        Starts one point above reached_index, the hoop is already there. When
        the next point up is out of reach, the hoop follows the point it is
        at and tries again, for at most BACK_OUT_HOLD_TIMEOUT. The way up is
        not simulated, so it may not go at once. The c key is ignored, the
        hoop must leave the rod.
        """
        self._info("Going back out of the rod.")
        index = reached_index
        hold_start: float | None = None
        try:
            while index > _SYNC_INDEX:
                try:
                    self._step(planner, index - 1, phase=RunPhase.UP)
                except (NoJointConfigError, ValueError) as error:
                    if hold_start is None:
                        hold_start = self._clock.now()
                        self._info(
                            f"Path point {index - 1} is out of reach, the"
                            f" hoop follows point {index} meanwhile: {error}"
                        )
                    if self._clock.now() - hold_start > BACK_OUT_HOLD_TIMEOUT:
                        raise
                    self._step(planner, index, phase=RunPhase.UP)
                    continue
                index -= 1
                hold_start = None
        except (NoJointConfigError, ValueError) as error:
            self._warn(
                f"Going back out failed, the hoop may still be on the rod: "
                f"{error} Use the Emergency Stop button if the rod pushes it."
            )
            return False
        self._keyboard.discard_pending()
        return True

    def _step(
        self,
        planner: RodPlanner,
        index: int,
        can_flip: bool = False,
        phase: RunPhase | None = None,
    ) -> None:
        """Moves the hoop to a path point predicted for its arrival.

        Args:
            planner: Path of the hoop.
            index: Path point to move to.
            can_flip: True when a joint may change by more than
                MAX_JOINT_STEP, for the move from home to the path.
            phase: Part of the run down the rod, None at the synchronization
                point. On the rod every step is checked in the log, see
                _log_check.

        Raises:
            NoJointConfigError: No handle angle reaches the point, nothing
                is sent.
            ValueError: The planner cannot give a pose for the point.
        """
        sent_time = self._clock.now()
        current_angles = self._motion.get_joint_angles()
        step = plan_step(
            planner,
            self._motion,
            index,
            sent_time,
            current_angles,
            hoop_turn=self._hoop_turn,
            can_flip=can_flip,
        )
        if self._collision_corridor is not None and phase in (
            RunPhase.DOWN, RunPhase.BOTTOM
        ):
            key = (phase, index)
            occurrence = self._corridor_occurrences.get(key, 0)
            if not self._collision_corridor.check_step(
                planner, phase, index, current_angles,
                step.joint_angles, step.arrival_time, occurrence,
            ):
                raise CollisionCorridorError(
                    f"{phase.value} point {index} differs from the"
                    " prechecked time, joints or table phase"
                )
            self._corridor_occurrences[key] = occurrence + 1
        self._hoop_turn = step.hoop_turn
        self._motion.move_to_joint_config(step.joint_angles)
        while self._motion.is_in_motion():
            self._clock.sleep(MOTION_POLL_PERIOD)
        logger.info(
            "Step to path point %d: expected %.3f s, took %.3f s, %s, joints"
            " %s deg.",
            index,
            step.arrival_time - sent_time,
            self._clock.now() - sent_time,
            _describe_turn(step.hoop_turn),
            [round(math.degrees(angle), 1) for angle in step.joint_angles],
        )
        if phase is not None:
            self._log_check(planner, index, phase, sent_time)

    def _log_check(
        self,
        planner: RodPlanner,
        index: int,
        phase: RunPhase,
        sent_time: float,
    ) -> None:
        """Writes how far the arrived step is from the predictions.

        The measured hoop against the predicted rod at the same moment, the
        send time against the simulated run and the plate seen by the camera
        against its prediction.
        """
        now = self._clock.now()
        rod_pose = planner.get_hoop_pose(now, index)
        later_rod_pose = planner.get_hoop_pose(now + ROD_VELOCITY_TIME, index)
        rod_velocity = (later_rod_pose[:3, 3] - rod_pose[:3, 3]) / (
            ROD_VELOCITY_TIME
        )
        offset, ahead = get_hoop_offset(
            self._motion.get_hoop_pose(),
            rod_pose,
            (
                float(rod_velocity[0]),
                float(rod_velocity[1]),
                float(rod_velocity[2]),
            ),
        )
        planned_sent_time = self._planned_sent_times.pop((phase, index), None)
        timing = (
            "no simulated step"
            if planned_sent_time is None
            else f"sent {sent_time - planned_sent_time:+.2f} s against the"
            " simulation"
        )
        logger.info(
            "Check %s at path point %d: hoop %.1f mm off the rod, %+.1f mm"
            " ahead of it; %s; %s.",
            phase.value,
            index,
            offset * _MILLIMETERS_PER_METER,
            ahead * _MILLIMETERS_PER_METER,
            timing,
            self._describe_plate_error(),
        )

    def _describe_plate_error(self) -> str:
        """Compares each marker and the fused plate pose with prediction."""
        frame = self._frames.latest if self._frames is not None else None
        if frame is None or self._homography is None:
            return "no camera frame"
        marker_ids = sorted(marker.marker_id for marker in frame.markers)
        markers = ", ".join(str(marker_id) for marker_id in marker_ids)
        measured = estimate_plate_pose(frame.markers, self._homography)
        if measured is None or self._table_motion is None:
            return f"plate not seen (markers: {markers or 'none'})"
        predicted = self._table_motion.predict(frame.timestamp - CAMERA_LATENCY)
        distance, heading = get_plate_error(measured, predicted)
        age = max(0.0, self._clock.now() - frame.timestamp)
        details = []
        individual = estimate_marker_plate_poses(
            frame.markers, self._homography
        )
        for marker_id, pose in individual:
            marker_distance, marker_heading = get_plate_error(pose, predicted)
            details.append(
                f"ID {marker_id}: {marker_distance * _MILLIMETERS_PER_METER:.1f}"
                f" mm, {math.degrees(marker_heading):+.1f} deg"
            )
        if len(individual) == 2:
            disagreement, disagreement_heading = get_plate_error(
                individual[0][1], individual[1][1]
            )
            details.append(
                "inter-marker:"
                f" {disagreement * _MILLIMETERS_PER_METER:.1f} mm,"
                f" {abs(math.degrees(disagreement_heading)):.1f} deg"
            )
        return (
            f"plate {distance * _MILLIMETERS_PER_METER:.1f} mm and"
            f" {math.degrees(heading):+.1f} deg off the prediction (markers:"
            f" {markers}; frame age {age * 1000:.0f} ms;"
            f" {'; '.join(details)})"
        )

    def _info(self, message: str) -> None:
        logger.info(message)
        self._reporter.info(message)

    def _warn(self, message: str) -> None:
        logger.warning(message)
        self._reporter.warning(message)


def _describe_turn(hoop_turn: HoopTurn) -> str:
    """Describes a hoop turn for the log, angles in degrees."""
    description = f"handle {math.degrees(hoop_turn.handle_angle):.0f} deg"
    if hoop_turn.tilt:
        description += (
            f", tilt {math.degrees(hoop_turn.tilt):.0f} deg toward"
            f" {math.degrees(hoop_turn.tilt_direction):.0f} deg"
        )
    return description
