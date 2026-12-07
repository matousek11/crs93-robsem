"""Run of one puzzle: the hoop goes through the rod of the rotating plate."""

import dataclasses
import logging
import math
import time

import numpy as np
from numpy.typing import NDArray
from types import TracebackType
from typing import Protocol
from typing import Self

from hoop_guide import collision_planning
from hoop_guide import control
from hoop_guide.c_tracking import plan_fine_step
from hoop_guide.collision_planning import CollisionScene
from hoop_guide.collision import is_clear_of_rod
from hoop_guide.guard_timing import GUARD_PREPARE_LEAD
from hoop_guide.estimation import TableMotion
from hoop_guide.keyboard import Key
from hoop_guide.planning import ARRIVAL_TOLERANCE
from hoop_guide.planning import HoopTurn
from hoop_guide.planning import Kinematics
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import RodPlanner
from hoop_guide.planning import plan_step
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.plate import estimate_plate_pose
from hoop_guide.plate_tracker import CAMERA_LATENCY
from hoop_guide.plate_tracker import PLATE_SAMPLE_COUNT
from hoop_guide.plate_tracker import PlateTracker
from hoop_guide.rods import Puzzle
from hoop_guide.run_check import get_hoop_offset
from hoop_guide.run_check import get_plate_error
from hoop_guide.run_schedule import BOTTOM_WAIT
from hoop_guide.run_schedule import B_TRACK_SECONDS
from hoop_guide.run_schedule import AutomaticBRun
from hoop_guide.run_schedule import find_automatic_b_run
from hoop_guide.run_schedule import SEARCH_WINDOW
from hoop_guide.run_schedule import WAITING_SEARCH_WINDOW
from hoop_guide.run_schedule import RunPhase
from hoop_guide.run_schedule import RunSchedule
from hoop_guide.run_schedule import WaitingStart
from hoop_guide.run_schedule import choose_waiting_start
from hoop_guide.run_schedule import find_run_schedule
from hoop_guide.run_schedule import find_waiting_run_schedules
from hoop_guide.sync_tracking import correct_phase
from hoop_guide.types import Homography
from hoop_guide.types import JointConfig
from hoop_guide.types import Pose
from hoop_guide.vision import Frame

logger = logging.getLogger(__name__)


MEASUREMENT_TIMEOUT = 35.0
"""Longest wait for the frames the table motion is measured from [s].

PLATE_SAMPLE_COUNT frames take about 23 s, the rest is for frames where
the markers are hidden.
"""

FRAME_POLL_PERIOD = 0.02
"""Time between two looks for a new camera frame [s]."""

MOTION_POLL_PERIOD = 0.02
"""Time between two questions whether the robot still moves [s]."""

KEY_POLL_PERIOD = 0.02
"""Time between two looks for a key press while the robot stands [s]."""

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

# Mode C is fully automatic; other puzzles preserve their existing controls.
AUTO_SYNC_TIMEOUT = 75.0  # s, maximum time allowed to acquire the point
B_SEARCH_LEAD = 35.0  # s, reserve for B phase search and timed approach
B_PREFLIGHT_DIAGNOSTIC_ONLY = False  # B movement requires a verified preflight.
B_MAX_APPROACH_LATENESS = 0.25  # s, after this the 5 s window is missed
B_MAX_PHASE_SHIFT = 0.010  # m, reject a stale preflight before moving
B_MAX_INITIAL_JOINT_DRIFT = math.radians(1.0)
B_MAX_START_JOINT_DRIFT = math.radians(15.0)
B_PLATE_POLL_PERIOD = 0.05  # s
B_TRACK_FINISH_MARGIN = 0.15  # s; late moves still cancel the descent
B_MAX_PLATE_AGE = 0.75  # s, require more recent fixes for automatic descent
B_MAX_APPROACH_IK_DRIFT = math.radians(5.0)
C_TRACK_DURATION = 20.0  # s, starts only AFTER a measured arrival at point 0
C_TRACK_FINISH_MARGIN = 0.25  # s, avoid starting moves that outlive the timer
C_TRACK_MAX_LOST_FIXES = 3  # consecutive bad tracking measurements
C_TRACK_AXIS_TOLERANCE = math.radians(12.0)
C_FINE_PLAN_MAX_AGE = 0.25  # s, avoid dispatching stale camera targets
# A stopped robot near a still-turning rod is a collision risk. For a guarded
# C tracking move, also check the target standing still during a full turn.
C_HOLD_CHECK_MIN_PERIOD = 1.0  # s, reject unreliable near-zero angular speed
AUTO_SEARCH_RETRY = 3.0  # s, avoid a busy loop of expensive search calls
SYNC_POSITION_TOLERANCE = 0.012  # m; must be validated on the physical hoop
SYNC_STABLE_STEPS = 2
MAX_PLATE_OBSERVATION_AGE = 1.5  # s, require recent marker at entry
MAX_BAD_PLATE_FRAMES = 3
MAX_START_LATENESS = 0.35  # s; never commence far after the checked schedule
AUTO_GUARD_PREPARE_LEAD = 1.20  # s; longer C-only IK/collision budget
TIMING_ADAPTATION_GAIN = 0.25
MAX_TIMING_BIAS = 0.5  # s, bounded by the current timing model uncertainty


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

    A run measures the table motion from PLATE_SAMPLE_COUNT camera frames,
    moves to the synchronization point above the rod and follows its motion.
    For puzzle C this version ONLY follows the synchronization point for
    20 seconds, starting the clock at the first measured arrival at point 0;
    it never enters the rod or returns home. Other modes keep their previous
    Enter-to-search behavior and then go down the rod point by point, follow
    the last point for BOTTOM_WAIT, goes back out to the synchronization
    point and returns home. Every step is aimed where the rod is when the
    robot arrives, the time of the move at full joint speeds times
    MOVE_TIME_FACTOR plus MOVE_OVERHEAD, and waits until the robot stands
    still.

    The synchronization point of rod D cannot be followed for long. There
    Enter searches for a start first and the hoop moves at once to where
    the point is at the start and stands there, see _wait_at_the_start.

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
        collision_guard: bool = False,
    ) -> None:
        self._collision_guard = collision_guard
        self._collision_scene: CollisionScene | None = None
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
        self._planned_sent_times: dict[tuple[RunPhase, int], float] = {}
        self._auto_sync = False
        self._use_plate_correction = False
        self._last_plate_frame: float | None = None
        self._last_accepted_plate_frame: float | None = None
        self._bad_plate_frames = 0
        self._lead_time_bias = 0.0
        self._last_c_seconds: int | None = None

    def run(self, puzzle: Puzzle) -> None:
        """Goes through the rod of the puzzle, until done or stopped.

        Args:
            puzzle: Puzzle whose rod the hoop goes through.
        """
        if self._collision_guard and not collision_planning.REAL_COLLISION_MODEL_VERIFIED:
            self._warn(
                "Robot collision model is not validated for physical motion; "
                "puzzle run blocked. Homing/manual moves are not protected."
            )
            return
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
            self._collision_scene = (
                CollisionScene(table_motion, plate_height, puzzle)
                if self._collision_guard else None
            )
            self._planned_sent_times = {}
            self._auto_sync = puzzle is Puzzle.C
            self._use_plate_correction = puzzle in (Puzzle.B, Puzzle.C)
            self._last_plate_frame = None
            self._last_accepted_plate_frame = None
            self._bad_plate_frames = 0
            self._lead_time_bias = 0.0
            self._last_c_seconds = None
            planner = RodPlanner(puzzle, table_motion, plate_height)
            if puzzle is Puzzle.C:
                # Dedicated diagnostic: never enter the rod, return home,
                # or queue any traversal step from this mode.
                self._track_c_only(planner)
                return
            if puzzle is Puzzle.B:
                self._run_b_automatic(planner)
                return
            is_started = (
                self._wait_at_the_start(planner)
                if puzzle is Puzzle.D
                else self._synchronize(planner)
            )
            if not is_started:
                return
            last_index = planner.point_count - 1
            reached_index = self._go_down(planner, last_index)
            if not self._go_back_out(planner, reached_index):
                return
        if self._collision_scene is not None:
            self._info(
                "Puzzle done. No automatic home in collision-guard mode."
            )
        else:
            self._info("Puzzle done, returning home.")
            self._robot.soft_home()

    def _run_b_automatic(self, planner: RodPlanner) -> None:
        """Use a preflighted start, timed approach, and 5 s point-0 tracking.

        The preflight covers IK and timing, not the physical swept volume.
        An unverified or missed alignment never initiates a rod traversal.
        """
        if self._collision_scene is not None:
            self._warn(
                "Mode B automatic preflight does not validate the full "
                "approach/tracking swept volume with --collision-guard; "
                "no motion commanded."
            )
            return
        self._info(
            "Mode B automatic: better-branch descent-only preflight, "
            "5 s tracking, monitored descent and return. "
            "No Enter required; c stops before descent."
        )
        self._warn(
            "B preflight checks the descent, not a guaranteed return "
            "or physical collisions of the arm, hoop and rotating rod."
        )
        if (self._table_motion is None or
                abs(self._table_motion.angular_velocity) < 0.02):
            self._warn("B rotation measurement is too small; no motion.")
            return
        self._refresh_plate_prediction(planner)
        search_started = self._clock.now()
        plan = find_automatic_b_run(
            planner, self._motion, self._motion.get_joint_angles(),
            self._hoop_turn, now=search_started,
            earliest_start=search_started + max(
                B_SEARCH_LEAD, B_TRACK_SECONDS +
                SEARCH_TIME_MARGIN * self._expected_search_time,
            ),
            lead_time_bias=self._lead_time_bias,
            table_angular_speed=self._table_motion.angular_velocity,
        )
        search_duration = self._clock.now() - search_started
        self._expected_search_time = search_duration
        if plan is None:
            self._warn(
                "B preflight found no feasible approach, tracking and descent "
                "with adequate joint margin. No motion commanded."
            )
            return
        if B_PREFLIGHT_DIAGNOSTIC_ONLY:
            self._info(
                "B diagnostic-only: a feasible plan WAS found, but all "
                "robot movement is disabled in this diagnostic patch."
            )
            return
        if self._clock.now() + 0.1 >= plan.approach_send_time:
            self._warn(
                "B preflight took too long for the selected approach; "
                "no motion commanded. Run B again to select a later phase."
            )
            return
        self._accept_schedule(plan.run, search_duration)
        self._info(
            f"B preflight accepted (descent only; return is monitored "
            f"at run time): approach arrives at "
            f"{plan.sync_time - self._clock.now():.1f} s from now, "
            f"automatic descent in "
            f"{plan.run.start_time - self._clock.now():.1f} s; "
            "exactly 5 s scheduled for point-0 tracking."
        )
        try:
            if not self._wait_b_until(plan.approach_send_time, planner):
                return
            self._refresh_plate_prediction(planner)
            if not self._b_approach_is_still_valid(planner, plan):
                self._warn(
                    "B approach is stale after the camera update or joint "
                    "state changed; no motion commanded."
                )
                return
            # move_to_ik retains existing endpoint and joint-limit checks.
            self._motion.move_to_ik(plan.approach_pose)
            self._hoop_turn = plan.approach_turn
            while self._motion.is_in_motion():
                self._clock.sleep(MOTION_POLL_PERIOD)
            if float(np.max(np.abs(
                self._motion.get_joint_angles() - plan.approach_angles
            ))) > B_MAX_APPROACH_IK_DRIFT:
                self._warn(
                    "B robot reached a different IK branch than the "
                    "preflight; descent cancelled."
                )
                return
            if self._clock.now() > plan.sync_time + B_MAX_APPROACH_LATENESS:
                self._warn(
                    "B reached the approach after the five-second tracking "
                    "window began. Descent cancelled."
                )
                return
            if not self._wait_b_until(plan.sync_time, planner):
                return
            self._refresh_plate_prediction(planner)
            if not self._sync_aligned(planner):
                self._warn(
                    "B point 0 was not verified at the scheduled tracking "
                    "start. Descent cancelled."
                )
                return
            self._info("B point 0 verified: tracking for 5.0 s now.")
            if not self._follow_b_until_start(planner, plan):
                return
            self._info("B synchronization verified; descending automatically.")
            last_index = planner.point_count - 1
            reached_index = self._go_down(planner, last_index)
            if not self._go_back_out(planner, reached_index):
                self._warn("B return failed; no automatic home command.")
                return
            self._info("B finished; no automatic home command.")
        except (NoJointConfigError, ValueError) as error:
            self._warn(
                f"B automatic run cancelled: {error}. No unchecked "
                "automatic home commanded."
            )

    def _wait_b_until(self, deadline: float, planner: RodPlanner) -> bool:
        """Wait in the current pose, checking for a stop and fresh camera."""
        while self._clock.now() < deadline:
            if self._keyboard.poll_key() is Key.STOP:
                self._info("B stopped by operator; no descent commanded.")
                return False
            self._refresh_plate_prediction(planner)
            remaining = deadline - self._clock.now()
            if remaining > 0.0:
                self._clock.sleep(min(B_PLATE_POLL_PERIOD, remaining))
        return True

    def _b_approach_is_still_valid(
        self, planner: RodPlanner, plan: AutomaticBRun
    ) -> bool:
        """Reject phase drift or joint changes since the B preflight."""
        if not self._b_has_recent_plate_pose():
            return False
        current_angles = self._motion.get_joint_angles()
        if float(np.max(np.abs(current_angles - plan.initial_angles))) > (
            B_MAX_INITIAL_JOINT_DRIFT
        ):
            return False
        predicted = planner.get_hoop_pose(
            plan.sync_time, _SYNC_INDEX, plan.approach_turn
        )
        return float(np.linalg.norm(
            predicted[:3, 3] - plan.approach_pose[:3, 3]
        )) <= B_MAX_PHASE_SHIFT

    def _b_has_recent_plate_pose(self) -> bool:
        """Require a fresh accepted image before B automatic descent."""
        return (
            self._c_has_recent_plate_pose()
            and self._last_accepted_plate_frame is not None
            and self._clock.now() - self._last_accepted_plate_frame
            <= B_MAX_PLATE_AGE
        )

    def _follow_b_until_start(
        self, planner: RodPlanner, plan: AutomaticBRun
    ) -> bool:
        """Track point 0 until the preflighted descent time, not on Enter."""
        last_verified: float | None = None
        last_countdown: int | None = None
        while self._clock.now() < plan.run.start_time:
            remaining = max(
                0, math.ceil(plan.run.start_time - self._clock.now())
            )
            if remaining != last_countdown:
                self._info(f"B TRACKING | remaining {remaining:02d} / 05 s")
                last_countdown = remaining
            if self._keyboard.poll_key() is Key.STOP:
                self._info("B stopped during tracking; descent cancelled.")
                return False
            self._refresh_plate_prediction(planner)
            if not self._b_has_recent_plate_pose():
                self._warn("B camera tracking is stale; descent cancelled.")
                return False
            if self._sync_aligned(planner):
                last_verified = self._clock.now()
            if not self._step(
                planner, _SYNC_INDEX, finish_by=plan.run.start_time,
                finish_margin=B_TRACK_FINISH_MARGIN,
            ):
                if not self._wait_b_until(plan.run.start_time, planner):
                    return False
                break
        self._info("B TRACKING | remaining 00 / 05 s")
        self._refresh_plate_prediction(planner)
        now = self._clock.now()
        if now > plan.run.start_time + MAX_START_LATENESS:
            self._warn("B planned descent time was missed; no descent.")
            return False
        if (last_verified is None or now - last_verified >
                B_MAX_PLATE_AGE or not self._b_has_recent_plate_pose()
                or not self._sync_aligned(planner)):
            self._warn("B alignment was lost before descent; no descent.")
            return False
        if float(np.max(np.abs(
            self._motion.get_joint_angles() - plan.start_angles
        ))) > B_MAX_START_JOINT_DRIFT:
            self._warn(
                "B current joints differ too much from the preflighted "
                "start configuration; descent cancelled."
            )
            return False
        return True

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
        direction = "left" if tracker.motion.is_rotating_leftwise else "right"
        self._info(
            f"The table turns {direction} at"
            f" {abs(tracker.motion.angular_velocity):.3f} rad/s."
        )
        return tracker.motion

    def _track_c_only(self, planner: RodPlanner) -> None:
        """Follow only point 0 for 20 s after the FIRST measured alignment.

        The deadline is deliberately NOT started when a command is issued.
        Every command is finished before declaring success. This is a
        diagnostic and does not provide hard real-time stop capability.
        """
        self._info(
            "Mode C: point-0 tracking test ONLY (20 s after arrival). "
            "No rod traversal or automatic home; c ends the test."
        )
        acquisition_deadline = self._clock.now() + AUTO_SYNC_TIMEOUT
        try:
            self._refresh_plate_prediction(planner)
            self._step(planner, _SYNC_INDEX, can_flip=True)
            started_at: float | None = None
            while started_at is None:
                if self._keyboard.poll_key() is Key.STOP:
                    self._info("C tracking stopped by operator; holding position.")
                    return
                self._refresh_plate_prediction(planner)
                if not self._c_has_recent_plate_pose():
                    self._warn(
                        "C tracking: no fresh trustworthy plate observation "
                        "during alignment. No new movement commanded."
                    )
                    return
                if self._sync_aligned(planner):
                    started_at = self._clock.now()
                    break
                if self._clock.now() >= acquisition_deadline:
                    self._warn(
                        "C tracking: did not reach a verified synchronization "
                        "point; countdown never started. Holding position."
                    )
                    return
                self._step(planner, _SYNC_INDEX)

            # C's free rod tip has a vertical axis. Keep the attained hoop
            # orientation fixed in the robot frame, so joint 6 need not spin
            # with the table while the CENTER tracks point 0.
            locked_rotation = self._motion.get_hoop_pose()[:3, :3].copy()
            finish_at = started_at + C_TRACK_DURATION
            self._info(
                "C fine tracking: nearest continuous IK (J4/J6 +/-170 deg), "
                "<=20 mm catch-up steps, <=15 deg joint changes; "
                "no full collision search."
            )
            self._info(
                f"C tracking: point 0 VERIFIED at t={started_at:.3f}. "
                f"Starting {C_TRACK_DURATION:.0f} s countdown NOW."
            )
            self._countdown_c(finish_at, force=True)
            bad_fixes = 0
            while self._clock.now() < finish_at:
                if self._keyboard.poll_key() is Key.STOP:
                    self._info("C tracking stopped by operator; holding position.")
                    return
                self._refresh_plate_prediction(planner)
                # A stale or rejected image cannot justify another command.
                if not self._c_has_recent_plate_pose():
                    self._warn(
                        "C tracking: plate observation is stale or rejected; "
                        "stopped sending moves. Holding position."
                    )
                    return
                self._countdown_c(finish_at)
                # There is no verified low-level controller halt API. Do not
                # issue a move whose predicted finish is after the 20 s mark.
                if self._collision_scene is None:
                    moved = self._step_c_fine(
                        planner, locked_rotation, finish_at,
                    )
                else:
                    moved = self._step(
                        planner, _SYNC_INDEX, finish_by=finish_at,
                    )
                if not moved:
                    if not self._hold_until_c_finish(finish_at):
                        return
                    break
                self._refresh_plate_prediction(planner)
                if self._sync_aligned(planner):
                    bad_fixes = 0
                else:
                    bad_fixes += 1
                    if bad_fixes >= C_TRACK_MAX_LOST_FIXES:
                        self._warn(
                            "C tracking: repeated alignment failures; stopped "
                            "sending moves. Holding position."
                        )
                        return
            self._info(
                "C tracking: 20 s elapsed. No further movement commands. "
                "Robot remains at the last reached position (NO home). "
                "The rotating rod may still contact a stationary hoop!"
            )
        except (NoJointConfigError, ValueError) as error:
            self._warn(
                f"C tracking interrupted: {error}. No traversal or home "
                "command will be sent; check the rotating rod clearance."
            )

    def _step_c_fine(
        self, planner: RodPlanner,
        locked_rotation: NDArray[np.float64],
        finish_at: float,
    ) -> bool:
        """Send one small point-0 translation, then wait for its completion.

        The camera keeps running in its own thread. We never queue a second
        move while the controller is executing the previous one.
        """
        prepared_at = self._clock.now()
        if prepared_at >= finish_at:
            return False
        start_angles = self._motion.get_joint_angles()
        current_pose = self._motion.get_hoop_pose()
        arrival, target_pose, target_angles = plan_fine_step(
            planner, self._motion, prepared_at, start_angles, current_pose,
            locked_rotation, lead_time_bias=self._lead_time_bias,
        )
        if arrival + C_TRACK_FINISH_MARGIN > finish_at:
            return False
        # Avoid stale pose requests even when IK gets unexpectedly slow.
        if self._clock.now() - prepared_at > C_FINE_PLAN_MAX_AGE:
            raise NoJointConfigError(
                "C fine tracking: pose computation exceeded 0.25 s; "
                "no stale command sent."
            )
        self._validate_c_stationary_hoop(planner, target_pose, arrival)
        tracking_move = getattr(
            self._motion, "move_to_tracking_configuration", None
        )
        if tracking_move is None:
            # Fake motion adapters use their original move_to_ik method.
            self._motion.move_to_ik(target_pose)
        else:
            tracking_move(target_pose, target_angles, start_angles)
        while self._motion.is_in_motion():
            self._countdown_c(finish_at)
            self._clock.sleep(MOTION_POLL_PERIOD)
        actual_time = self._clock.now() - prepared_at
        expected_time = arrival - prepared_at
        residual = actual_time - expected_time
        self._lead_time_bias = max(
            -MAX_TIMING_BIAS,
            min(MAX_TIMING_BIAS,
                self._lead_time_bias + TIMING_ADAPTATION_GAIN * residual),
        )
        step_mm = 1000.0 * float(np.linalg.norm(
            target_pose[:3, 3] - current_pose[:3, 3]
        ))
        max_joint_change = math.degrees(float(np.max(
            np.abs(target_angles - start_angles)
        )))
        actual_pose = self._motion.get_hoop_pose()
        desired_now = planner.get_hoop_pose(self._clock.now(), _SYNC_INDEX)
        center_error_mm = 1000.0 * float(np.linalg.norm(
            actual_pose[:3, 3] - desired_now[:3, 3]
        ))
        logger.info(
            "C fine step: %.1f mm, max joint %.1f deg, "
            "predicted %.3f s, actual %.3f s, residual %+.3f s, "
            "bias %+.3f s, center error %.1f mm; %.1f s remaining.",
            step_mm, max_joint_change, expected_time, actual_time, residual,
            self._lead_time_bias, center_error_mm,
            max(0.0, finish_at - self._clock.now()),
        )
        return True

    def _c_has_recent_plate_pose(self) -> bool:
        """True only when the last accepted camera fix is current."""
        return (
            self._bad_plate_frames < MAX_BAD_PLATE_FRAMES
            and self._last_accepted_plate_frame is not None
            and 0 <= self._clock.now() - self._last_accepted_plate_frame
            <= MAX_PLATE_OBSERVATION_AGE
        )

    def _validate_c_stationary_hoop(self, planner: RodPlanner,
                                     pose: Pose, arrival_time: float) -> None:
        """Reject a pose the moving rod could sweep through once we stop.

        This checks a sampled full revolution against the modelled hoop
        ring/handle; it is NOT a certified physical clearance test.
        """
        omega = abs(self._table_motion.angular_velocity)
        if omega < 2 * math.pi / 300.0:
            raise NoJointConfigError(
                "Table speed too low to validate stopped hoop clearance."
            )
        period = 2 * math.pi / omega
        intervals = math.ceil(
            2 * math.pi / collision_planning.MAX_SAMPLE_PLATE_TURN
        )
        for i in range(intervals + 1):
            at = arrival_time + period * i / intervals
            if not is_clear_of_rod(pose, planner.get_rod_points(at)):
                raise NoJointConfigError(
                    "Stationary hoop/handle may be swept by the rotating rod "
                    "after tracking stops."
                )

    def _countdown_c(self, finish_at: float, *, force: bool = False) -> None:
        """Show actual remaining seconds; uses monotonic rather than move time."""
        remaining = max(0, math.ceil(finish_at - self._clock.now()))
        if force or getattr(self, "_last_c_seconds", None) != remaining:
            self._last_c_seconds = remaining
            self._info(f"C TRACKING  |  remaining {remaining:02d} / 20 s")

    def _hold_until_c_finish(self, finish_at: float) -> bool:
        """Wait without new joint commands, False on operator stop."""
        while self._clock.now() < finish_at:
            if self._keyboard.poll_key() is Key.STOP:
                self._info("C tracking stopped by operator; holding position.")
                return False
            self._countdown_c(finish_at)
            self._clock.sleep(min(KEY_POLL_PERIOD, finish_at - self._clock.now()))
        self._countdown_c(finish_at, force=True)
        return True

    def _synchronize(self, planner: RodPlanner) -> bool:
        """Follow the free end until a safe start, automatically for mode C.

        C requires consecutive, physically measured tracking matches before
        the schedule starts. Enter continues to be used in the other modes.
        """
        self._info("Moving to the synchronization point.")
        start_time: float | None = None
        stable_steps = 0
        next_search_time = 0.0
        deadline = self._clock.now() + AUTO_SYNC_TIMEOUT
        try:
            self._refresh_plate_prediction(planner)
            self._step(planner, _SYNC_INDEX, can_flip=True)
            if self._auto_sync:
                self._info(
                    "Automatic synchronization enabled (mode C). "
                    "No Enter needed; c stops."
                )
            else:
                self._info(
                    "At the synchronization point. Press Enter to go down"
                    " the rod, c to stop."
                )
            while True:
                key = self._keyboard.poll_key()
                if key is Key.STOP:
                    self._info("Stopped.")
                    return False
                if self._auto_sync and self._clock.now() >= deadline:
                    self._warn(
                        "Automatic synchronization timed out before a "
                        "safe aligned start. No traversal commanded."
                    )
                    return False
                self._refresh_plate_prediction(planner)
                if not self._auto_sync:
                    if key is Key.ENTER and start_time is None:
                        start_time = self._find_start_time(planner)
                self._step(planner, _SYNC_INDEX)
                if not self._auto_sync:
                    if start_time is not None and self._clock.now() >= start_time:
                        return True
                    continue

                # The robot's real pose, not merely the predicted IK target,
                # must have converged to the moving start point.
                aligned = self._sync_aligned(planner)
                stable_steps = stable_steps + 1 if aligned else 0
                now = self._clock.now()
                if start_time is not None:
                    if now >= start_time:
                        if (stable_steps >= SYNC_STABLE_STEPS
                                and now - start_time <= MAX_START_LATENESS):
                            self._info("Start verified: proceeding down the rod.")
                            return True
                        self._warn(
                            "Planned start missed (not aligned or too late); "
                            "will search again instead of entering the rod."
                        )
                        start_time = None
                        next_search_time = now + AUTO_SEARCH_RETRY
                    continue
                if (stable_steps >= SYNC_STABLE_STEPS
                        and now >= next_search_time):
                    start_time = self._find_start_time(planner)
                    next_search_time = self._clock.now() + AUTO_SEARCH_RETRY
                    # The search may take seconds. Never use pre-search
                    # alignment as proof that the moving rod is aligned now.
                    stable_steps = 0
        except (NoJointConfigError, ValueError) as error:
            self._warn(f"Synchronization point is out of reach: {error}")
            return False

    def _refresh_plate_prediction(self, planner: RodPlanner) -> None:
        """Use each fresh camera plate observation for a bounded phase update.

        The fitted angular velocity and rotation center stay unchanged.
        Outlier readings do not send the robot to another location.
        """
        if not self._use_plate_correction or self._frames is None:
            return
        frame = self._frames.latest
        if frame is None or self._homography is None:
            return
        if self._last_plate_frame is not None and (
            frame.timestamp <= self._last_plate_frame
        ):
            return
        self._last_plate_frame = frame.timestamp
        if not 0 <= self._clock.now() - frame.timestamp <= MAX_PLATE_OBSERVATION_AGE:
            return
        measured = estimate_plate_pose(frame.markers, self._homography)
        if measured is None or self._table_motion is None:
            return
        correction = correct_phase(
            self._table_motion, measured, frame.timestamp - CAMERA_LATENCY
        )
        logger.info(
            "Camera phase: heading residual %+.2f deg, center %.1f mm, %s.",
            math.degrees(correction.heading_error),
            correction.center_error * _MILLIMETERS_PER_METER,
            "accepted" if correction.accepted else "rejected",
        )
        if not correction.accepted:
            self._bad_plate_frames += 1
            return
        self._bad_plate_frames = 0
        self._last_accepted_plate_frame = frame.timestamp
        self._table_motion = correction.motion
        planner.update_table_motion(correction.motion)
        if self._collision_scene is not None:
            self._collision_scene = dataclasses.replace(
                self._collision_scene, table_motion=correction.motion
            )

    def _sync_aligned(self, planner: RodPlanner) -> bool:
        """Require fresh camera and measured full-pose alignment to point 0."""
        if not self._c_has_recent_plate_pose():
            logger.info("Sync check: recent trustworthy plate pose unavailable.")
            return False
        now = self._clock.now()
        rod = planner.get_hoop_pose(now, _SYNC_INDEX)
        later = planner.get_hoop_pose(now + ROD_VELOCITY_TIME, _SYNC_INDEX)
        speed = (later[:3, 3] - rod[:3, 3]) / ROD_VELOCITY_TIME
        offset, ahead = get_hoop_offset(
            self._motion.get_hoop_pose(), rod,
            (float(speed[0]), float(speed[1]), float(speed[2])),
        )
        actual = self._motion.get_hoop_pose()
        full_error = float(np.linalg.norm(actual[:3, 3] - rod[:3, 3]))
        axis_dot = float(np.clip(actual[:3, 2] @ rod[:3, 2], -1, 1))
        axis_error = math.acos(axis_dot)
        aligned = (
            offset <= SYNC_POSITION_TOLERANCE
            and full_error <= SYNC_POSITION_TOLERANCE
            and axis_error <= C_TRACK_AXIS_TOLERANCE
        )
        logger.info(
            "Sync tracking: %.1f mm transverse, %+.1f mm ahead, "
            "%.1f mm full error, %.1f deg axis error, aligned=%s, "
            "timing bias=%+.3f s.",
            offset * _MILLIMETERS_PER_METER,
            ahead * _MILLIMETERS_PER_METER,
            full_error * _MILLIMETERS_PER_METER,
            math.degrees(axis_error),
            aligned,
            self._lead_time_bias,
        )
        return aligned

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
            collision_scene=self._collision_scene,
            lead_time_bias=self._lead_time_bias,
            guard_prepare_lead=(AUTO_GUARD_PREPARE_LEAD if self._auto_sync
                                else GUARD_PREPARE_LEAD),
        )
        search_time = self._clock.now() - search_start
        self._expected_search_time = search_time
        if schedule is None:
            self._warn(
                f"No run down the rod goes through within {SEARCH_WINDOW:.0f}"
                " s, the hoop stays at the synchronization point."
                + (" Retrying automatically, c to stop." if self._auto_sync
                   else " Press Enter to search again, c to stop.")
            )
            return None
        if schedule.start_time < self._clock.now():
            self._warn(
                f"The search took {search_time:.1f} s, longer than the"
                f" {start_delay:.1f} s expected, and the start has passed."
                + (" Retrying automatically, c to stop." if self._auto_sync
                   else " Press Enter to search again, c to stop.")
            )
            return None
        self._accept_schedule(schedule, search_time)
        remaining_time = schedule.start_time - self._clock.now()
        self._info(f"Going down the rod in {remaining_time:.1f} s.")
        return schedule.start_time

    def _wait_at_the_start(self, planner: RodPlanner) -> bool:
        """Waits standing at the start of the run, False if stopped.

        For rod D. Enter searches for a start, see find_waiting_run_schedules.
        The hoop then moves at once to where the synchronization point is at
        the start and stands there until it. The c key while waiting, or an
        arrival after the start, return the robot home.
        """
        self._info("Press Enter to search for a start, c to stop.")
        waiting_start: WaitingStart | None = None
        while waiting_start is None:
            key = self._keyboard.poll_key()
            if key is Key.STOP:
                self._info("Stopped.")
                return False
            if key is Key.ENTER:
                waiting_start = self._find_waiting_start(planner)
            self._clock.sleep(KEY_POLL_PERIOD)
        try:
            if self._collision_scene is None:
                self._motion.move_to_ik(waiting_start.hoop_pose)
            else:
                guarded_move = getattr(
                    self._motion, "move_to_checked_configuration", None
                )
                if guarded_move is None:
                    raise NoJointConfigError("Collision-guard motion API missing.")
                prepare_time = self._clock.now()
                send_time = prepare_time + GUARD_PREPARE_LEAD
                guarded_move(
                    waiting_start.hoop_pose,
                    waiting_start.joint_angles,
                    self._motion.get_joint_angles(),
                    self._collision_scene,
                    start_time=send_time,
                    arrival_time=prepare_time + waiting_start.lead_time,
                    hold_until=waiting_start.schedule.start_time,
                    preparation_start_time=prepare_time,
                )
        except NoJointConfigError as error:
            self._warn(f"Waiting pose is out of reach: {error}")
            return False
        self._hoop_turn = waiting_start.hoop_turn
        while self._motion.is_in_motion():
            self._clock.sleep(MOTION_POLL_PERIOD)
        start_time = waiting_start.schedule.start_time
        if self._clock.now() > start_time:
            self._warn(
                f"The hoop reached the waiting pose"
                f" {self._clock.now() - start_time:.1f} s after the start,"
                " returning home."
            )
            if self._collision_scene is None:
                self._robot.soft_home()
            return False
        while self._clock.now() < start_time:
            if self._keyboard.poll_key() is Key.STOP:
                self._info("Stopped, returning home.")
                if self._collision_scene is None:
                    self._robot.soft_home()
                return False
            self._clock.sleep(KEY_POLL_PERIOD)
        return True

    def _find_waiting_start(self, planner: RodPlanner) -> WaitingStart | None:
        """Searches for a start of rod D, None when there is none in time.

        The start is chosen when the search has ended, of the starts the
        hoop can still reach, see choose_waiting_start.
        """
        search_start = self._clock.now()
        waiting_starts = find_waiting_run_schedules(
            planner,
            self._motion,
            self._motion.get_joint_angles(),
            self._hoop_turn,
            now=search_start,
            collision_scene=self._collision_scene,
        )
        search_time = self._clock.now() - search_start
        if not waiting_starts:
            self._warn(
                "No run down the rod goes through within"
                f" {WAITING_SEARCH_WINDOW:.0f} s. Press Enter to search again,"
                " c to stop."
            )
            return None
        waiting_start = choose_waiting_start(
            waiting_starts, self._clock.now(),
            collision_scene=self._collision_scene,
            starting_angles=(
                self._motion.get_joint_angles()
                if self._collision_scene is not None else None
            ),
        )
        if waiting_start is None:
            self._warn(
                f"The search took {search_time:.1f} s, the hoop would not"
                " reach any start it found in time. Press Enter to search"
                " again, c to stop."
            )
            return None
        self._accept_schedule(waiting_start.schedule, search_time)
        remaining_time = waiting_start.schedule.start_time - self._clock.now()
        self._info(
            "Moving to the start, going down the rod in"
            f" {remaining_time:.1f} s. Press c to stop and return home."
        )
        return waiting_start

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
        run_end = (
            "back to synchronization point" if schedule.steps[-1].phase
            is RunPhase.UP else "at rod bottom (return not preflighted)"
        )
        logger.info(
            "Simulated run: %d steps, %.2f s from the start to %s, "
            "joint margin %.1f deg, search took %.2f s.",
            len(schedule.steps),
            schedule.steps[-1].arrival_time - schedule.start_time,
            run_end,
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

        Starts one point above reached_index, the hoop is already there. The c
        key is ignored, the hoop must leave the rod.
        """
        self._info("Going back out of the rod.")
        try:
            for index in range(reached_index - 1, _SYNC_INDEX - 1, -1):
                self._step(planner, index, phase=RunPhase.UP)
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
        finish_by: float | None = None,
        finish_margin: float = C_TRACK_FINISH_MARGIN,
    ) -> bool:
        """Moves the hoop to a path point predicted for its arrival.

        Returns False (without sending a command) if the deadline cannot be
        respected conservatively; True if a move was completed.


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
        if self._use_plate_correction:
            self._refresh_plate_prediction(planner)
        if finish_by is not None and self._clock.now() >= finish_by:
            return False
        if self._collision_scene is None:
            sent_time = self._clock.now()
            step = plan_step(
                planner,
                self._motion,
                index,
                sent_time,
                self._motion.get_joint_angles(),
                hoop_turn=self._hoop_turn,
                can_flip=can_flip,
                lead_time_bias=self._lead_time_bias,
            )
            if (finish_by is not None and
                    step.arrival_time + finish_margin > finish_by):
                return False
            if self._auto_sync:
                self._validate_c_stationary_hoop(
                    planner, step.hoop_pose, step.arrival_time
                )
            self._motion.move_to_ik(step.hoop_pose)
        else:
            guarded_move = getattr(
                self._motion, "move_to_checked_configuration", None
            )
            if guarded_move is None:
                raise NoJointConfigError("Collision-guard motion API missing.")
            for attempt in range(2):
                preparation_time = self._clock.now()
                sent_time = preparation_time + (
                    AUTO_GUARD_PREPARE_LEAD if self._auto_sync
                    else GUARD_PREPARE_LEAD
                )
                starting_angles = self._motion.get_joint_angles()
                # First try the usual IK candidate. An explicit sampled
                # collision check rejects it before trying the expensive
                # collision-aware IK alternatives; the command boundary
                # independently validates the selected candidate again.
                step = plan_step(
                    planner, self._motion, index, sent_time,
                    starting_angles, hoop_turn=self._hoop_turn,
                    can_flip=can_flip, lead_time_bias=self._lead_time_bias,
                )
                predicted_arrival = (
                    sent_time + control.get_lead_time(
                        control.get_move_time(
                            starting_angles, step.joint_angles,
                            self._motion.joint_speeds,
                        )
                    ) + self._lead_time_bias
                )
                timing_mismatch = abs(
                    predicted_arrival - step.arrival_time
                )
                # The fast IK arrival loop may exhaust its iterations.
                # Never collision-check/send a trajectory against an
                # incompatible time interval; replan with the stricter
                # collision-aware convergence check instead.
                if timing_mismatch >= ARRIVAL_TOLERANCE:
                    logger.warning(
                        "Path point %d: provisional arrival estimate differs"
                        " by %.3f s; recomputing with full collision/timing"
                        " validation before issuing any command.",
                        index, timing_mismatch,
                    )
                    needs_full_plan = True
                else:
                    candidate = collision_planning.check_candidate_transition(
                        starting_angles, step.joint_angles,
                        collision_planning.CollisionInterval(
                            self._collision_scene, sent_time, step.arrival_time
                        ),
                    )
                    needs_full_plan = candidate.collision is not None
                if needs_full_plan:
                    step = plan_step(
                        planner, self._motion, index, sent_time,
                        starting_angles, hoop_turn=self._hoop_turn,
                        can_flip=can_flip,
                        collision_scene=self._collision_scene,
                        lead_time_bias=self._lead_time_bias,
                    )
                if (finish_by is not None and
                        step.arrival_time + finish_margin > finish_by):
                    return False
                # The command is reserved in the future. If planning uses
                # its full budget, start again with a fresh plate prediction;
                # never send a target aimed at an expired timestamp.
                if self._clock.now() >= sent_time:
                    logger.warning(
                        "Path point %d: reserved preparation window expired "
                        "(attempt %d/2); no command sent.",
                        index, attempt + 1,
                    )
                    continue
                try:
                    if self._auto_sync:
                        self._validate_c_stationary_hoop(
                            planner, step.hoop_pose, step.arrival_time
                        )
                    # A stop at ANY point of the 20 s test holds the robot
                    # while the table continues rotating. Require a sampled
                    # full-turn stationary clearance for each target, too.
                    hold_until = None
                    if self._auto_sync:
                        omega = abs(self._table_motion.angular_velocity)
                        if omega < 2 * math.pi / 300.0:
                            raise NoJointConfigError(
                                "Table speed too low to validate stopped hold."
                            )
                        hold_until = (
                            step.arrival_time
                            + max(C_HOLD_CHECK_MIN_PERIOD, 2 * math.pi / omega)
                        )
                    guarded_move(
                        step.hoop_pose,
                        step.joint_angles,
                        starting_angles,
                        self._collision_scene,
                        start_time=sent_time,
                        arrival_time=step.arrival_time,
                        hold_until=hold_until,
                        preparation_start_time=preparation_time,
                    )
                except NoJointConfigError as error:
                    # Only a consumed reservation may be retried. Geometry,
                    # IK, and robot-state failures are terminal, fail closed.
                    if "too long" not in str(error) and (
                        "command time expired" not in str(error)
                    ):
                        raise
                    logger.warning(
                        "Path point %d: %s (attempt %d/2); no command sent.",
                        index, error, attempt + 1,
                    )
                    continue
                break
            else:
                raise NoJointConfigError(
                    f"Path point {index}: collision planning exceeded "
                    "the reserved command time twice. No command sent."
                )
        self._hoop_turn = step.hoop_turn
        while self._motion.is_in_motion():
            if finish_by is not None and self._auto_sync:
                self._countdown_c(finish_by)
            self._clock.sleep(MOTION_POLL_PERIOD)
        actual_time = self._clock.now() - sent_time
        expected_time = step.arrival_time - sent_time
        if self._use_plate_correction:
            residual = actual_time - expected_time
            self._lead_time_bias = max(
                -MAX_TIMING_BIAS,
                min(
                    MAX_TIMING_BIAS,
                    self._lead_time_bias + TIMING_ADAPTATION_GAIN * residual,
                ),
            )
            logger.info(
                "Move timing: predicted %.3f s, actual %.3f s, "
                "residual %+.3f s, new bias %+.3f s.",
                expected_time, actual_time, residual, self._lead_time_bias,
            )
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
        return True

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
        """Compares the plate in the newest frame with its prediction."""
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
        return (
            f"plate {distance * _MILLIMETERS_PER_METER:.1f} mm and"
            f" {math.degrees(heading):+.1f} deg off the prediction (markers:"
            f" {markers})"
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
