"""Check of the rod model with a standing table.

The hoop moves onto the rod where the camera, the homography, the marker
positions and the rod model put it. The operator measures how far the real
rod is from the hoop center. The puzzle runs compare only these models with
each other, so an error in them shows only here.
"""

import logging
import math

import numpy as np

from hoop_guide.estimation import TableMotion
from hoop_guide.keyboard import Key
from hoop_guide.planning import HoopTurn
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import RodPlanner
from hoop_guide.planning import choose_hoop_turn
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.plate import PlatePose
from hoop_guide.plate import estimate_plate_pose
from hoop_guide.puzzle_mode import Clock
from hoop_guide.puzzle_mode import FrameSource
from hoop_guide.puzzle_mode import KeyPoller
from hoop_guide.puzzle_mode import PuzzleMotion
from hoop_guide.puzzle_mode import Reporter
from hoop_guide.puzzle_mode import SystemClock
from hoop_guide.rods import Puzzle
from hoop_guide.types import Homography

logger = logging.getLogger(__name__)

PLATE_SAMPLE_COUNT = 10
"""Number of frames with the plate its standing pose is averaged from."""

MEASUREMENT_TIMEOUT = 10.0
"""Longest wait for the PLATE_SAMPLE_COUNT frames [s]."""

MAX_STANDING_TURN = math.radians(0.5)
"""Largest turn of the plate between the frames of a standing table [rad]."""

MAX_STANDING_SHIFT = 0.002
"""Largest move of the plate center between the frames of a standing table
[m]."""

POLL_PERIOD = 0.02
"""Time between two looks for a frame, a key or the end of a move [s]."""

_SYNC_INDEX = 0
_FREE_END_INDEX = 1
_MILLIMETERS_PER_METER = 1000.0


class RodCheck:
    """Moves the hoop onto the rod of a standing table, as the model has it.

    Measures the plate pose from PLATE_SAMPLE_COUNT frames, then Enter moves
    the hoop to the synchronization point before the free end, Enter to the
    free end of the rod, and Enter or c back to the synchronization point.
    At each point the log and the operator get the planned hoop center and
    the one from the measured joint angles. At the free end the rod should
    go through the hoop center, the operator measures how far it is.

    Args:
        motion: Moves the hoop.
        frames: Camera frames, None without a camera.
        keyboard: Key presses of the operator.
        reporter: Messages for the operator.
        homography: Calibrated image to table plane homography, None when
            none is saved.
        puzzle: Rod on the plate.
        plate_height: Height of the plate top surface above the robot base
            [m].
        clock: Time of the camera frames.
    """

    def __init__(  # noqa: PLR0913
        self,
        motion: PuzzleMotion,
        frames: FrameSource | None,
        keyboard: KeyPoller,
        reporter: Reporter,
        *,
        homography: Homography | None,
        puzzle: Puzzle = Puzzle.D,
        plate_height: float = PLATE_HEIGHT,
        clock: Clock | None = None,
    ) -> None:
        self._motion = motion
        self._frames = frames
        self._keyboard = keyboard
        self._reporter = reporter
        self._homography = homography
        self._puzzle = puzzle
        self._plate_height = plate_height
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._hoop_turn = HoopTurn()

    def run(self) -> None:
        """Runs the check, until done or stopped."""
        frames, homography = self._frames, self._homography
        if frames is None or homography is None:
            self._warn(
                "The rod check needs the camera of the real robot and a saved"
                " homography."
            )
            return
        self._hoop_turn = HoopTurn()
        with self._keyboard:
            self._keyboard.discard_pending()
            plate = self._measure_standing_plate(frames, homography)
            if plate is None:
                return
            planner = RodPlanner(
                self._puzzle,
                TableMotion(
                    center_x=plate.x,
                    center_y=plate.y,
                    angular_velocity=0.0,
                    t_ref=self._clock.now(),
                    pose_ref=plate,
                ),
                self._plate_height,
            )
            free_end = planner.get_rod_points(self._clock.now())[0]
            self._info(
                f"Plate center at ({plate.x:.4f}, {plate.y:.4f}) m, heading"
                f" {math.degrees(plate.heading):.1f} deg. Free end of rod"
                f" {self._puzzle.value} by the model at"
                f" {_describe_point(free_end)}."
            )
            if not self._move_on_key(
                planner, _SYNC_INDEX, "the synchronization point"
            ):
                return
            if not self._move_on_key(
                planner, _FREE_END_INDEX, "the free end of the rod"
            ):
                return
            self._info(
                "The rod should go through the hoop center now. Measure how"
                " far it is from it, along the robot x and y axes."
            )
            self._wait_for_key({Key.ENTER, Key.STOP})
            self._move(planner, _SYNC_INDEX, "the synchronization point")

    def _measure_standing_plate(
        self, frames: FrameSource, homography: Homography
    ) -> PlatePose | None:
        """Returns the mean plate pose, None when late or the table turns."""
        self._info(
            f"Measuring the standing plate from {PLATE_SAMPLE_COUNT} frames..."
        )
        plate_poses: list[PlatePose] = []
        deadline = self._clock.now() + MEASUREMENT_TIMEOUT
        last_timestamp: float | None = None
        while len(plate_poses) < PLATE_SAMPLE_COUNT:
            if self._clock.now() > deadline:
                self._warn(
                    f"The plate was not seen in {PLATE_SAMPLE_COUNT} frames"
                    f" within {MEASUREMENT_TIMEOUT:.0f} s, check the markers."
                )
                return None
            frame = frames.latest
            if frame is not None and frame.timestamp != last_timestamp:
                last_timestamp = frame.timestamp
                plate_pose = estimate_plate_pose(frame.markers, homography)
                if plate_pose is not None:
                    plate_poses.append(plate_pose)
            self._clock.sleep(POLL_PERIOD)
        plate = _mean_plate_pose(plate_poses)
        largest_turn = max(
            abs(math.remainder(pose.heading - plate.heading, 2 * math.pi))
            for pose in plate_poses
        )
        largest_shift = max(
            math.hypot(pose.x - plate.x, pose.y - plate.y)
            for pose in plate_poses
        )
        if largest_turn > MAX_STANDING_TURN or largest_shift > (
            MAX_STANDING_SHIFT
        ):
            self._warn(
                f"The plate moved by up to {math.degrees(largest_turn):.1f}"
                f" deg and {largest_shift * _MILLIMETERS_PER_METER:.1f} mm"
                " between the frames, stop the table for the rod check."
            )
            return None
        return plate

    def _move_on_key(self, planner: RodPlanner, index: int, name: str) -> bool:
        """Moves to a path point on Enter, False on c or when out of reach."""
        self._info(f"Press Enter to move the hoop to {name}, c to stop.")
        if self._wait_for_key({Key.ENTER, Key.STOP}) is Key.STOP:
            self._info("Stopped.")
            return False
        return self._move(planner, index, name)

    def _move(self, planner: RodPlanner, index: int, name: str) -> bool:
        """Moves the hoop to a path point, False when it is out of reach.

        The move from home to the synchronization point may turn the joints
        far, see choose_hoop_turn.
        """
        now = self._clock.now()
        try:
            self._hoop_turn, joint_angles = choose_hoop_turn(
                planner,
                self._motion,
                index,
                now,
                self._motion.get_joint_angles(),
                previous_turn=self._hoop_turn,
                can_flip=index == _SYNC_INDEX,
            )
            self._motion.move_to_joint_config(joint_angles)
        except (NoJointConfigError, ValueError) as error:
            self._warn(f"{name.capitalize()} is out of reach: {error}")
            return False
        while self._motion.is_in_motion():
            self._clock.sleep(POLL_PERIOD)
        planned = planner.get_hoop_pose(now, index, self._hoop_turn)[:3, 3]
        measured = self._motion.get_hoop_pose()[:3, 3]
        distance = float(np.linalg.norm(measured - planned))
        self._info(
            f"Hoop at {name}: planned center {_describe_point(planned)},"
            f" by the joints {_describe_point(measured)},"
            f" {distance * _MILLIMETERS_PER_METER:.1f} mm apart."
        )
        return True

    def _wait_for_key(self, keys: set[Key]) -> Key:
        """Returns the first pressed key of keys."""
        while True:
            key = self._keyboard.poll_key()
            if key in keys:
                return key
            self._clock.sleep(POLL_PERIOD)

    def _info(self, message: str) -> None:
        logger.info(message)
        self._reporter.info(message)

    def _warn(self, message: str) -> None:
        logger.warning(message)
        self._reporter.warning(message)


def _mean_plate_pose(plate_poses: list[PlatePose]) -> PlatePose:
    """Returns the mean position and the circular mean heading."""
    return PlatePose(
        x=float(np.mean([pose.x for pose in plate_poses])),
        y=float(np.mean([pose.y for pose in plate_poses])),
        heading=math.atan2(
            sum(math.sin(pose.heading) for pose in plate_poses),
            sum(math.cos(pose.heading) for pose in plate_poses),
        ),
    )


def _describe_point(point: np.typing.NDArray[np.float64]) -> str:
    """Formats a point in the robot frame in meters."""
    return f"({point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f}) m"
