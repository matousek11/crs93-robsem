import concurrent.futures
import math
import re

import numpy as np
import pytest

from hoop_guide.control import MOVE_OVERHEAD
from hoop_guide.estimation import TableMotion
from hoop_guide.keyboard import Key
from hoop_guide.planning import SYNC_DISTANCE
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import RodPlanner
from hoop_guide.plate import MARKER_CENTERS
from hoop_guide.plate import MARKER_SIZE
from hoop_guide.plate import PlatePose
from hoop_guide.plate_tracker import CAMERA_LATENCY
from hoop_guide.puzzle_mode import BACK_OUT_HOLD_TIMEOUT
from hoop_guide.puzzle_mode import INITIAL_SEARCH_TIME
from hoop_guide.puzzle_mode import MEASUREMENT_TIMEOUT
from hoop_guide.puzzle_mode import MOTION_POLL_PERIOD
from hoop_guide.puzzle_mode import REFINE_SAMPLE_COUNT
from hoop_guide.puzzle_mode import REFINE_TIMEOUT
from hoop_guide.puzzle_mode import SEARCH_BASELINE
from hoop_guide.puzzle_mode import SEARCH_TIME_MARGIN
from hoop_guide.puzzle_mode import PuzzleMode
from hoop_guide.puzzle_mode import SystemClock
from hoop_guide.rods import STOP_HEIGHT
from hoop_guide.rods import Puzzle
from hoop_guide.run_schedule import BOTTOM_WAIT
from hoop_guide.run_schedule import WAIT_MARGIN
from hoop_guide.types import Homography
from hoop_guide.types import Image
from hoop_guide.types import JointConfig
from hoop_guide.types import JointSpeeds
from hoop_guide.types import PixelPoints
from hoop_guide.vision import Frame
from hoop_guide.vision import MarkerDetection

# One pixel is one meter, so marker corners are given in the robot plane.
IDENTITY = Homography(np.eye(3))
IMAGE = Image(np.zeros((2, 2, 3), dtype=np.uint8))
PLATE_MARKER_ID = 1
PLATE_HEIGHT = 0.08  # [m]
FRAME_PERIOD = 0.1  # [s]
ROTATION_CENTER = (0.40, 0.03)  # [m]
ROTATION_RADIUS = 0.06  # [m]
ANGULAR_VELOCITY = 0.2  # [rad/s]
# Each step takes 19 * MOTION_POLL_PERIOD = 0.38 s, as long as a step of the
# start search with the fast fake joints: MOVE_OVERHEAD plus the ready flag
# delay and STEP_CHECK_TIME, so the run keeps to the simulated one.
MOVING_CHECKS = 19
SYNC_HEIGHT = PLATE_HEIGHT + 0.2 + SYNC_DISTANCE
BOTTOM_HEIGHT = PLATE_HEIGHT + STOP_HEIGHT
# One turn of the table after 8 s, so the plate is where the tests expect
# it and the measurement of PLATE_SAMPLE_COUNT frames is over [s].
ENTER_TIME = 8.0 + 2 * math.pi / ANGULAR_VELOCITY
# The first search ends at once on the fake clock, but the earliest start is
# where the expected search time puts it.
FIRST_START_DELAY = SEARCH_TIME_MARGIN * INITIAL_SEARCH_TIME  # [s]
# A few steps down the rod after the start [s].
STOP_ON_ROD_TIME = ENTER_TIME + FIRST_START_DELAY + 1.5
# The search of rod D starts by itself once the frames span SEARCH_BASELINE
# from the first one of the measurement, the camera starts at 0 s [s].
D_SEARCH_TIME = SEARCH_BASELINE - CAMERA_LATENCY
# The search ends at once on the fake clock, the move to the waiting pose
# follows after the frames of the second refined motion [s].
D_WAITING_TIME = D_SEARCH_TIME + REFINE_SAMPLE_COUNT * FRAME_PERIOD
LOW_HEIGHT = PLATE_HEIGHT + 0.1  # rules make points below this unreachable


def plate_pose_at(time):
    """Pose of a plate turning about ROTATION_CENTER, facing outwards."""
    angle = ANGULAR_VELOCITY * time
    return PlatePose(
        x=ROTATION_CENTER[0] + ROTATION_RADIUS * math.cos(angle),
        y=ROTATION_CENTER[1] + ROTATION_RADIUS * math.sin(angle),
        heading=angle,
    )


def plate_marker(plate_pose):
    cosine, sine = math.cos(plate_pose.heading), math.sin(plate_pose.heading)
    center_x, center_y = MARKER_CENTERS[PLATE_MARKER_ID]
    half = MARKER_SIZE / 2
    corners_on_plate = [
        (center_x - half, center_y + half),
        (center_x + half, center_y + half),
        (center_x + half, center_y - half),
        (center_x - half, center_y - half),
    ]
    corners = [
        (
            plate_pose.x + cosine * x - sine * y,
            plate_pose.y + sine * x + cosine * y,
        )
        for x, y in corners_on_plate
    ]
    return MarkerDetection(PLATE_MARKER_ID, PixelPoints(np.array(corners)))


class FakeClock:
    def __init__(self):
        self.time = 0.0

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.time += seconds


class FakeFrames:
    """Camera with a new frame every FRAME_PERIOD of the fake clock.

    Args:
        clock: Fake clock.
        is_plate_visible: False for frames without the plate.
        plate_hidden_after: From this time the plate is not in the frames
            [s], None for never.
        frames_stop_after: From this time there is no frame [s], None for
            never.
    """

    def __init__(
        self,
        clock,
        is_plate_visible=True,
        plate_hidden_after=None,
        frames_stop_after=None,
    ):
        self._clock = clock
        self._is_plate_visible = is_plate_visible
        self._plate_hidden_after = plate_hidden_after
        self._frames_stop_after = frames_stop_after

    @property
    def latest(self):
        now = self._clock.time
        if (
            self._frames_stop_after is not None
            and now > self._frames_stop_after
        ):
            return None
        is_hidden = (
            self._plate_hidden_after is not None
            and now > self._plate_hidden_after
        )
        timestamp = math.floor(now / FRAME_PERIOD + 1e-9) * FRAME_PERIOD
        markers = (
            # The image was exposed CAMERA_LATENCY before its timestamp.
            (plate_marker(plate_pose_at(timestamp - CAMERA_LATENCY)),)
            if self._is_plate_visible and not is_hidden
            else ()
        )
        return Frame(IMAGE, timestamp, markers)


class FakeMotion:
    """Robot whose every move takes MOVING_CHECKS questions.

    Its joint configuration is the hoop position, so the joints are fast.

    Args:
        clock: Fake clock, its time is recorded with every move.
        is_reachable: Rule on the hoop pose and the time of the move.
        is_reachable_in_search: Rule the start search sees, is_reachable
            when None.
        flip_after: From this time points below LOW_HEIGHT need the fourth
            joint turned by half a turn [s], None for never.
        start_joint_angles: Joint angles before the first move [rad].
        choice_time: Time every choice of a joint configuration takes, so
            a search takes time on the fake clock [s].
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        clock,
        is_reachable=lambda pose, time: True,
        is_reachable_in_search=None,
        flip_after=None,
        start_joint_angles=None,
        choice_time=0.0,
    ):
        self._clock = clock
        self._choice_time = choice_time
        self._is_reachable = is_reachable
        self._is_reachable_in_search = is_reachable_in_search or is_reachable
        self._flip_after = flip_after
        self._remaining_checks = 0
        self._joint_angles = JointConfig(
            np.zeros(6) if start_joint_angles is None else start_joint_angles
        )
        self.moves = []

    @property
    def joint_speeds(self):
        return JointSpeeds(np.full(6, 1000.0))

    @property
    def joint_limits(self):
        return JointConfig(np.full(6, -10.0)), JointConfig(np.full(6, 10.0))

    def get_joint_angles(self):
        return self._joint_angles

    def get_hoop_pose(self):
        return self.moves[-1][1].copy()

    def get_rod_clearance(self, joint_config, rod_points):
        return math.inf

    def get_joint_configs(self, hoop_pose, rod_points=None):
        try:
            return [self.choose_joint_config(hoop_pose, None)]
        except NoJointConfigError:
            return []

    def choose_joint_config(self, hoop_pose, joint_angles, rod_points=None):
        self._clock.time += self._choice_time
        if not self._is_reachable_in_search(hoop_pose, self._clock.time):
            raise NoJointConfigError("No joint configuration.")
        is_flipped = (
            self._flip_after is not None
            and self._clock.time > self._flip_after
            and hoop_pose[2, 3] < LOW_HEIGHT
        )
        fourth_joint = math.pi if is_flipped else 0.0
        # The fifth joint is bent, zero would be the wrist singularity.
        return JointConfig(np.r_[hoop_pose[:3, 3], fourth_joint, 1.0, 0.0])

    def move_to_ik(self, hoop_pose):
        if not self._is_reachable(hoop_pose, self._clock.time):
            raise NoJointConfigError("No joint configuration.")
        self.moves.append((self._clock.time, hoop_pose.copy()))
        self._joint_angles = JointConfig(np.r_[hoop_pose[:3, 3], 0.0, 1.0, 0.0])
        self._remaining_checks = MOVING_CHECKS

    def move_to_joint_config(self, joint_config):
        # The joint configuration is the hoop position.
        hoop_pose = np.eye(4)
        hoop_pose[:3, 3] = joint_config[:3]
        if not self._is_reachable(hoop_pose, self._clock.time):
            raise ValueError("Joint angles out of limits.")
        self.moves.append((self._clock.time, hoop_pose))
        self._joint_angles = JointConfig(np.asarray(joint_config))
        self._remaining_checks = MOVING_CHECKS

    def is_in_motion(self):
        if self._remaining_checks == 0:
            return False
        self._remaining_checks -= 1
        return True

    def heights(self):
        return [pose[2, 3] for _, pose in self.moves]


class FakeRobot:
    def __init__(self):
        self.home_count = 0

    def soft_home(self):
        self.home_count += 1


class FakeKeyboard:
    """Keys pressed at given times of the fake clock."""

    def __init__(self, clock, timed_keys=()):
        self._clock = clock
        self._timed_keys = sorted(
            timed_keys, key=lambda timed_key: timed_key[0]
        )
        self.events = []

    def __enter__(self):
        self.events.append("enter")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.events.append("exit")

    def poll_key(self):
        if self._timed_keys and self._timed_keys[0][0] <= self._clock.time:
            return self._timed_keys.pop(0)[1]
        return None

    def discard_pending(self):
        self._timed_keys = [
            timed_key
            for timed_key in self._timed_keys
            if timed_key[0] > self._clock.time
        ]


class FakeReporter:
    def __init__(self):
        self.infos = []
        self.warnings = []

    def info(self, message):
        self.infos.append(message)

    def warning(self, message):
        self.warnings.append(message)


class Run:
    """Everything a puzzle run used, for the asserts."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        timed_keys=(),
        motion_class=None,
        is_reachable=lambda pose, time: True,
        is_reachable_in_search=None,
        flip_after=None,
        start_joint_angles=None,
        choice_time=0.0,
        has_camera=True,
        is_plate_visible=True,
        plate_hidden_after=None,
        frames_stop_after=None,
        homography=IDENTITY,
        plate_height=PLATE_HEIGHT,
        search_executor=None,
    ):
        self.clock = FakeClock()
        self.motion = (motion_class or FakeMotion)(
            self.clock,
            is_reachable,
            is_reachable_in_search,
            flip_after,
            start_joint_angles,
            choice_time,
        )
        self.robot = FakeRobot()
        self.keyboard = FakeKeyboard(self.clock, timed_keys)
        self.reporter = FakeReporter()
        frames = (
            FakeFrames(
                self.clock,
                is_plate_visible,
                plate_hidden_after,
                frames_stop_after,
            )
            if has_camera
            else None
        )
        self.mode = PuzzleMode(
            self.motion,
            self.robot,
            frames,
            self.keyboard,
            self.reporter,
            homography=homography,
            plate_height=plate_height,
            clock=self.clock,
            search_executor=search_executor,
        )

    def run(self, puzzle=Puzzle.A1):
        self.mode.run(puzzle)
        return self


def run_puzzle(**options):
    return Run(**options).run()


def complete_run():
    return run_puzzle(timed_keys=[(ENTER_TIME, Key.ENTER)])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"has_camera": False}, "camera"),
        ({"homography": None}, "homography"),
        ({"plate_height": None}, "PLATE_HEIGHT"),
    ],
    ids=["no_camera", "no_homography", "no_plate_height"],
)
def test_missing_requirement_is_reported_before_anything_moves(
    options, message
):
    run = run_puzzle(**options)

    assert message in run.reporter.warnings[0]
    assert run.motion.moves == []
    assert run.keyboard.events == []


def test_complete_run_goes_down_to_the_stop_height_and_back_home():
    run = complete_run()

    heights = run.motion.heights()
    assert heights[0] == pytest.approx(SYNC_HEIGHT)
    assert min(heights) == pytest.approx(BOTTOM_HEIGHT)
    assert heights[-1] == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 1
    assert run.reporter.warnings == []
    assert run.keyboard.events == ["enter", "exit"]


def test_hoop_follows_the_sync_point_until_enter():
    run = complete_run()

    before_enter = [
        pose[2, 3] for time, pose in run.motion.moves if time < ENTER_TIME
    ]
    assert len(before_enter) > 1
    assert before_enter == pytest.approx([SYNC_HEIGHT] * len(before_enter))


def test_moves_aim_at_the_plate_predicted_for_the_arrival():
    run = complete_run()

    sync_moves = [
        (time, pose)
        for time, pose in run.motion.moves
        if pose[2, 3] == pytest.approx(SYNC_HEIGHT)
    ]
    for time, pose in sync_moves:
        # The fake joints are fast, the move itself takes almost no time.
        plate = plate_pose_at(time + MOVE_OVERHEAD)
        np.testing.assert_allclose(pose[:2, 3], (plate.x, plate.y), atol=1e-4)


def test_hoop_goes_down_then_follows_the_bottom_then_goes_back_up():
    run = complete_run()

    heights = run.motion.heights()
    # From the last move at the sync point on.
    first_down = next(
        index
        for index, height in enumerate(heights)
        if height < SYNC_HEIGHT - 1e-9
    )
    after_enter = heights[first_down - 1 :]
    lowest = after_enter.index(min(after_enter))
    assert np.all(np.diff(after_enter[: lowest + 1]) < 0)
    at_bottom = [
        time
        for time, pose in run.motion.moves
        if pose[2, 3] == pytest.approx(BOTTOM_HEIGHT)
    ]
    step_time = MOVING_CHECKS * MOTION_POLL_PERIOD
    assert at_bottom[-1] - at_bottom[0] >= BOTTOM_WAIT - step_time
    rest = after_enter[lowest + len(at_bottom) :]
    assert np.all(np.diff(rest) > 0)


def test_operator_messages_are_also_logged(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        run = complete_run()

    assert set(run.reporter.infos) <= {r.getMessage() for r in caplog.records}


def test_stop_during_the_measurement_ends_without_moving():
    run = run_puzzle(timed_keys=[(1.0, Key.STOP)])

    assert run.motion.moves == []
    assert "Stopped." in run.reporter.infos
    assert run.robot.home_count == 0


def test_plate_not_seen_ends_after_the_timeout_without_moving():
    run = run_puzzle(is_plate_visible=False)

    assert "not seen" in run.reporter.warnings[0]
    assert run.clock.time >= MEASUREMENT_TIMEOUT
    assert run.motion.moves == []


def test_stop_at_the_sync_point_leaves_the_hoop_there():
    run = run_puzzle(timed_keys=[(ENTER_TIME, Key.STOP)])

    assert min(run.motion.heights()) == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 0


def test_stop_on_the_rod_goes_back_out_and_home():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER), (STOP_ON_ROD_TIME, Key.STOP)]
    )

    heights = run.motion.heights()
    assert min(heights) > BOTTOM_HEIGHT + 0.05
    assert heights[-1] == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 1


def test_stop_while_following_the_bottom_goes_back_out_and_home():
    # Enter is noticed within one step after ENTER_TIME, one more step follows
    # the sync point, then every point down the rod takes one step. Stop
    # early in BOTTOM_WAIT.
    still_table = TableMotion(0.5, 0.0, 0.0, 0.0, PlatePose(0.5, 0.0, 0.0))
    path = RodPlanner(Puzzle.A1, still_table, PLATE_HEIGHT).update(0.0, 0)
    step_time = MOVING_CHECKS * MOTION_POLL_PERIOD
    latest_bottom_time = (
        ENTER_TIME + FIRST_START_DELAY + (len(path) + 1) * step_time
    )
    stop_at_bottom_time = latest_bottom_time + 0.2
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER), (stop_at_bottom_time, Key.STOP)]
    )

    assert "Stopped on the rod." in run.reporter.infos
    assert min(run.motion.heights()) == pytest.approx(BOTTOM_HEIGHT)
    assert run.motion.heights()[-1] == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 1


def test_going_back_out_starts_one_point_above_the_reached_one():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER), (STOP_ON_ROD_TIME, Key.STOP)]
    )

    heights = run.motion.heights()
    lowest = heights.index(min(heights))
    assert heights[lowest + 1] == pytest.approx(heights[lowest - 1])
    assert heights[lowest + 1] > heights[lowest]


def test_unreachable_first_point_on_the_rod_goes_home_from_the_sync_point():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER)],
        is_reachable=lambda pose, time: pose[2, 3] > SYNC_HEIGHT - 0.01,
        is_reachable_in_search=lambda pose, time: True,
    )

    assert "out of reach" in run.reporter.warnings[0]
    assert run.motion.heights() == pytest.approx(
        [SYNC_HEIGHT] * len(run.motion.moves)
    )
    assert run.robot.home_count == 1


def test_stop_while_going_back_out_is_ignored():
    run = run_puzzle(
        timed_keys=[
            (ENTER_TIME, Key.ENTER),
            (STOP_ON_ROD_TIME, Key.STOP),
            (STOP_ON_ROD_TIME + 0.3, Key.STOP),
        ]
    )

    assert run.motion.heights()[-1] == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 1


def test_point_out_of_reach_only_in_reality_goes_back_out_and_home():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER)],
        is_reachable=lambda pose, time: pose[2, 3] >= LOW_HEIGHT,
        is_reachable_in_search=lambda pose, time: True,
    )

    assert "out of reach" in run.reporter.warnings[0]
    heights = run.motion.heights()
    assert min(heights) >= LOW_HEIGHT
    assert heights[-1] == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 1


def test_joint_flip_on_the_rod_is_not_sent_and_the_hoop_goes_back_out():
    # The start search does not see the flip, it appears after the start.
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER)],
        flip_after=ENTER_TIME + FIRST_START_DELAY + 0.5,
    )

    assert "Joint 4 would turn by 180 deg" in run.reporter.warnings[0]
    assert min(run.motion.heights()) >= LOW_HEIGHT
    assert run.motion.heights()[-1] == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 1


def test_move_from_home_to_the_sync_point_may_turn_a_joint_far():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER)],
        start_joint_angles=np.full(6, 3.0),
    )

    assert run.reporter.warnings == []
    assert run.robot.home_count == 1


def test_joint_angles_of_every_step_are_logged(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        complete_run()

    step_messages = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Step to path point")
    ]
    assert step_messages
    assert all("joints [" in message for message in step_messages)


def test_simulated_run_is_logged_step_by_step(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        complete_run()

    messages = [r.getMessage() for r in caplog.records]
    simulated = [m for m in messages if m.startswith("Simulated step")]
    assert simulated
    assert any(m.startswith("Simulated run:") for m in messages)


def test_every_step_on_the_rod_is_checked_in_the_log(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        complete_run()

    messages = [r.getMessage() for r in caplog.records]
    checks = [m for m in messages if m.startswith("Check ")]
    steps_on_rod = [
        m for m in messages if re.match(r"Step to path point [1-9]", m)
    ]
    assert len(checks) >= len(steps_on_rod) > 0
    assert all("mm off the rod" in m for m in checks)
    assert any("against the simulation" in m for m in checks)
    assert any("off the prediction" in m for m in checks)


def step_messages(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Step to path point")
    ]


def test_rod_d_steps_on_the_rod_take_the_planned_hoop_turns(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        run = run_rod_d()

    first_on_rod = next(
        m for m in step_messages(caplog) if m.startswith("Step to path point 1")
    )
    assert "planned" in first_on_rod
    assert not any("Leaving the simulated run" in m for m in run.reporter.infos)


class SlowMotion(FakeMotion):
    """Robot whose every move takes twice as long as the simulated one."""

    def move_to_joint_config(self, joint_config):
        super().move_to_joint_config(joint_config)
        self._remaining_checks = 2 * MOVING_CHECKS


def test_rod_d_run_behind_the_simulation_chooses_the_hoop_turns(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        run = run_rod_d(motion_class=SlowMotion)

    leaving = [
        m for m in run.reporter.infos if "Leaving the simulated run" in m
    ]
    assert len(leaving) == 1
    assert "against the simulation" in leaving[0]
    assert "chosen" in step_messages(caplog)[-1]
    assert run.robot.home_count == 1


class FastMotion(FakeMotion):
    """Robot whose every move takes half as long as the simulated one."""

    def move_to_joint_config(self, joint_config):
        super().move_to_joint_config(joint_config)
        self._remaining_checks = MOVING_CHECKS // 2


def test_rod_d_run_ahead_of_the_simulation_waits_for_it(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        run = run_rod_d(motion_class=FastMotion)

    checks = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Check down")
    ]
    assert checks
    assert all("sent +0.00 s against the simulation" in m for m in checks)
    assert not any("Leaving the simulated run" in m for m in run.reporter.infos)


class FirstStepChoiceFails(FakeMotion):
    """Robot whose first choice of joints after the move to the waiting pose
    of rod D fails, the planned turn of the first step on the rod."""

    has_failed = False

    def choose_joint_config(self, hoop_pose, joint_angles, rod_points=None):
        if len(self.moves) == 1 and not self.has_failed:
            self.has_failed = True
            raise NoJointConfigError("No joint configuration.")
        return super().choose_joint_config(hoop_pose, joint_angles, rod_points)


def test_rod_d_planned_turn_out_of_reach_chooses_another_and_goes_on():
    run = run_rod_d(motion_class=FirstStepChoiceFails)

    assert any(
        "Leaving the simulated run, No joint configuration" in m
        for m in run.reporter.infos
    )
    assert min(run.motion.heights()) == pytest.approx(BOTTOM_HEIGHT)
    assert run.reporter.warnings == []
    assert run.robot.home_count == 1


@pytest.mark.parametrize(
    ("camera_option", "expected"),
    [
        ("plate_hidden_after", "plate not seen"),
        ("frames_stop_after", "no camera frame"),
    ],
    ids=["plate_hidden", "no_frames"],
)
def test_check_says_when_the_camera_cannot_see_the_plate(
    caplog, camera_option, expected
):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        run_puzzle(
            timed_keys=[(ENTER_TIME, Key.ENTER)],
            **{camera_option: ENTER_TIME},
        )

    checks = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Check ")
    ]
    assert checks
    assert all(expected in check for check in checks)


def test_tilted_hoop_is_logged_with_its_tilt(caplog):
    # Only a hoop axis tilted away from the vertical rod is reachable.
    def is_tilted(pose, time):
        return pose[2, 2] > -math.cos(math.radians(5.0))

    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        run = run_puzzle(
            timed_keys=[(ENTER_TIME, Key.ENTER)],
            is_reachable_in_search=is_tilted,
        )

    assert run.robot.home_count == 1
    assert any(
        "tilt 10 deg toward" in record.getMessage() for record in caplog.records
    )


def test_start_passed_during_a_long_search_does_not_go_down():
    # Every choice of joints takes 0.1 s, the search outlasts its estimate.
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER), (ENTER_TIME + 1000.0, Key.STOP)],
        choice_time=0.1,
    )

    assert "the start has passed" in run.reporter.warnings[0]
    assert min(run.motion.heights()) == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 0


def test_without_a_safe_start_the_hoop_stays_at_the_sync_point():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER), (ENTER_TIME + 3.0, Key.STOP)],
        is_reachable=lambda pose, time: pose[2, 3] >= LOW_HEIGHT,
    )

    assert "No run down the rod goes through" in run.reporter.warnings[0]
    assert min(run.motion.heights()) == pytest.approx(SYNC_HEIGHT)
    assert run.robot.home_count == 0


def test_enter_searches_again_after_no_safe_start():
    def is_reachable(pose, time):
        return pose[2, 3] >= LOW_HEIGHT or time > ENTER_TIME + 2.0

    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER), (ENTER_TIME + 3.0, Key.ENTER)],
        is_reachable=is_reachable,
    )

    assert len(run.reporter.warnings) == 1
    assert min(run.motion.heights()) == pytest.approx(BOTTOM_HEIGHT)
    assert run.robot.home_count == 1


def test_hoop_waits_at_the_sync_point_until_a_safe_start():
    # Low points are out of reach while the rod is nearer to the robot than
    # the table axis. At ENTER_TIME the plate is there and turns away.
    def is_reachable(pose, time):
        return pose[2, 3] >= LOW_HEIGHT or pose[0, 3] >= ROTATION_CENTER[0]

    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER)], is_reachable=is_reachable
    )

    low_moves = [
        (time, pose)
        for time, pose in run.motion.moves
        if pose[2, 3] < LOW_HEIGHT
    ]
    assert low_moves
    assert low_moves[0][0] > ENTER_TIME + 5.0
    assert all(pose[0, 3] >= ROTATION_CENTER[0] for _, pose in low_moves)
    assert any("Going down the rod in" in info for info in run.reporter.infos)
    assert run.reporter.warnings == []
    assert run.robot.home_count == 1


def test_unreachable_sync_point_ends_without_going_down():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER)],
        is_reachable=lambda pose, time: False,
    )

    assert "Synchronization point is out of reach" in run.reporter.warnings[0]
    assert run.motion.moves == []
    assert run.robot.home_count == 0


def test_failed_way_back_out_warns_and_does_not_go_home():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER), (STOP_ON_ROD_TIME, Key.STOP)],
        is_reachable=lambda pose, time: time < STOP_ON_ROD_TIME,
    )

    assert "Going back out failed" in run.reporter.warnings[0]
    assert run.robot.home_count == 0
    assert run.keyboard.events == ["enter", "exit"]


def test_keys_pressed_before_the_run_are_dropped():
    run = run_puzzle(timed_keys=[(0.0, Key.STOP), (ENTER_TIME, Key.ENTER)])

    assert run.robot.home_count == 1


def test_keyboard_is_closed_when_the_robot_fails():
    class FailingMotion(FakeMotion):
        def is_in_motion(self):
            raise RuntimeError("Check ready: error.")

    run = Run(timed_keys=[(ENTER_TIME, Key.ENTER)], motion_class=FailingMotion)

    with pytest.raises(RuntimeError, match="Check ready"):
        run.run()

    assert run.keyboard.events == ["enter", "exit"]


def test_system_clock_sleeps_for_the_time():
    clock = SystemClock()
    start = clock.now()

    clock.sleep(0.01)

    assert clock.now() - start >= 0.01


ROD_D_SYNC_HEIGHT = PLATE_HEIGHT + 0.155
# Sync point of rod D in the plate frame, beyond its free end [m].
ROD_D_SYNC_X = 0.085 + SYNC_DISTANCE


# After the hoop got to the bottom of rod D in every test, Enter returns it
# home [s].
ROD_D_HOME_TIME = 150.0


def run_rod_d(timed_keys=(), **options):
    timed_keys = [*timed_keys, (ROD_D_HOME_TIME, Key.ENTER)]
    return Run(timed_keys=timed_keys, **options).run(Puzzle.D)


def test_rod_d_hoop_moves_once_to_the_start_and_stands_there():
    run = run_rod_d()

    (waiting_time, waiting_pose), (start_time, _) = run.motion.moves[:2]
    # After the search, which ends at once, and the frames of the refined
    # table motion.
    assert D_SEARCH_TIME <= waiting_time <= D_SEARCH_TIME + REFINE_TIMEOUT
    assert start_time - waiting_time >= WAIT_MARGIN
    plate = plate_pose_at(start_time)
    expected_x = plate.x + math.cos(plate.heading) * ROD_D_SYNC_X
    expected_y = plate.y + math.sin(plate.heading) * ROD_D_SYNC_X
    np.testing.assert_allclose(
        waiting_pose[:3, 3],
        (expected_x, expected_y, ROD_D_SYNC_HEIGHT),
        atol=2e-3,
    )


def test_rod_d_log_has_the_table_and_the_plate_when_going_down(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        run = run_rod_d()

    going_down = next(
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Going down:")
    )
    assert (
        f"center of rotation ({ROTATION_CENTER[0]:.4f},"
        f" {ROTATION_CENTER[1]:.4f}) m" in going_down
    )
    assert f"{ROTATION_RADIUS * 1000:.1f} mm from it" in going_down
    assert f"turning left at {ANGULAR_VELOCITY:.4f} rad/s" in going_down
    # Logged when the first step is sent, at the start.
    plate = plate_pose_at(run.motion.moves[1][0])
    heading = math.degrees(math.remainder(plate.heading, 2 * math.pi))
    heading_match = re.search(r"heading ([+-][\d.]+) deg", going_down)
    assert heading_match is not None
    logged_heading = float(heading_match[1])
    assert logged_heading == pytest.approx(heading, abs=0.5)


def test_rod_d_without_a_start_logs_the_table_and_the_plate(caplog):
    with caplog.at_level("INFO", logger="hoop_guide.puzzle_mode"):
        run_rod_d(
            timed_keys=[(D_SEARCH_TIME + 3.0, Key.STOP)],
            is_reachable=lambda pose, time: pose[2, 3] >= LOW_HEIGHT,
        )

    assert any(
        record.getMessage().startswith("No run found: center of rotation")
        for record in caplog.records
    )


def bottom_moves(run):
    return [
        (time, pose)
        for time, pose in run.motion.moves
        if pose[2, 3] == pytest.approx(BOTTOM_HEIGHT)
    ]


def test_rod_d_hoop_follows_the_bottom_until_enter_returns_it_home():
    run = run_rod_d()

    at_bottom = bottom_moves(run)
    assert run.motion.heights()[-1] == pytest.approx(BOTTOM_HEIGHT)
    assert at_bottom[-1][0] > ROD_D_HOME_TIME - 1.0
    # The rod turns, the hoop goes around with it.
    assert not np.allclose(at_bottom[0][1][:2, 3], at_bottom[-1][1][:2, 3])
    assert run.robot.home_count == 1
    assert run.reporter.warnings == []


def test_rod_d_stop_while_following_the_bottom_stands_until_enter():
    run = run_rod_d(timed_keys=[(ROD_D_HOME_TIME - 50.0, Key.STOP)])

    assert bottom_moves(run)[-1][0] < ROD_D_HOME_TIME - 49.0
    assert "The hoop stays at the bottom, press Enter to return home." in (
        run.reporter.infos
    )
    assert run.robot.home_count == 1


def test_rod_d_bottom_out_of_reach_while_following_stands_until_enter():
    def is_reachable(pose, time):
        return time < ROD_D_HOME_TIME - 50.0

    run = run_rod_d(
        is_reachable=is_reachable,
        is_reachable_in_search=lambda pose, time: True,
    )

    assert "The bottom is out of reach" in run.reporter.warnings[0]
    assert bottom_moves(run)[-1][0] < ROD_D_HOME_TIME - 49.0
    assert run.robot.home_count == 1


def test_rod_d_stop_on_the_rod_stays_there_until_enter_returns_it_home():
    # A few steps down the rod after the start.
    run = run_rod_d(timed_keys=[(D_WAITING_TIME + 16.5, Key.STOP)])

    heights = run.motion.heights()
    assert BOTTOM_HEIGHT < heights[-1] < ROD_D_SYNC_HEIGHT
    assert heights[-1] == pytest.approx(min(heights))
    assert any(
        info.startswith("The hoop stays at path point")
        for info in run.reporter.infos
    )
    assert run.robot.home_count == 1
    assert run.clock.time >= ROD_D_HOME_TIME


def test_rod_d_start_search_with_an_executor_goes_down_and_back_home():
    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        run = run_rod_d(search_executor=executor)

    assert min(run.motion.heights()) == pytest.approx(BOTTOM_HEIGHT)
    assert run.robot.home_count == 1
    assert run.reporter.warnings == []


def test_rod_d_stop_while_collecting_frames_does_not_move():
    run = run_rod_d(timed_keys=[(D_SEARCH_TIME - 10.0, Key.STOP)])

    assert run.motion.moves == []
    assert run.robot.home_count == 0
    assert "Stopped." in run.reporter.infos


def test_rod_d_stop_during_the_search_ends_it_without_moving():
    # Every choice of joints takes 0.01 s, the first start alone takes
    # several seconds and finds a run.
    run = run_rod_d(
        timed_keys=[(D_SEARCH_TIME + 0.5, Key.STOP)], choice_time=0.01
    )

    assert run.motion.moves == []
    assert run.robot.home_count == 0
    assert run.reporter.infos[-1] == "Stopped."


def test_rod_d_stop_while_waiting_returns_home_without_going_down():
    # The hoop stands at the waiting pose WAIT_MARGIN before the start.
    run = run_rod_d(timed_keys=[(D_WAITING_TIME + 1.0, Key.STOP)])

    assert len(run.motion.moves) == 1
    assert run.robot.home_count == 1
    assert "Stopped, returning home." in run.reporter.infos


def test_rod_d_without_a_start_stays_home_until_stopped():
    run = run_rod_d(
        timed_keys=[(D_SEARCH_TIME + 3.0, Key.STOP)],
        is_reachable=lambda pose, time: pose[2, 3] >= LOW_HEIGHT,
    )

    assert "No run down the rod with the joints" in run.reporter.warnings[0]
    assert run.motion.moves == []
    assert run.robot.home_count == 0


def test_rod_d_enter_searches_again_after_no_start():
    def is_reachable(pose, time):
        return pose[2, 3] >= LOW_HEIGHT or time > D_SEARCH_TIME + 2.0

    run = run_rod_d(
        timed_keys=[(D_SEARCH_TIME + 3.0, Key.ENTER)],
        is_reachable=is_reachable,
    )

    assert len(run.reporter.warnings) == 1
    assert min(run.motion.heights()) == pytest.approx(BOTTOM_HEIGHT)
    assert run.robot.home_count == 1


def test_rod_d_start_passed_during_a_long_search_is_a_turn_later():
    # Every choice of joints takes 0.01 s, the search outlasts its estimate
    # and the starts it found have passed when it ends.
    run = run_rod_d(choice_time=0.01)

    (waiting_time, _), (start_time, _) = run.motion.moves[:2]
    assert start_time - waiting_time >= WAIT_MARGIN
    assert min(run.motion.heights()) == pytest.approx(BOTTOM_HEIGHT)
    assert run.reporter.warnings == []


def test_rod_d_waiting_pose_out_of_reach_only_in_reality_does_not_move():
    run = run_rod_d(
        is_reachable=lambda pose, time: False,
        is_reachable_in_search=lambda pose, time: True,
    )

    assert "Waiting pose is out of reach" in run.reporter.warnings[0]
    assert run.motion.moves == []
    assert run.robot.home_count == 0


def test_rod_d_arrival_after_the_start_returns_home_without_going_down():
    class SlowFirstMove(FakeMotion):
        def move_to_joint_config(self, joint_config):
            super().move_to_joint_config(joint_config)
            # The move to the waiting pose takes 100 s.
            self._remaining_checks = round(100.0 / MOTION_POLL_PERIOD)

    run = run_rod_d(motion_class=SlowFirstMove)

    assert "after the start, returning home" in run.reporter.warnings[0]
    assert len(run.motion.moves) == 1
    assert run.robot.home_count == 1


def up_out_of_reach(fail_count):
    """Rule whose first fail_count moves up from the bottom fail."""
    state = {"has_reached_bottom": False, "fail_count": 0}

    def is_reachable(pose, time):
        if pose[2, 3] == pytest.approx(BOTTOM_HEIGHT):
            state["has_reached_bottom"] = True
            return True
        if state["has_reached_bottom"] and state["fail_count"] < fail_count:
            state["fail_count"] += 1
            return False
        return True

    return is_reachable


def test_way_up_out_of_reach_for_a_while_follows_the_point_then_goes_on():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER)],
        is_reachable=up_out_of_reach(fail_count=3),
        is_reachable_in_search=lambda pose, time: True,
    )

    assert any("the hoop follows point" in info for info in run.reporter.infos)
    assert run.motion.heights()[-1] == pytest.approx(SYNC_HEIGHT)
    assert run.reporter.warnings == []
    assert run.robot.home_count == 1


def test_way_up_out_of_reach_too_long_warns_and_does_not_go_home():
    run = run_puzzle(
        timed_keys=[(ENTER_TIME, Key.ENTER)],
        is_reachable=up_out_of_reach(fail_count=10**6),
        is_reachable_in_search=lambda pose, time: True,
    )

    assert "Going back out failed" in run.reporter.warnings[0]
    at_bottom = [
        time
        for time, pose in run.motion.moves
        if pose[2, 3] == pytest.approx(BOTTOM_HEIGHT)
    ]
    assert at_bottom[-1] - at_bottom[0] >= BACK_OUT_HOLD_TIMEOUT
    assert run.robot.home_count == 0


def test_rod_d_table_motion_is_refined_before_the_move_to_the_start():
    run = run_rod_d()

    assert any("Table motion refined" in info for info in run.reporter.infos)
    assert run.robot.home_count == 1


def test_rod_d_without_new_frames_goes_on_with_the_measured_motion():
    run = run_rod_d(frames_stop_after=D_SEARCH_TIME)

    assert any(
        "the table motion is not refined" in info for info in run.reporter.infos
    )
    assert min(run.motion.heights()) == pytest.approx(BOTTOM_HEIGHT)


def test_rod_d_waiting_pose_of_the_refined_motion_out_of_reach_searches_again():
    # The sync point is out of reach after the search, when the start is
    # retimed after the second refined motion.
    def is_reachable_in_search(pose, time):
        return (
            time <= D_SEARCH_TIME + 0.5 or pose[2, 3] < ROD_D_SYNC_HEIGHT - 0.01
        )

    run = run_rod_d(
        timed_keys=[(D_WAITING_TIME + 5.0, Key.STOP)],
        is_reachable_in_search=is_reachable_in_search,
    )

    assert "refined table motion is out of reach" in run.reporter.warnings[0]
    assert run.motion.moves == []


def test_rod_d_waits_for_frames_over_the_search_baseline_before_searching():
    run = run_rod_d()

    assert any("Collecting frames for" in info for info in run.reporter.infos)
    assert run.motion.moves[0][0] >= SEARCH_BASELINE
    assert run.robot.home_count == 1


def test_rod_d_table_motion_is_refined_while_the_hoop_waits():
    run = run_rod_d()

    assert any(
        "Table motion refined" in info and "at the start" in info
        for info in run.reporter.infos
    )


def test_rod_d_hidden_plate_while_waiting_keeps_the_start():
    # The plate is hidden from the move to the waiting pose on.
    run = run_rod_d(plate_hidden_after=D_WAITING_TIME + 0.5)

    assert any(
        "while the hoop waited, the table motion is not refined" in info
        for info in run.reporter.infos
    )
    assert min(run.motion.heights()) == pytest.approx(BOTTOM_HEIGHT)
