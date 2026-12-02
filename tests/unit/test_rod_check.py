import math

import numpy as np
import pytest

from hoop_guide.keyboard import Key
from hoop_guide.planning import SYNC_DISTANCE
from hoop_guide.plate import PlatePose
from hoop_guide.rod_check import MEASUREMENT_TIMEOUT
from hoop_guide.rod_check import RodCheck
from hoop_guide.vision import Frame
from tests.unit.test_puzzle_mode import FRAME_PERIOD
from tests.unit.test_puzzle_mode import IDENTITY
from tests.unit.test_puzzle_mode import IMAGE
from tests.unit.test_puzzle_mode import PLATE_HEIGHT
from tests.unit.test_puzzle_mode import FakeClock
from tests.unit.test_puzzle_mode import FakeKeyboard
from tests.unit.test_puzzle_mode import FakeMotion
from tests.unit.test_puzzle_mode import FakeReporter
from tests.unit.test_puzzle_mode import plate_marker

STANDING_PLATE = PlatePose(0.45, 0.03, 0.3)
# Free end of rod D in the plate frame [m].
FREE_END_ON_PLATE = (0.085, 0.155)
# The 10 frames of the measurement are over after about 1 s.
FIRST_KEY_TIME = 2.0


class PlateFrames:
    """Camera with a new frame every FRAME_PERIOD of the fake clock.

    Args:
        clock: Fake clock.
        angular_velocity: Of the table, 0 for a standing one [rad/s].
        is_plate_visible: False for frames without the plate.
    """

    def __init__(self, clock, angular_velocity=0.0, is_plate_visible=True):
        self._clock = clock
        self._angular_velocity = angular_velocity
        self._is_plate_visible = is_plate_visible

    @property
    def latest(self):
        timestamp = (
            math.floor(self._clock.time / FRAME_PERIOD + 1e-9) * FRAME_PERIOD
        )
        plate = PlatePose(
            STANDING_PLATE.x,
            STANDING_PLATE.y,
            STANDING_PLATE.heading + self._angular_velocity * timestamp,
        )
        markers = (plate_marker(plate),) if self._is_plate_visible else ()
        return Frame(IMAGE, timestamp, markers)


def run_check(
    timed_keys=(),
    angular_velocity=0.0,
    is_plate_visible=True,
    has_camera=True,
    is_reachable_in_search=None,
):
    clock = FakeClock()
    motion = FakeMotion(clock, is_reachable_in_search=is_reachable_in_search)
    reporter = FakeReporter()
    keyboard = FakeKeyboard(clock, timed_keys)
    frames = (
        PlateFrames(clock, angular_velocity, is_plate_visible)
        if has_camera
        else None
    )
    RodCheck(
        motion,
        frames,
        keyboard,
        reporter,
        homography=IDENTITY,
        plate_height=PLATE_HEIGHT,
        clock=clock,
    ).run()
    return motion, reporter


def on_the_plate(plate_x):
    """Point of rod D at the free end height, plate_x along the plate x."""
    cosine = math.cos(STANDING_PLATE.heading)
    sine = math.sin(STANDING_PLATE.heading)
    return (
        STANDING_PLATE.x + cosine * plate_x,
        STANDING_PLATE.y + sine * plate_x,
        PLATE_HEIGHT + FREE_END_ON_PLATE[1],
    )


SYNC_POINT = on_the_plate(FREE_END_ON_PLATE[0] + SYNC_DISTANCE)
FREE_END = on_the_plate(FREE_END_ON_PLATE[0])
ALL_ENTERS = [
    (FIRST_KEY_TIME, Key.ENTER),
    (FIRST_KEY_TIME + 2.0, Key.ENTER),
    (FIRST_KEY_TIME + 4.0, Key.ENTER),
]


def test_hoop_goes_to_the_sync_point_the_free_end_and_back():
    motion, reporter = run_check(ALL_ENTERS)

    positions = [pose[:3, 3] for _, pose in motion.moves]
    np.testing.assert_allclose(
        positions, [SYNC_POINT, FREE_END, SYNC_POINT], atol=1e-6
    )
    assert reporter.warnings == []


def test_operator_gets_the_free_end_and_the_hoop_centers():
    _, reporter = run_check(ALL_ENTERS)

    assert any("Free end of rod D by the model" in i for i in reporter.infos)
    assert sum("mm apart" in info for info in reporter.infos) == 3
    assert any("Measure how far" in info for info in reporter.infos)


def test_stop_at_the_free_end_still_goes_back_out():
    keys = [*ALL_ENTERS[:2], (FIRST_KEY_TIME + 4.0, Key.STOP)]

    motion, _ = run_check(keys)

    assert len(motion.moves) == 3
    np.testing.assert_allclose(
        motion.moves[-1][1][:3, 3], SYNC_POINT, atol=1e-6
    )


@pytest.mark.parametrize(
    "keys",
    [
        [(FIRST_KEY_TIME, Key.STOP)],
        [(FIRST_KEY_TIME, Key.ENTER), (FIRST_KEY_TIME + 2.0, Key.STOP)],
    ],
    ids=["before_the_sync_point", "before_the_free_end"],
)
def test_stop_before_the_free_end_leaves_the_hoop_where_it_is(keys):
    motion, reporter = run_check(keys)

    assert len(motion.moves) == len(keys) - 1
    assert "Stopped." in reporter.infos


def test_turning_table_is_not_checked():
    motion, reporter = run_check(ALL_ENTERS, angular_velocity=0.2)

    assert "stop the table" in reporter.warnings[0]
    assert motion.moves == []


def test_plate_not_seen_ends_after_the_timeout():
    motion, reporter = run_check(ALL_ENTERS, is_plate_visible=False)

    assert f"within {MEASUREMENT_TIMEOUT:.0f} s" in reporter.warnings[0]
    assert motion.moves == []


def test_check_without_a_camera_does_not_move():
    motion, reporter = run_check(ALL_ENTERS, has_camera=False)

    assert "camera" in reporter.warnings[0]
    assert motion.moves == []


def test_free_end_out_of_reach_is_reported():
    def is_reachable_in_search(pose, time):
        return math.dist(pose[:3, 3], FREE_END) > 0.01

    motion, reporter = run_check(
        ALL_ENTERS, is_reachable_in_search=is_reachable_in_search
    )

    assert "The free end of the rod is out of reach" in reporter.warnings[0]
    assert len(motion.moves) == 1
