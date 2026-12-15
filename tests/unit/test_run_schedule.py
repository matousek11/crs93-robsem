import concurrent.futures
import math

import numpy as np
import pytest

from hoop_guide.control import get_lead_time
from hoop_guide.control import get_move_time
from hoop_guide.estimation import TableMotion
from hoop_guide.planning import MIN_WRIST_BEND
from hoop_guide.planning import WRIST_BEND_JOINT
from hoop_guide.planning import HoopTurn
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import RodPlanner
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.run_schedule import GOOD_JOINT_MARGIN
from hoop_guide.run_schedule import MIN_JOINT_MARGIN
from hoop_guide.run_schedule import SEARCH_WINDOW
from hoop_guide.run_schedule import WAIT_MARGIN
from hoop_guide.run_schedule import WAITING_HANDLE_ANGLE_STEP
from hoop_guide.run_schedule import WAITING_SEARCH_STEP
from hoop_guide.run_schedule import RunPhase
from hoop_guide.run_schedule import choose_waiting_start
from hoop_guide.run_schedule import find_run_schedule
from hoop_guide.run_schedule import find_waiting_run_schedules
from hoop_guide.run_schedule import get_heading_time_shift
from hoop_guide.run_schedule import get_turn_time
from hoop_guide.run_schedule import retime_waiting_start
from hoop_guide.types import JointConfig
from hoop_guide.types import JointSpeeds

PLATE_HEIGHT = 0.08  # [m]
LOW = PLATE_HEIGHT + 0.1  # points below this are "low" in the rules [m]
ROTATION_CENTER = (0.40, 0.0)  # [m]
ROTATION_RADIUS = 0.06  # [m]
ANGULAR_VELOCITY = 0.2  # [rad/s]
START_DELAY = 3.0  # time the search is given before the earliest start [s]
NEAR_X = 0.40  # the rules make points nearer to the robot unreachable [m]


class FakeKinematics:
    """Joint configuration is the hoop position, so moves are short.

    Args:
        is_reachable: Rule on the hoop pose.
        flip_below: Below this height a joint turns by half a turn [m].
        lowest_x: Lower limit of the joint that is the hoop x [m], the
            joints have no other limits.
        wrist_bend: Angle of the wrist bend joint for a hoop pose [rad].
        rod_clearance: Clearance from the rod for joint angles and rod
            points [m].
    """

    def __init__(
        self,
        is_reachable=lambda pose: True,
        flip_below=None,
        lowest_x=-math.inf,
        wrist_bend=lambda pose: 1.0,
        rod_clearance=lambda joint_config, rod_points: math.inf,
    ):
        self._is_reachable = is_reachable
        self._rod_clearance = rod_clearance
        self._wrist_bend = wrist_bend
        self._flip_below = flip_below
        self._lowest_x = lowest_x

    @property
    def joint_speeds(self):
        return JointSpeeds(np.full(6, 1.0))

    @property
    def joint_limits(self):
        lowest = np.full(6, -math.inf)
        lowest[0] = self._lowest_x
        return JointConfig(lowest), JointConfig(np.full(6, math.inf))

    def get_rod_clearance(self, joint_config, rod_points):
        return self._rod_clearance(joint_config, rod_points)

    def get_joint_configs(self, hoop_pose, rod_points=None):
        try:
            return [self.choose_joint_config(hoop_pose, None)]
        except NoJointConfigError:
            return []

    def choose_joint_config(self, hoop_pose, joint_angles, rod_points=None):
        if not self._is_reachable(hoop_pose):
            raise NoJointConfigError("No joint configuration.")
        config = np.zeros(6)
        config[:3] = hoop_pose[:3, 3]
        config[WRIST_BEND_JOINT] = self._wrist_bend(hoop_pose)
        if self._flip_below is not None and hoop_pose[2, 3] < self._flip_below:
            config[3] = math.pi
        return JointConfig(config)


def planner_with_plate_at(angle):
    """Planner of rod A1 on a plate turning about ROTATION_CENTER."""
    motion = TableMotion(
        center_x=ROTATION_CENTER[0],
        center_y=ROTATION_CENTER[1],
        angular_velocity=ANGULAR_VELOCITY,
        t_ref=0.0,
        pose_ref=PlatePose(
            ROTATION_CENTER[0] + ROTATION_RADIUS * math.cos(angle),
            ROTATION_CENTER[1] + ROTATION_RADIUS * math.sin(angle),
            angle,
        ),
    )
    return RodPlanner(Puzzle.A1, motion, PLATE_HEIGHT)


def find_schedule(planner, kinematics, now=0.0):
    sync_pose = planner.update(now, 0)[0]
    joint_angles = JointConfig(np.r_[sync_pose[:3, 3], 0.0, 1.0, 0.0])
    return find_run_schedule(
        planner,
        kinematics,
        joint_angles,
        HoopTurn(),
        now=now,
        earliest_start=now + START_DELAY,
    )


def search(planner, kinematics, now=0.0):
    """Start time of the chosen run, None when there is none."""
    schedule = find_schedule(planner, kinematics, now)
    return None if schedule is None else schedule.start_time


def is_far_or_high(pose):
    return pose[0, 3] >= NEAR_X or pose[2, 3] >= LOW


def test_run_that_goes_through_starts_as_early_as_allowed():
    start_time = search(planner_with_plate_at(0.0), FakeKinematics(), now=3.0)

    assert start_time == pytest.approx(3.0 + START_DELAY)


def test_start_keeps_the_run_farthest_from_a_joint_limit():
    # The limit is on the hoop x, so the best run stays far from the robot.
    # Now the plate turns towards the robot, the run would pass x = 0.34.
    planner = planner_with_plate_at(math.pi / 2)
    lowest_x = 0.30

    start_time = search(planner, FakeKinematics(lowest_x=lowest_x))

    assert start_time is not None
    assert start_time > 5.0
    # At the start the plate is about as near as the table axis and turns
    # away from the robot.
    plate_x_at_start = planner.update(start_time, 0)[0][0, 3]
    plate_x_later = planner.update(start_time + 1.0, 0)[0][0, 3]
    assert plate_x_at_start > ROTATION_CENTER[0] - 0.01
    assert plate_x_later > plate_x_at_start


def test_equally_good_starts_give_the_earliest():
    start_time = search(planner_with_plate_at(math.pi / 2), FakeKinematics())

    assert start_time == pytest.approx(START_DELAY)


def test_start_waits_until_the_plate_turns_away_from_the_robot():
    # The plate starts nearest to the robot, low points are out of reach
    # there.
    planner = planner_with_plate_at(math.pi)

    start_time = search(planner, FakeKinematics(is_far_or_high))

    assert start_time is not None
    assert START_DELAY < start_time <= SEARCH_WINDOW
    plate_x_at_start = planner.update(start_time, 0)[0][0, 3]
    assert plate_x_at_start > NEAR_X - ROTATION_RADIUS


def test_low_points_never_reachable_give_no_start():
    kinematics = FakeKinematics(lambda pose: pose[2, 3] >= LOW)

    assert search(planner_with_plate_at(0.0), kinematics) is None


def test_no_start_once_the_sync_point_gets_out_of_reach():
    # The plate is just far enough now and turns towards the robot, so the
    # run fails and soon the hoop cannot wait at the sync point either.
    def is_far(pose):
        return pose[0, 3] >= NEAR_X

    planner = planner_with_plate_at(1.4)

    assert search(planner, FakeKinematics(is_far)) is None


def test_flip_of_the_joint_configuration_gives_no_start():
    kinematics = FakeKinematics(flip_below=LOW)

    assert search(planner_with_plate_at(0.0), kinematics) is None


def test_start_is_found_by_turning_the_handle_away_from_the_robot():
    # Low points are reachable only with the handle not toward the robot.
    def is_reachable(pose):
        return pose[2, 3] >= LOW or pose[0, 0] > -0.5

    start_time = search(
        planner_with_plate_at(0.0), FakeKinematics(is_reachable)
    )

    assert start_time == pytest.approx(START_DELAY)


def test_wrist_near_its_singularity_on_the_rod_gives_no_start():
    def wrist_bend(pose):
        return MIN_WRIST_BEND / 2 if pose[2, 3] < LOW else 1.0

    kinematics = FakeKinematics(wrist_bend=wrist_bend)

    assert search(planner_with_plate_at(0.0), kinematics) is None


def test_start_keeps_the_wrist_farthest_from_its_singularity():
    # The wrist is the straighter the nearer the plate is to the robot.
    def wrist_bend(pose):
        return MIN_WRIST_BEND + 0.05 + 2.0 * (pose[0, 3] - 0.33)

    planner = planner_with_plate_at(math.pi / 2)

    start_time = search(planner, FakeKinematics(wrist_bend=wrist_bend))

    assert start_time is not None
    assert start_time > 5.0


def test_schedule_goes_down_and_waits_at_the_bottom_in_time():
    planner = planner_with_plate_at(0.0)

    schedule = find_schedule(planner, FakeKinematics())

    phases = [step.phase for step in schedule.steps]
    last_index = planner.point_count - 1
    down = [s.index for s in schedule.steps if s.phase is RunPhase.DOWN]
    assert down == list(range(1, last_index + 1))
    assert phases.index(RunPhase.BOTTOM) == len(down)
    assert RunPhase.UP not in phases
    assert schedule.steps[0].sent_time == pytest.approx(schedule.start_time)
    for earlier, later in zip(schedule.steps, schedule.steps[1:], strict=False):
        assert earlier.sent_time < earlier.arrival_time <= later.sent_time


HOME = JointConfig(np.zeros(6))
# Fast enough that the rod passes far around the waiting hoop [rad/s].
FAST_ANGULAR_VELOCITY = 1.0


def rod_d_planner(
    angle=0.0,
    is_facing_inward=False,
    plate_radius=ROTATION_RADIUS,
    angular_velocity=ANGULAR_VELOCITY,
):
    """Planner of rod D, whose free end points along the plate x axis.

    The plate x axis faces away from ROTATION_CENTER, or toward it.
    """
    heading = angle + (math.pi if is_facing_inward else 0.0)
    motion = TableMotion(
        center_x=ROTATION_CENTER[0],
        center_y=ROTATION_CENTER[1],
        angular_velocity=angular_velocity,
        t_ref=0.0,
        pose_ref=PlatePose(
            ROTATION_CENTER[0] + plate_radius * math.cos(angle),
            ROTATION_CENTER[1] + plate_radius * math.sin(angle),
            heading,
        ),
    )
    return RodPlanner(Puzzle.D, motion, PLATE_HEIGHT)


TABLE_TURN_TIME = 2 * math.pi / ANGULAR_VELOCITY  # [s]


def find_all_waiting(planner, kinematics=None, turn_time=TABLE_TURN_TIME):
    return find_waiting_run_schedules(
        planner,
        kinematics or FakeKinematics(),
        HOME,
        now=0.0,
        earliest_start=0.0,
        turn_time=turn_time,
    )


def find_waiting(planner, kinematics=None, turn_time=TABLE_TURN_TIME):
    """Run chosen when the search ends at once, None without one."""
    return choose_waiting_start(
        find_all_waiting(planner, kinematics, turn_time), 0.0, turn_time
    )


def test_waiting_start_leaves_time_to_move_there_and_stand():
    waiting_start = find_waiting(rod_d_planner())

    lead_time = get_lead_time(
        get_move_time(
            HOME, waiting_start.joint_angles, FakeKinematics().joint_speeds
        )
    )
    earliest_start = lead_time + WAIT_MARGIN
    assert waiting_start.lead_time == pytest.approx(lead_time)
    assert (
        earliest_start
        <= waiting_start.schedule.start_time
        < earliest_start + WAITING_SEARCH_STEP
    )


def test_hoop_waits_at_the_sync_point_of_the_start():
    planner = rod_d_planner()

    waiting_start = find_waiting(planner)

    start_time = waiting_start.schedule.start_time
    np.testing.assert_allclose(
        waiting_start.hoop_pose,
        planner.get_hoop_pose(start_time, 0, waiting_start.hoop_turn),
    )
    assert waiting_start.schedule.steps[0].sent_time == pytest.approx(
        start_time
    )
    assert waiting_start.schedule.steps[0].index == 1


def test_waiting_start_is_found_when_the_sync_point_is_out_of_reach_now():
    # The sync point is reachable only on the far side of the table axis,
    # the plate starts on the near side and turns slowly.
    angular_velocity = 0.05

    def is_reachable(pose):
        distance = math.dist(pose[:2, 3], ROTATION_CENTER)
        return distance < 0.17 or pose[0, 3] >= ROTATION_CENTER[0]

    planner = rod_d_planner(math.pi, angular_velocity=angular_velocity)

    waiting_start = find_waiting(
        planner, FakeKinematics(is_reachable), get_turn_time(angular_velocity)
    )

    quarter_turn_time = math.pi / 2 / angular_velocity
    assert waiting_start.schedule.start_time > quarter_turn_time
    assert waiting_start.hoop_pose[0, 3] >= ROTATION_CENTER[0]


def test_waiting_start_where_the_rod_would_hit_the_hoop_is_not_used():
    # Facing inward the free end points across the table axis, so while
    # the hoop waits beyond it the turning rod sweeps through it.
    def planner(is_facing_inward):
        return rod_d_planner(
            is_facing_inward=is_facing_inward,
            plate_radius=0.1,
            angular_velocity=FAST_ANGULAR_VELOCITY,
        )

    turn_time = get_turn_time(FAST_ANGULAR_VELOCITY)
    assert find_all_waiting(planner(is_facing_inward=False), None, turn_time)
    assert (
        find_all_waiting(planner(is_facing_inward=True), None, turn_time) == ()
    )


def test_waiting_start_with_low_points_never_reachable_is_none():
    kinematics = FakeKinematics(lambda pose: pose[2, 3] >= LOW)

    assert find_all_waiting(rod_d_planner(), kinematics) == ()


def test_search_ends_at_the_first_start_with_a_good_run():
    # The fake joints are far from their limits, every run is good.
    waiting_starts = find_all_waiting(rod_d_planner())

    start_times = {w.schedule.start_time for w in waiting_starts}
    assert len(start_times) == 1
    assert (
        min(w.schedule.joint_margin for w in waiting_starts)
        >= GOOD_JOINT_MARGIN
    )


def test_search_goes_on_while_no_run_is_good():
    # The wrist is just bent enough, every run has a small joint margin.
    kinematics = FakeKinematics(wrist_bend=lambda pose: MIN_WRIST_BEND + 0.05)

    waiting_starts = find_all_waiting(rod_d_planner(), kinematics)

    start_times = [w.schedule.start_time for w in waiting_starts]
    assert len(set(start_times)) > 1
    assert np.all(np.diff(start_times) >= 0)


def test_no_waiting_start_is_chosen_when_every_start_is_too_near():
    waiting_starts = find_all_waiting(rod_d_planner())
    last_start = waiting_starts[-1].schedule.start_time

    assert choose_waiting_start(waiting_starts, last_start, math.inf) is None


def test_passed_waiting_start_is_moved_by_whole_turns():
    waiting_starts = find_all_waiting(rod_d_planner())
    last_start = waiting_starts[-1].schedule.start_time

    chosen = choose_waiting_start(waiting_starts, last_start, TABLE_TURN_TIME)

    assert chosen is not None
    original = next(
        w for w in waiting_starts if w.joint_angles is chosen.joint_angles
    )
    time_shift = chosen.schedule.start_time - original.schedule.start_time
    assert time_shift / TABLE_TURN_TIME == pytest.approx(
        round(time_shift / TABLE_TURN_TIME)
    )
    assert time_shift > 0.0
    assert chosen.schedule.start_time >= last_start + WAIT_MARGIN
    for shifted, step in zip(
        chosen.schedule.steps, original.schedule.steps, strict=True
    ):
        assert shifted.sent_time == pytest.approx(step.sent_time + time_shift)
        assert shifted.arrival_time == pytest.approx(
            step.arrival_time + time_shift
        )


def test_waiting_run_ends_at_the_bottom():
    waiting_start = find_waiting(rod_d_planner())

    phases = [step.phase for step in waiting_start.schedule.steps]
    assert RunPhase.UP not in phases
    assert phases[-1] is RunPhase.BOTTOM


def test_waiting_turn_is_found_among_the_handle_angles():
    # The sync point, farthest from the table axis, is reachable only with
    # the handle pointing up, more than a step from where it starts.
    def is_reachable(pose):
        is_sync_point = math.dist(pose[:2, 3], ROTATION_CENTER) > 0.17
        return not is_sync_point or pose[2, 0] > 0.8

    waiting_start = find_waiting(rod_d_planner(), FakeKinematics(is_reachable))

    assert (
        abs(waiting_start.hoop_turn.handle_angle) >= WAITING_HANDLE_ANGLE_STEP
    )
    assert waiting_start.hoop_pose[2, 0] > 0.8


def test_turn_time_is_a_full_turn_at_the_table_speed():
    assert get_turn_time(-0.25) == pytest.approx(2 * math.pi / 0.25)


def test_turn_time_of_a_standing_table_is_infinite():
    assert get_turn_time(0.0) == math.inf


def test_waiting_search_with_an_executor_finds_the_same_runs():
    planner = rod_d_planner()

    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        waiting_starts = find_waiting_run_schedules(
            planner,
            FakeKinematics(),
            HOME,
            now=0.0,
            earliest_start=0.0,
            turn_time=TABLE_TURN_TIME,
            executor=executor,
        )

    expected_starts = find_all_waiting(planner)
    assert expected_starts
    assert [w.schedule.start_time for w in waiting_starts] == pytest.approx(
        [w.schedule.start_time for w in expected_starts]
    )
    assert [w.schedule.joint_margin for w in waiting_starts] == pytest.approx(
        [w.schedule.joint_margin for w in expected_starts]
    )


def test_waiting_search_with_an_executor_and_nothing_in_reach_finds_no_run():
    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        waiting_starts = find_waiting_run_schedules(
            rod_d_planner(),
            FakeKinematics(lambda pose: False),
            HOME,
            now=0.0,
            earliest_start=0.0,
            turn_time=TABLE_TURN_TIME,
            executor=executor,
        )

    assert waiting_starts == ()


@pytest.mark.parametrize(
    "rod_clearance",
    [
        lambda joint_config, rod_points: -0.001,
        # The joints are the hoop position, see FakeKinematics, HOME is at
        # 0 m.
        lambda joint_config, rod_points: (
            -0.001 if joint_config[2] < PLATE_HEIGHT else 1.0
        ),
    ],
    ids=["everywhere", "move to the waiting pose"],
)
def test_waiting_search_without_clearance_from_the_rod_finds_no_run(
    rod_clearance,
):
    waiting_starts = find_all_waiting(
        rod_d_planner(), FakeKinematics(rod_clearance=rod_clearance)
    )

    assert waiting_starts == ()


def test_waiting_search_with_the_rod_at_the_robot_on_the_rod_finds_no_run():
    # The joints are the hoop position, see FakeKinematics. The hoop moves
    # from high above to the waiting pose above LOW, then goes down below it.
    high_above = JointConfig(np.array([0.4, 0.0, 1.0, 0.0, 0.0, 0.0]))
    kinematics = FakeKinematics(
        rod_clearance=lambda joint_config, rod_points: (
            -0.001 if joint_config[2] < LOW else 1.0
        )
    )

    waiting_starts = find_waiting_run_schedules(
        rod_d_planner(),
        kinematics,
        high_above,
        now=0.0,
        earliest_start=0.0,
        turn_time=TABLE_TURN_TIME,
    )

    assert waiting_starts == ()
    assert find_waiting_run_schedules(
        rod_d_planner(),
        FakeKinematics(),
        high_above,
        now=0.0,
        earliest_start=0.0,
        turn_time=TABLE_TURN_TIME,
    )


def test_waiting_search_stopped_after_the_first_start_ends_there():
    # The first start comes before the hoop could reach the waiting pose,
    # later ones have runs, see the test with an executor.
    waiting_starts = find_waiting_run_schedules(
        rod_d_planner(),
        FakeKinematics(),
        HOME,
        now=0.0,
        earliest_start=0.0,
        turn_time=TABLE_TURN_TIME,
        should_stop=lambda: True,
    )

    assert waiting_starts == ()


def test_waiting_search_tries_starts_for_one_turn():
    waiting_starts = find_waiting_run_schedules(
        rod_d_planner(),
        FakeKinematics(),
        HOME,
        now=0.0,
        earliest_start=5.0,
        turn_time=3.0,
    )

    start_times = [w.schedule.start_time for w in waiting_starts]
    assert min(start_times) >= 5.0
    assert max(start_times) <= 8.0


def faster_planner(planner, factor):
    motion = planner.table_motion
    return planner.with_table_motion(
        TableMotion(
            center_x=motion.center_x,
            center_y=motion.center_y,
            angular_velocity=factor * motion.angular_velocity,
            t_ref=motion.t_ref,
            pose_ref=motion.pose_ref,
        )
    )


def test_retimed_start_has_the_planned_plate_heading():
    planner = rod_d_planner()
    waiting_start = find_waiting(planner)
    refined = faster_planner(planner, 1.05)

    retimed = retime_waiting_start(
        waiting_start,
        planner,
        refined,
        FakeKinematics(),
        joint_angles=HOME,
        sent_time=0.0,
    )

    start_time = waiting_start.schedule.start_time
    new_start = retimed.schedule.start_time
    planned_heading = planner.table_motion.predict(start_time).heading
    new_heading = refined.table_motion.predict(new_start).heading
    assert math.remainder(
        new_heading - planned_heading, 2 * math.pi
    ) == pytest.approx(0.0, abs=1e-9)
    assert new_start != pytest.approx(start_time)
    np.testing.assert_allclose(
        retimed.hoop_pose,
        refined.get_hoop_pose(new_start, 0, retimed.hoop_turn),
    )
    time_shift = new_start - start_time
    assert retimed.schedule.steps[0].sent_time == pytest.approx(
        waiting_start.schedule.steps[0].sent_time + time_shift
    )


def test_retimed_start_too_soon_moves_by_a_turn():
    planner = rod_d_planner()
    waiting_start = find_waiting(planner)
    start_time = waiting_start.schedule.start_time

    retimed = retime_waiting_start(
        waiting_start,
        planner,
        planner,
        FakeKinematics(),
        joint_angles=HOME,
        sent_time=start_time,
    )

    assert retimed.schedule.start_time == pytest.approx(
        start_time + TABLE_TURN_TIME
    )


def test_retimed_start_of_a_standing_table_keeps_its_time():
    planner = rod_d_planner(angular_velocity=0.0)
    waiting_start = find_waiting(planner, turn_time=math.inf)

    retimed = retime_waiting_start(
        waiting_start,
        planner,
        planner,
        FakeKinematics(),
        joint_angles=HOME,
        sent_time=0.0,
    )

    assert retimed.schedule.start_time == pytest.approx(
        waiting_start.schedule.start_time
    )


def test_runs_below_the_minimal_joint_margin_are_left_out():
    # The wrist is bent just over its limit, every run has a small margin.
    kinematics = FakeKinematics(
        wrist_bend=lambda pose: MIN_WRIST_BEND + MIN_JOINT_MARGIN / 2
    )

    assert find_all_waiting(rod_d_planner(), kinematics) == ()


def test_heading_time_shift_finds_the_planned_heading():
    planned = rod_d_planner().table_motion
    faster = faster_planner(rod_d_planner(), 1.05).table_motion
    time = 20.0

    time_shift = get_heading_time_shift(planned, faster, time)

    assert math.remainder(
        faster.predict(time + time_shift).heading
        - planned.predict(time).heading,
        2 * math.pi,
    ) == pytest.approx(0.0, abs=1e-9)
    assert abs(time_shift) < TABLE_TURN_TIME / 2


def test_heading_time_shift_of_a_standing_table_is_zero():
    standing = rod_d_planner(angular_velocity=0.0).table_motion

    assert get_heading_time_shift(standing, standing, 5.0) == 0.0
