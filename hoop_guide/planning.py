"""Moves of the hoop to a target pose and the hoop path along the rod."""

import dataclasses
import functools
import math
from collections.abc import Iterator
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from hoop_guide import control
from hoop_guide.collision import CollisionCheck
from hoop_guide.estimation import TableMotion
from hoop_guide.hardware.interfaces import JointMotion
from hoop_guide.models.hoop_mount import FLANGE_TO_HOOP
from hoop_guide.models.hoop_mount import HoopMount
from hoop_guide.plate import plate_to_robot_directions
from hoop_guide.plate import plate_to_robot_points
from hoop_guide.rods import STOP_HEIGHT
from hoop_guide.rods import Puzzle
from hoop_guide.rods import rod_centerline
from hoop_guide.swept_collision import get_configuration_clearance
from hoop_guide.types import JointConfig
from hoop_guide.types import JointSpeeds
from hoop_guide.types import PlateDirections3D
from hoop_guide.types import PlatePoints3D
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

PATH_STEP = 0.015
"""Distance between neighbouring points of the hoop path [m].

Tangents are averaged over three neighbouring points, so this also sets how
long the hoop takes to turn in a bend of the rod: two steps.
"""

# Decided on 2026-12-01 from the start search of rod D at the lab table
# position, simulated offline: fewer steps spend less of the 28 s turn of
# the table on MOVE_OVERHEAD, and together with MARGIN_TURN_WINDOW the joint
# margin of the chosen run went from 0 to 4.5 and 8.5 deg in the two
# directions of the table. 1 cm tried in the lab on 2026-12-11: the handle
# turned by the whole window every step and both runs ended where no turn
# reached the next point.
ROD_PATH_STEPS: dict[Puzzle, float] = {Puzzle.D: 0.03}
"""Distance between neighbouring path points of the rods that differ from
PATH_STEP [m]."""

ROD_POINT_STEP = 0.005
"""Distance between neighbouring rod points the hoop and the wrist are
checked against, at most twice ROD_CLEARANCE, see is_clear_of_rod and
RodPlanner.get_rod_points [m]."""

SYNC_DISTANCE = 0.05
"""Distance of the synchronization point from the free end of the rod, along
the first segment of the rod [m]."""

# In the lab on 2026-12-11 the one step from the synchronization point to
# the free end of rod D took 2.3 s, 0.6 s less than simulated, and the hoop
# hit the rod.
SPLIT_APPROACH_PUZZLES = frozenset({Puzzle.D})
"""Rods whose way from the synchronization point to the free end has path
points between, at most path_step apart."""

MAX_JOINT_STEP = math.radians(45.0)
"""Largest change of one joint in one step. A larger one means the joint
configuration flips and the arm would swing with the hoop on the rod."""

HANDLE_ANGLE_STEP = math.radians(10.0)
"""Spacing of the handle angles tried when the previous one does not go
[rad]."""

# Decided on 2026-11-25: rod C at the lab table position went from no
# heading out of 8 with no tilt to 7 with tilts up to 10 deg in the start
# search, 20 deg added none. A tilt of 10 deg costs about 1.4 mm of the
# about 23 mm the rod has in the hoop.
MAX_TILT = math.radians(10.0)
"""Largest tilt of the hoop axis away from the rod [rad]."""

TILT_DIRECTION_STEP = math.radians(45.0)
"""Spacing of the directions the hoop axis may tilt to [rad]."""

MARGIN_TURN_WINDOW = math.radians(20.0)
"""How much more than the nearest turn that goes a turn may change and
still be chosen for its joint margin, see choose_hoop_turn [rad]."""

MARGIN_TURN_PUZZLES = frozenset({Puzzle.D})
"""Rods whose hoop turn is chosen for its joint margin within
MARGIN_TURN_WINDOW, the others take the nearest turn that goes."""

TILT_CHANGE_COST = math.radians(15.0)
"""How much a change of the tilt or its direction counts against keeping
it, in the order the turns are tried, as a turn of the handle by this angle
[rad]."""

WRIST_BEND_JOINT = 4
"""Index of the joint that bends the wrist, joint 5 of the CRS robots."""

# Seen in the lab on 2026-11-24 on rod B: joint 5 went from -65 to -20 deg,
# joints 4 and 6 turned 15 deg a step, then no handle angle went and on the
# way back joint 4 ran to the end of its range with the hoop on the rod.
MIN_WRIST_BEND = math.radians(10.0)
"""Smallest angle of the wrist bend joint from zero [rad].

At zero the axes of joints 4 and 6 line up, the wrist singularity. Near it
those two joints turn far for a small move of the hoop.
"""

ROLL_JOINTS = (3, 5)
"""Indices of joints 4 and 6, which turn the wrist and the flange about
their own axes."""

# Seen in the lab on 2026-12-01 on rod C: joint 6 was sent from 175 to 180
# deg, the step took 2.9 s instead of 0.55 s, after it the controller
# reported the joint near -180 deg, and the hoop turned a full turn on the
# rod. The cause in the controller is not known.
MAX_ROLL_ANGLE = math.radians(170.0)
"""Largest angle of joints 4 and 6 from zero, inside their ranges of about
180 deg [rad]."""

ARRIVAL_TOLERANCE = 0.02
"""Largest difference between the time a step is aimed at and the time the
robot arrives by the move time, see plan_step [s]."""

MAX_ARRIVAL_ESTIMATES = 8
"""Most estimates of the arrival of one step, see plan_step."""

# The longest step in the lab on 2026-12-11 took 3.5 s.
MAX_STEP_LEAD_TIME = 10.0
"""Longest time from sending a step to the robot arriving that plan_step
looks for [s]."""

_STEP_ROUNDING = 1e-9
"""Distances this much longer than a whole number of steps take no extra
step."""

_MIN_HANDLE_LENGTH = 1e-9
"""Below this the direction to the robot base is along the hoop axis."""


class NoJointConfigError(RuntimeError):
    """Raised when no joint configuration is left to reach a pose."""


@dataclasses.dataclass(frozen=True)
class HoopTurn:
    """How the hoop is turned from its pose on the rod.

    With no turn the hoop axis is the rod tangent and the handle points
    toward the robot base, see RodPlanner.

    Attributes:
        handle_angle: Turn about the rod, counterclockwise looking against
            the hoop z axis [rad].
        tilt: Tilt of the hoop axis away from the rod, 0 or MAX_TILT [rad].
        tilt_direction: Where the hoop z axis tilts to, from the handle
            counterclockwise looking against the hoop z axis [rad].
    """

    handle_angle: float = 0.0
    tilt: float = 0.0
    tilt_direction: float = 0.0


class Kinematics(Protocol):
    """Joint configurations and speeds of the robot."""

    @property
    def joint_speeds(self) -> JointSpeeds:
        """Speeds of the joints in a move [rad/s]."""

    @property
    def joint_limits(self) -> tuple[JointConfig, JointConfig]:
        """Lowest and highest angle of every joint [rad]."""

    def choose_joint_config(
        self,
        hoop_pose: Pose,
        joint_angles: JointConfig,
        rod_points: Points3D | None = None,
    ) -> JointConfig:
        """Returns the reaching configuration nearest to the joint angles.

        With rod_points only a configuration whose wrist keeps off the rod.

        Raises:
            NoJointConfigError: The pose is out of reach or only beyond the
                joint limits.
        """

    def get_joint_configs(
        self, hoop_pose: Pose, rod_points: Points3D | None = None
    ) -> list[JointConfig]:
        """Returns every reaching configuration, empty when there is none.

        With rod_points only those whose wrist keeps off the rod.
        """


class JointFlipError(RuntimeError):
    """Raised when a step changes a joint by more than MAX_JOINT_STEP."""


class WristSingularityError(NoJointConfigError):
    """Raised when the wrist bend joint is closer than MIN_WRIST_BEND to 0."""


def get_wrist_margin(joint_angles: JointConfig) -> float:
    """Returns how far the wrist bend is from being too straight [rad].

    The angle of the wrist bend joint from zero minus MIN_WRIST_BEND,
    negative when the wrist is too near its singularity.
    """
    return abs(float(joint_angles[WRIST_BEND_JOINT])) - MIN_WRIST_BEND


def get_joint_margin(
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


def get_step_margin(start: JointConfig, target: JointConfig) -> float:
    """Returns how much more a joint could turn in the step [rad].

    MAX_JOINT_STEP minus the largest change of a joint from start to target,
    negative when a joint turns by more.
    """
    return MAX_JOINT_STEP - float(np.max(np.abs(target - start)))


def check_wrist_bend(joint_angles: JointConfig) -> None:
    """Checks that the wrist is not near its singularity.

    Raises:
        WristSingularityError: The wrist bend joint is closer than
            MIN_WRIST_BEND to zero.
    """
    if get_wrist_margin(joint_angles) < 0.0:
        bend = math.degrees(float(joint_angles[WRIST_BEND_JOINT]))
        raise WristSingularityError(
            f"Joint {WRIST_BEND_JOINT + 1} would be at {bend:.0f} deg, too"
            " near the wrist singularity."
        )


def check_joint_step(start: JointConfig, target: JointConfig) -> None:
    """Checks that no joint changes by more than MAX_JOINT_STEP.

    Args:
        start: Joint angles before the step [rad].
        target: Joint angles after the step [rad].

    Raises:
        JointFlipError: A joint changes by more, the message names it.
    """
    changes = np.abs(target - start)
    joint_index = int(np.argmax(changes))
    if float(changes[joint_index]) > MAX_JOINT_STEP:
        raise JointFlipError(
            f"Joint {joint_index + 1} would turn by"
            f" {math.degrees(float(changes[joint_index])):.0f} deg in one"
            " step."
        )


class Planning:
    """Chooses the joint configuration for a hoop pose and moves there.

    Args:
        robot: Robot to move.
    """

    def __init__(self, robot: JointMotion) -> None:
        self.robot: JointMotion = robot
        self.hoop_mount: HoopMount = HoopMount(FLANGE_TO_HOOP)
        self.collision_check: CollisionCheck = CollisionCheck(robot)

    def move_to_ik(self, hoop_pose: Pose) -> None:
        """Starts a move that puts the hoop into the pose.

        Of the joint configurations within the joint limits that keep the
        robot and the hoop above the table (CollisionCheck), the one with the
        smallest mean absolute change of the joint angles is used. Returns at
        once, before the robot arrives.

        Args:
            hoop_pose: Target pose of the hoop in the robot frame.

        Raises:
            NoJointConfigError: The pose is out of reach, or only beyond the
                joint limits or below the table. Nothing is sent to the
                robot.
        """
        picked_config = self.choose_joint_config(
            hoop_pose, self.robot.get_joint_angles()
        )

        # 5. move robot to new configurations
        self.robot.set_joint_angles(picked_config)

    def move_to_joint_config(self, joint_config: JointConfig) -> None:
        """Starts a move to the joint angles and returns at once.

        For a configuration chosen before by choose_joint_config or
        get_joint_configs, so the move ends in the branch that was planned.

        Raises:
            ValueError: The joint angles are outside the limits of the robot,
                nothing is sent.
        """
        self.robot.set_joint_angles(joint_config)

    @property
    def joint_speeds(self) -> JointSpeeds:
        """Speeds of the joints in a move [rad/s]."""
        return self.robot.joint_speeds

    @property
    def joint_limits(self) -> tuple[JointConfig, JointConfig]:
        """Lowest and highest angle of every joint [rad].

        Those of the robot, joints 4 and 6 at most MAX_ROLL_ANGLE from zero.
        """
        lowest, highest = self.robot.joint_limits
        lowest, highest = lowest.copy(), highest.copy()
        for joint_index in ROLL_JOINTS:
            lowest[joint_index] = max(lowest[joint_index], -MAX_ROLL_ANGLE)
            highest[joint_index] = min(highest[joint_index], MAX_ROLL_ANGLE)
        return JointConfig(lowest), JointConfig(highest)

    def get_joint_angles(self) -> JointConfig:
        """Returns the joint angles measured by the controller."""
        return self.robot.get_joint_angles()

    def choose_joint_config(
        self,
        hoop_pose: Pose,
        joint_angles: JointConfig,
        rod_points: Points3D | None = None,
    ) -> JointConfig:
        """Returns the reaching configuration nearest to the joint angles.

        Of get_joint_configs, the one with the smallest mean absolute change
        from joint_angles.

        Args:
            hoop_pose: Target pose of the hoop in the robot frame.
            joint_angles: Joint angles the move starts from [rad].
            rod_points: Rod points the wrist must keep off, see
                get_joint_configs, None to not check the rod.

        Raises:
            NoJointConfigError: The pose is out of reach, or only beyond the
                joint limits, below the table or with the wrist at the rod.
        """
        possible_configs = self.get_joint_configs(hoop_pose, rod_points)
        if not possible_configs:
            raise NoJointConfigError(
                "No joint configuration reaches the hoop pose."
            )
        return min(
            possible_configs,
            key=lambda config: float(np.mean(np.abs(config - joint_angles))),
        )

    def get_joint_configs(
        self, hoop_pose: Pose, rod_points: Points3D | None = None
    ) -> list[JointConfig]:
        """Returns every configuration that reaches the hoop pose.

        Those of the inverse kinematics within the joint limits of the robot,
        joints 4 and 6 at most MAX_ROLL_ANGLE from zero, that keep the robot
        and the hoop above the table and the wrist off the rod
        (CollisionCheck), empty when there is none.

        Args:
            hoop_pose: Target pose of the hoop in the robot frame.
            rod_points: Points of the rod centerline the wrist must keep off,
                shape (N, 3) in the robot frame [m], None to not check the
                rod.
        """
        flange_pose = self.hoop_mount.to_flange_pose(hoop_pose)
        return [
            config
            for config in self.robot.get_ik_options(flange_pose)
            if self.robot.is_in_limits(config)
            and np.all(np.abs(config[list(ROLL_JOINTS)]) <= MAX_ROLL_ANGLE)
            and self.collision_check.is_free(config, hoop_pose)
            and (
                rod_points is None
                or self.collision_check.is_wrist_clear_of_rod(
                    config, rod_points
                )
            )
        ]

    def get_hoop_pose(self) -> Pose:
        """Returns the hoop pose computed from the measured joint angles."""
        return self.hoop_mount.to_hoop_pose(self.robot.get_fk_pos())

    def get_rod_clearance(
        self, joint_config: JointConfig, rod_points: Points3D
    ) -> float:
        """Returns how far the rod is from the wrist, flange and hoop [m].

        Negative when the rod is inside, see get_configuration_clearance.

        Args:
            joint_config: Joint angles of the robot [rad].
            rod_points: Points of the rod centerline, shape (N, 3) in the
                robot frame [m].
        """
        return get_configuration_clearance(
            self.robot.get_link_points(joint_config),
            self.hoop_mount.to_hoop_pose(self.robot.get_fk(joint_config)),
            rod_points,
        )

    def is_in_motion(self) -> bool:
        """Returns True while the robot is still moving."""
        return self.robot.is_in_motion()


class RodPlanner:
    """Hoop path along a rod of the rotating plate.

    The path is computed once in the plate frame: the synchronization point,
    for SPLIT_APPROACH_PUZZLES evenly spaced points from it to the free end,
    then points every path_step from the free end down to STOP_HEIGHT, with
    tangents averaged over three neighbouring points. An update moves the
    path with the predicted plate pose. The planner keeps no state between
    updates.

    In a hoop pose the z axis is the tangent of the rod, pointing toward the
    plate. The x axis points along the handle, as close to the robot base as
    the z axis allows: the level direction from the hoop center to the robot
    z axis with its part along the z axis removed. For rod D the handle
    points along the plate y axis, avoiding the undefined base direction
    at the horizontal free tip.

    Args:
        puzzle: Rod to go through.
        table_motion: Measured motion of the table.
        plate_height: Height of the plate top surface above the robot base
            [m].

    Attributes:
        path_step: Distance between neighbouring path points, PATH_STEP or
            the one in ROD_PATH_STEPS [m].
        free_end_index: Path point at the free end of the rod.
        turn_window: How much more than the nearest turn that goes a turn
            chosen for its joint margin may change, MARGIN_TURN_WINDOW for
            MARGIN_TURN_PUZZLES, else 0, see choose_hoop_turn [rad].

    Raises:
        ValueError: plate_height is not finite.
        NotImplementedError: The rod of the puzzle has no model.
    """

    def __init__(
        self, puzzle: Puzzle, table_motion: TableMotion, plate_height: float
    ) -> None:
        if not math.isfinite(plate_height):
            raise ValueError("Plate height must be finite.")
        self._table_motion = table_motion
        self._plate_height = plate_height
        self._puzzle = puzzle
        self.path_step: float = ROD_PATH_STEPS.get(puzzle, PATH_STEP)
        self.turn_window: float = (
            MARGIN_TURN_WINDOW if puzzle in MARGIN_TURN_PUZZLES else 0.0
        )
        self._rod_points = PlatePoints3D(
            rod_centerline(puzzle, ROD_POINT_STEP)[0]
        )
        rod_points, rod_tangents = rod_centerline(puzzle, self.path_step)
        points, tangents = _cut_at_stop_height(
            rod_points, _average_neighbours(rod_tangents)
        )
        approach_count = (
            math.ceil(SYNC_DISTANCE / self.path_step - _STEP_ROUNDING)
            if puzzle in SPLIT_APPROACH_PUZZLES
            else 1
        )
        # From the synchronization point to just before the free end.
        approach_distances = np.linspace(
            SYNC_DISTANCE, 0.0, approach_count, endpoint=False
        )
        approach_points = points[0] - np.outer(approach_distances, tangents[0])
        self.free_end_index: int = approach_count
        self._points = PlatePoints3D(np.vstack([approach_points, points]))
        self._tangents = PlateDirections3D(
            np.vstack([np.tile(tangents[0], (approach_count, 1)), tangents])
        )

    @property
    def table_motion(self) -> TableMotion:
        """Motion of the table the path moves with."""
        return self._table_motion

    def with_table_motion(self, table_motion: TableMotion) -> "RodPlanner":
        """Returns the same path moving with another table motion."""
        return RodPlanner(self._puzzle, table_motion, self._plate_height)

    @property
    def point_count(self) -> int:
        """Number of path points, the synchronization point included."""
        return len(self._points)

    def update(self, target_time: float, start_index: int) -> tuple[Pose, ...]:
        """Returns the hoop poses from a path point on, for a moment.

        Args:
            target_time: time.monotonic at which the poses hold [s].
            start_index: First path point not passed yet, 0 is the
                synchronization point.

        Returns:
            Poses of the hoop in the robot frame, from start_index to the end
            of the path.

        Raises:
            ValueError: start_index is not a point of the path, or the hoop
                axis in a point is level and points at the robot z axis, so
                the handle cannot point toward the robot base.
        """
        return self._get_hoop_poses(target_time, start_index, self.point_count)

    def get_rod_points(self, target_time: float) -> Points3D:
        """Returns the points of the rod centerline, for a moment.

        From the free end down to the plate, at most ROD_POINT_STEP apart, in
        the robot frame [m].

        Args:
            target_time: time.monotonic at which the points hold [s].
        """
        return plate_to_robot_points(
            self._rod_points,
            self._table_motion.predict(target_time),
            self._plate_height,
        )

    def get_hoop_pose(
        self, target_time: float, index: int, hoop_turn: HoopTurn | None = None
    ) -> Pose:
        """Returns the hoop pose of one path point, for a moment.

        With no hoop_turn the same as update(target_time, index)[0], without
        computing the rest of the path.

        Args:
            target_time: time.monotonic at which the pose holds [s].
            index: Path point, 0 is the synchronization point.
            hoop_turn: How the hoop is turned from its pose on the rod, the
                hoop center stays on the rod.

        Raises:
            ValueError: As update.
        """
        hoop_pose = self._get_hoop_poses(target_time, index, index + 1)[0]
        if hoop_turn is None:
            return hoop_pose
        return turn_hoop(hoop_pose, hoop_turn)

    def _get_hoop_poses(
        self, target_time: float, start_index: int, stop_index: int
    ) -> tuple[Pose, ...]:
        """Returns the hoop poses of the points start_index to stop_index - 1.

        See update.
        """
        if not 0 <= start_index < self.point_count:
            raise ValueError(
                f"Start index must be between 0 and {self.point_count - 1},"
                f" got {start_index}."
            )
        plate = self._table_motion.predict(target_time)
        points = plate_to_robot_points(
            PlatePoints3D(self._points[start_index:stop_index]),
            plate,
            self._plate_height,
        )
        tangents = plate_to_robot_directions(
            PlateDirections3D(self._tangents[start_index:stop_index]), plate
        )
        hoop_poses = []
        plate_y = (
            np.array([-math.sin(plate.heading), math.cos(plate.heading), 0.0])
            if self._puzzle is Puzzle.D
            else None
        )
        for offset, (point, tangent) in enumerate(
            zip(points, tangents, strict=True)
        ):
            handle = (
                plate_y
                if plate_y is not None
                else _handle_toward_base(point, tangent)
            )
            if handle is None:
                raise ValueError(
                    "Handle cannot point toward the robot base at path point"
                    f" {start_index + offset}."
                )
            hoop_pose = np.eye(4)
            hoop_pose[:3, 0] = handle
            hoop_pose[:3, 1] = np.cross(tangent, handle)
            hoop_pose[:3, 2] = tangent
            hoop_pose[:3, 3] = point
            hoop_poses.append(Pose(hoop_pose))
        return tuple(hoop_poses)


def turn_hoop(hoop_pose: Pose, hoop_turn: HoopTurn) -> Pose:
    """Returns the hoop pose turned about the hoop center.

    The handle is turned about the hoop z axis first, then the hoop is
    tilted toward tilt_direction, measured from the turned handle.
    """
    rotation = hoop_pose[:3, :3] @ _rotation_about_z(hoop_turn.handle_angle)
    if hoop_turn.tilt:
        tilt_axis = rotation @ np.array(
            [
                -math.sin(hoop_turn.tilt_direction),
                math.cos(hoop_turn.tilt_direction),
                0.0,
            ]
        )
        rotation = _rotation_about(tilt_axis, hoop_turn.tilt) @ rotation
    turned_pose = hoop_pose.copy()
    turned_pose[:3, :3] = rotation
    return Pose(turned_pose)


@dataclasses.dataclass(frozen=True, eq=False)
class StepPlan:
    """One step of the hoop to a path point, planned for its arrival.

    Attributes:
        arrival_time: time.monotonic when the robot arrives [s].
        hoop_turn: How the hoop is turned in the step, see HoopTurn.
        hoop_pose: Pose of the hoop to send, in the robot frame.
        joint_angles: Joint angles the robot reaches the pose with [rad].
    """

    arrival_time: float
    hoop_turn: HoopTurn
    hoop_pose: Pose
    joint_angles: JointConfig


def plan_step(  # noqa: PLR0913
    planner: RodPlanner,
    kinematics: Kinematics,
    index: int,
    sent_time: float,
    joint_angles: JointConfig,
    *,
    hoop_turn: HoopTurn,
    can_flip: bool = False,
) -> StepPlan:
    """Plans a step to a path point, sent now and aimed at the arrival.

    How long the move takes depends on where it goes, and where it goes on
    when it arrives. The lateness of an aim is how much later than it the
    robot arrives by the move time to the target there, see
    control.get_lead_time. At MOVE_OVERHEAD after sending it is at least 0.
    The aims step forward until the robot would be early, then regula falsi
    between the latest aim it is late for and the earliest it is early for,
    see _next_aim_time. The first aim whose lateness is within
    ARRIVAL_TOLERANCE is taken, after MAX_ARRIVAL_ESTIMATES the one closest
    to it. Short steps take two estimates.

    Repeating the arrival of the target as the next aim was not enough: when
    the rod turns toward the hoop, the target gets nearer as the aim gets
    later, and the aims jumped from one side of the arrival to the other. In
    the lab on 2026-12-11 the first step of rod D was aimed at 2.85 s and
    took 2.27 s, and the hoop hit the rod.

    Args:
        planner: Path of the hoop.
        kinematics: Joint configurations and speeds of the robot.
        index: Path point to move to.
        sent_time: time.monotonic when the step is sent [s].
        joint_angles: Joint angles before the step [rad].
        hoop_turn: How the hoop was turned in the previous step.
        can_flip: True when a joint may change by more than MAX_JOINT_STEP,
            for the move from home to the path.

    Raises:
        NoJointConfigError: No hoop turn reaches the point, or no aim within
            MAX_STEP_LEAD_TIME and MAX_ARRIVAL_ESTIMATES has the robot
            arrive in time.
        ValueError: The planner cannot give a pose for the point.
    """

    def estimate(aim_time: float) -> _ArrivalEstimate:
        chosen_turn, target_angles = choose_hoop_turn(
            planner,
            kinematics,
            index,
            aim_time,
            joint_angles,
            previous_turn=hoop_turn,
            can_flip=can_flip,
        )
        move_time = control.get_move_time(
            joint_angles, target_angles, kinematics.joint_speeds
        )
        return _ArrivalEstimate(
            aim_time=aim_time,
            lateness=sent_time + control.get_lead_time(move_time) - aim_time,
            hoop_turn=chosen_turn,
            joint_angles=target_angles,
        )

    estimates = [estimate(sent_time + control.MOVE_OVERHEAD)]
    while (
        abs(estimates[-1].lateness) >= ARRIVAL_TOLERANCE
        and len(estimates) < MAX_ARRIVAL_ESTIMATES
    ):
        aim_time = _next_aim_time(estimates)
        if aim_time - sent_time > MAX_STEP_LEAD_TIME:
            break
        estimates.append(estimate(aim_time))
    best = min(estimates, key=lambda estimate: abs(estimate.lateness))
    if best.lateness >= ARRIVAL_TOLERANCE and all(
        estimate.lateness > 0.0 for estimate in estimates
    ):
        raise NoJointConfigError(
            f"The robot does not catch path point {index} within"
            f" {MAX_STEP_LEAD_TIME:.0f} s or {MAX_ARRIVAL_ESTIMATES}"
            " estimates of the arrival."
        )
    return StepPlan(
        arrival_time=best.aim_time,
        hoop_turn=best.hoop_turn,
        hoop_pose=planner.get_hoop_pose(best.aim_time, index, best.hoop_turn),
        joint_angles=best.joint_angles,
    )


@dataclasses.dataclass(frozen=True)
class _ArrivalEstimate:
    """The target of a step for one aim, see plan_step.

    Attributes:
        aim_time: time.monotonic the target is taken at [s].
        lateness: How much later than aim_time the robot arrives there [s].
        hoop_turn: How the hoop is turned at the target.
        joint_angles: Joint angles of the target [rad].
    """

    aim_time: float
    lateness: float
    hoop_turn: HoopTurn
    joint_angles: JointConfig


def _next_aim_time(estimates: list[_ArrivalEstimate]) -> float:
    """Returns the next aim of plan_step [s].

    Regula falsi between the latest aim the robot is late for and the
    earliest it is early for, once there is one. Before that the aim goes
    to where the line through the last two estimates reaches zero lateness,
    or, after the first one or when the lateness did not fall, steps by the
    lateness.
    """
    late = max(
        (estimate for estimate in estimates if estimate.lateness > 0.0),
        key=lambda estimate: estimate.aim_time,
    )
    early_estimates = [
        estimate for estimate in estimates if estimate.lateness <= 0.0
    ]
    if early_estimates:
        early = min(early_estimates, key=lambda estimate: estimate.aim_time)
        return late.aim_time + late.lateness * (
            early.aim_time - late.aim_time
        ) / (late.lateness - early.lateness)
    lateness_fall = (
        estimates[-2].lateness - late.lateness if len(estimates) > 1 else 0.0
    )
    if lateness_fall <= 0.0:
        return late.aim_time + late.lateness
    previous = estimates[-2]
    return (
        late.aim_time
        + late.lateness * (late.aim_time - previous.aim_time) / lateness_fall
    )


def plan_simulated_step(  # noqa: PLR0913
    planner: RodPlanner,
    kinematics: Kinematics,
    index: int,
    arrival_time: float,
    joint_angles: JointConfig,
    *,
    hoop_turn: HoopTurn,
) -> StepPlan:
    """Plans a step of a simulated run, with its hoop turn and arrival.

    Nothing is estimated, so a real step goes where the simulated one went.
    In the lab on 2026-12-11 the first step of rod D took 1.7 or 2.5 s by
    plan_step from about the same joint angles: joint 2 could only just
    follow the turning rod, so the estimates of the arrival agreed at many
    times and the real run arrived 0.8 s before the simulated one.

    Args:
        planner: Path of the hoop.
        kinematics: Joint configurations of the robot.
        index: Path point to move to.
        arrival_time: time.monotonic when the robot arrives, the simulated
            one plus how late the step is sent [s].
        joint_angles: Joint angles before the step [rad].
        hoop_turn: How the hoop is turned in the simulated step.

    Raises:
        NoJointConfigError: The hoop turn does not reach the point, or a
            joint would change by more than MAX_JOINT_STEP.
        ValueError: The planner cannot give a pose for the point.
    """
    hoop_pose = planner.get_hoop_pose(arrival_time, index)
    try:
        target_angles = _reach_turned_pose(
            kinematics,
            hoop_pose,
            planner.get_rod_points(arrival_time),
            hoop_turn,
            joint_angles,
            can_flip=False,
        )
    except JointFlipError as error:
        raise NoJointConfigError(
            f"The simulated hoop turn does not reach path point {index}:"
            f" {error}"
        ) from error
    return StepPlan(
        arrival_time=arrival_time,
        hoop_turn=hoop_turn,
        hoop_pose=planner.get_hoop_pose(arrival_time, index, hoop_turn),
        joint_angles=target_angles,
    )


def choose_hoop_turn(  # noqa: PLR0913
    planner: RodPlanner,
    kinematics: Kinematics,
    index: int,
    time: float,
    joint_angles: JointConfig,
    *,
    previous_turn: HoopTurn,
    can_flip: bool = False,
) -> tuple[HoopTurn, JointConfig]:
    """Returns the hoop turn that goes, near the previous one.

    The previous turn is tried first. Then the handle angles HANDLE_ANGLE_STEP
    apart on both sides, the tilts of 0 and MAX_TILT and the tilt directions
    TILT_DIRECTION_STEP apart, ordered by how far they are from the previous
    turn, the change: the change of the handle angle plus the change of the
    tilt, plus TILT_CHANGE_COST when the tilt or its direction changes. A
    turn goes when a joint configuration within the limits and above the
    table reaches the pose, the wrist is not near its singularity
    (MIN_WRIST_BEND) and no joint changes by more than MAX_JOINT_STEP from
    joint_angles.

    The nearest turn that goes is taken, unless the planner has a
    turn_window. Then of the turns that go and change at most turn_window
    more than it, the one with the largest joint margin (get_joint_margin)
    and step margin (get_step_margin), the smaller of the two, is taken, of
    equal margins the one that changes less. In the lab on 2026-12-01 a
    run of rod D planned with a step of joint 4 of 42 deg needed 112 deg a
    step later. Taking the
    nearest turn kept the hoop turned until a joint got to its limit, the
    runs of rod D had no joint margin left. A penalty on the change of 0.05
    or 0.1 rad of margin per rad of change gave less margin in the offline
    start search of 2026-12-01. The move from home (can_flip) takes the
    nearest turn.

    Args:
        planner: Path of the hoop.
        kinematics: Joint configurations of the robot.
        index: Path point.
        time: time.monotonic of the pose [s].
        joint_angles: Joint angles the robot moves from [rad].
        previous_turn: How the hoop was turned in the previous step.
        can_flip: True when the joints may change by more than
            MAX_JOINT_STEP.

    Returns:
        The hoop turn and the joint angles for it [rad].

    Raises:
        NoJointConfigError: No hoop turn goes, the message gives the reason
            of the last one tried.
        ValueError: The planner cannot give a pose for the point.
    """
    hoop_pose = planner.get_hoop_pose(time, index)
    rod_points = planner.get_rod_points(time)
    turn_window = 0.0 if can_flip else planner.turn_window
    joint_limits = kinematics.joint_limits
    last_error: Exception | None = None
    nearest_change: float | None = None
    best: tuple[float, HoopTurn, JointConfig] | None = None
    for change, hoop_turn in _nearest_turns_first(previous_turn):
        if nearest_change is not None and change > nearest_change + turn_window:
            break
        try:
            target_angles = _reach_turned_pose(
                kinematics,
                hoop_pose,
                rod_points,
                hoop_turn,
                joint_angles,
                can_flip=can_flip,
            )
        except (NoJointConfigError, JointFlipError) as error:
            last_error = error
            continue
        if turn_window == 0.0:
            return hoop_turn, target_angles
        if nearest_change is None:
            nearest_change = change
        margin = min(
            get_joint_margin(target_angles, joint_limits),
            get_step_margin(joint_angles, target_angles),
        )
        if best is None or margin > best[0]:
            best = (margin, hoop_turn, target_angles)
    if best is None:
        raise NoJointConfigError(
            f"No hoop turn reaches path point {index}: {last_error}"
        )
    return best[1], best[2]


def _reach_turned_pose(  # noqa: PLR0913
    kinematics: Kinematics,
    hoop_pose: Pose,
    rod_points: Points3D,
    hoop_turn: HoopTurn,
    joint_angles: JointConfig,
    *,
    can_flip: bool,
) -> JointConfig:
    """Returns the joint angles that reach the hoop pose with the turn.

    Raises:
        NoJointConfigError: No joint configuration reaches the turned pose,
            or the wrist would be near its singularity.
        JointFlipError: A joint would change by more than MAX_JOINT_STEP and
            can_flip is False.
    """
    target_angles = kinematics.choose_joint_config(
        turn_hoop(hoop_pose, hoop_turn), joint_angles, rod_points
    )
    check_wrist_bend(target_angles)
    if not can_flip:
        check_joint_step(joint_angles, target_angles)
    return target_angles


def _nearest_turns_first(
    previous_turn: HoopTurn,
) -> Iterator[tuple[float, HoopTurn]]:
    """Yields all hoop turns, nearest to previous_turn first.

    Each with its change from previous_turn, see choose_hoop_turn [rad].
    """
    is_tilted = previous_turn.tilt > 0.0
    for change, handle_steps, tilt, direction_steps in _turn_changes(is_tilted):
        tilt_direction = (
            previous_turn.tilt_direction if is_tilted else 0.0
        ) + direction_steps * TILT_DIRECTION_STEP
        yield (
            change,
            HoopTurn(
                handle_angle=math.remainder(
                    previous_turn.handle_angle
                    + handle_steps * HANDLE_ANGLE_STEP,
                    2 * math.pi,
                ),
                tilt=tilt,
                tilt_direction=math.remainder(tilt_direction, 2 * math.pi)
                if tilt
                else 0.0,
            ),
        )


@functools.cache
def _turn_changes(
    is_tilted: bool,
) -> tuple[tuple[float, int, float, int], ...]:
    """Returns the changes from a turn, the nearest first.

    Each change is its size described in choose_hoop_turn [rad], the number
    of HANDLE_ANGLE_STEP to add to the handle angle, the new tilt and the
    number of TILT_DIRECTION_STEP to add to the tilt direction.
    """
    half_turn_steps = round(math.pi / HANDLE_ANGLE_STEP)
    handle_steps = range(-half_turn_steps + 1, half_turn_steps + 1)
    direction_count = round(2 * math.pi / TILT_DIRECTION_STEP)
    previous_tilt = MAX_TILT if is_tilted else 0.0
    tilts = [(0.0, 0)] + [
        (MAX_TILT, direction_steps)
        for direction_steps in range(direction_count)
    ]
    changes = []
    for tilt, direction_steps in tilts:
        is_same_tilt = tilt == previous_tilt and (
            tilt == 0.0 or direction_steps == 0
        )
        tilt_cost = (
            0.0
            if is_same_tilt
            else abs(tilt - previous_tilt) + TILT_CHANGE_COST
        )
        for steps in handle_steps:
            cost = abs(steps) * HANDLE_ANGLE_STEP + tilt_cost
            changes.append((cost, steps, tilt, direction_steps))
    changes.sort(key=lambda change: change[0])
    return tuple(changes)


def _rotation_about_z(angle: float) -> NDArray[np.float64]:
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )


def _rotation_about(
    axis: NDArray[np.float64], angle: float
) -> NDArray[np.float64]:
    """Returns the rotation by angle about the unit axis (Rodrigues)."""
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    rotation: NDArray[np.float64] = (
        np.eye(3)
        + math.sin(angle) * cross
        + (1.0 - math.cos(angle)) * cross @ cross
    )
    return rotation


def _average_neighbours(tangents: PlateDirections3D) -> PlateDirections3D:
    """Averages every tangent with its neighbours, ends with one neighbour."""
    sums = tangents.copy()
    sums[1:] += tangents[:-1]
    sums[:-1] += tangents[1:]
    return PlateDirections3D(sums / np.linalg.norm(sums, axis=1, keepdims=True))


def _cut_at_stop_height(
    points: PlatePoints3D, tangents: PlateDirections3D
) -> tuple[PlatePoints3D, PlateDirections3D]:
    """Ends the path where it first gets down to STOP_HEIGHT above the plate.

    The last point lies exactly at STOP_HEIGHT, between the last point above
    it and the next one, with the tangent of the point above. Every rod
    model starts above STOP_HEIGHT and ends on the plate.
    """
    first_down = int(np.flatnonzero(points[:, 2] <= STOP_HEIGHT)[0])
    above_point, down_point = points[first_down - 1], points[first_down]
    fraction = (above_point[2] - STOP_HEIGHT) / (above_point[2] - down_point[2])
    stop_point = above_point + fraction * (down_point - above_point)
    return (
        PlatePoints3D(np.vstack([points[:first_down], stop_point])),
        PlateDirections3D(
            np.vstack([tangents[:first_down], tangents[first_down - 1]])
        ),
    )


def _handle_toward_base(
    point: NDArray[np.float64], tangent: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Returns the unit handle direction perpendicular to the unit tangent.

    None when the level direction to the robot z axis lies along the tangent
    or the point is on the robot z axis.
    """
    from_hoop_center_toward_base = np.array([-point[0], -point[1], 0.0])
    handle = (
        from_hoop_center_toward_base
        - float(from_hoop_center_toward_base @ tangent) * tangent
    )
    length = float(np.linalg.norm(handle))
    if length < _MIN_HANDLE_LENGTH:
        return None
    return handle / length
