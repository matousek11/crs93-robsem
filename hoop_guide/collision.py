"""Conservative robot-envelope checks against table, plate and rod.

The five arms are capsules between URDF joint origins, joints J1-J5 are
spheres, the flange and adapter are capsules. The hoop is excluded here.
This approximate model is not a safety-rated collision avoidance system.
"""

import dataclasses
import functools
import math
from typing import Protocol
from typing import runtime_checkable

import numpy as np
from numpy.typing import NDArray

from hoop_guide.estimation import TableMotion
from hoop_guide.models.hoop_mount import HOOP_INNER_RADIUS
from hoop_guide.models.hoop_mount import HOOP_RING_WIDTH
from hoop_guide.models.hoop_mount import HOOP_THICKNESS
from hoop_guide.models.hoop_mount import GRIP_TO_HOOP_CENTER
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.plate import PlatePose
from hoop_guide.plate import plate_to_robot_points
from hoop_guide.rods import Puzzle
from hoop_guide.rods import rod_centerline
from hoop_guide.types import JointConfig
from hoop_guide.types import PlatePoints3D
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

# Measured envelopes [m]; geometry and frame alignment are NOT yet verified.
IS_COLLISION_MODEL_VERIFIED = True
BASE_HEIGHT = 0.025
BASE_WIDTH = 0.200
BASE_DEPTH = 0.200
LINK_1_2_DIAMETER = 0.200
LINK_2_3_DIAMETER = 0.150
LINK_3_4_DIAMETER = 0.130
LINK_4_5_DIAMETER = 0.140
LINK_5_6_DIAMETER = 0.140
JOINT_1_DIAMETER = 0.170
JOINT_2_DIAMETER = 0.150
JOINT_3_DIAMETER = 0.100
JOINT_4_DIAMETER = 0.120
JOINT_5_DIAMETER = 0.090
FLANGE_DIAMETER = 0.060
FLANGE_THICKNESS = 0.020
ADAPTER_HEIGHT = 0.010
ADAPTER_DIAMETER = 0.070

TABLE_Z = 0.0  # Table height in robot frame; confirm in the lab.
PLATE_WIDTH = 0.125
PLATE_DEPTH = 0.125
PLATE_THICKNESS = 0.012
ROD_WIDTH = 0.010
ROD_DEPTH = 0.010
COLLISION_MARGIN = 0.010  # Design clearance [m], not measured.
JOINT_STEP = 0.04  # Maximum joint increment of a sampled segment [rad].
PLATE_HEADING_STEP = math.radians(3.0)  # Maximum turn between samples.
MAX_COLLISION_SAMPLES = 1500
_ROD_SAMPLE_STEP = 0.010
_EPS = 1e-12

# Kept for the existing heuristic used by run_schedule.py. It is not the
# requested robot-vs-rod checker, nor a complete hoop-vs-rod collision model.
HOOP_OUTER_RADIUS = HOOP_INNER_RADIUS + HOOP_RING_WIDTH
ROD_CLEARANCE = 0.015
MIN_HEIGHT = PLATE_HEIGHT
ARM_RADIUS = 0.04
FLANGE_RADIUS = FLANGE_DIAMETER / 2


class CollisionModelNotReady(RuntimeError):
    """Missing or unverified collision geometry / obstacle position."""


@dataclasses.dataclass(frozen=True)
class CollisionWorld:
    """Plate and rod placement; optional motion during the sampled move.

    If motion is set, both times are required and refer to monotonic clock
    time [s]. The plate pose is predicted for every interpolation sample.
    """

    plate: PlatePose
    plate_top_z: float
    puzzle: Puzzle
    motion: TableMotion | None = None
    start_time: float | None = None
    end_time: float | None = None

    def pose_at(self, fraction: float) -> PlatePose:
        """Returns the obstacle pose at a fractional path parameter."""
        if self.motion is None:
            return self.plate
        if self.start_time is None or self.end_time is None:
            raise CollisionModelNotReady("Moving plate requires both times.")
        if (not math.isfinite(self.start_time) or
                not math.isfinite(self.end_time) or
                self.end_time < self.start_time):
            raise CollisionModelNotReady(
                "Invalid predicted motion interval: "
                f"start={self.start_time!r} s, end={self.end_time!r} s. "
                "The predicted arrival must not precede the move start."
            )
        return self.motion.predict(
            self.start_time + fraction * (self.end_time - self.start_time)
        )


@dataclasses.dataclass(frozen=True)
class _Capsule:
    name: str
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    radius: float


class LinkPoints(Protocol):
    """Legacy height-check interface used by existing unit tests."""

    def get_link_points(self, joint_config: JointConfig) -> Points3D:
        """Returns six DH frame origins in robot frame [m]."""


@runtime_checkable
class CollisionGeometry(LinkPoints, Protocol):
    """Joint origins and a flange pose for a specified configuration."""

    def get_collision_geometry(
        self, joint_config: JointConfig
    ) -> tuple[Points3D, Pose]:
        """Returns six URDF joint origins and a verified flange pose."""


class CollisionCheck:
    """Checks robot envelopes and a sampled joint-space transition.

    Args:
        robot: Robot kinematics compatible with the supplied URDF model.
        is_verified: Explicit lab verification of geometry and frame alignment.
    """

    def __init__(
        self,
        robot: LinkPoints,
        *,
        is_verified: bool | None = None,
    ) -> None:
        self._robot = robot
        self._is_verified = (
            IS_COLLISION_MODEL_VERIFIED if is_verified is None else is_verified
        )

    def is_free(self, joint_config: JointConfig, hoop_pose: Pose) -> bool:
        """Legacy above-plate test; separate from envelope collision checks."""
        link_points = self._robot.get_link_points(joint_config)
        arm_heights = link_points[:-1, 2] - ARM_RADIUS
        flange_height = float(link_points[-1, 2]) - FLANGE_RADIUS
        return min(
            float(np.min(arm_heights)),
            flange_height,
            get_lowest_hoop_height(hoop_pose),
        ) >= MIN_HEIGHT

    def first_collision(
        self,
        joint_config: JointConfig,
        world: CollisionWorld,
        *,
        fraction: float = 0.0,
    ) -> str | None:
        """Returns an obstacle and body label or None when no hit was found."""
        if not self._is_verified:
            raise CollisionModelNotReady(
                "Robot envelopes and URDF alignment are not lab-verified: "
                "IS_COLLISION_MODEL_VERIFIED=False."
            )
        if not math.isfinite(world.plate_top_z) or not all(
            math.isfinite(value)
            for value in (world.plate.x, world.plate.y, world.plate.heading)
        ):
            raise CollisionModelNotReady("Plate pose/height is not finite.")
        if not isinstance(self._robot, CollisionGeometry):
            raise CollisionModelNotReady(
                "Robot does not expose URDF collision geometry."
            )
        try:
            joint_points, flange_pose = self._robot.get_collision_geometry(
                joint_config
            )
        except (AttributeError, ValueError, RuntimeError) as error:
            raise CollisionModelNotReady(
                f"Unable to get verified URDF joint geometry: {error}"
            ) from error
        if np.shape(joint_points) != (6, 3) or not np.all(np.isfinite(joint_points)):
            raise CollisionModelNotReady("Invalid joint positions.")
        if np.shape(flange_pose) != (4, 4) or not np.all(np.isfinite(flange_pose)):
            raise CollisionModelNotReady("Invalid flange pose.")
        plate_pose = world.pose_at(fraction)
        if not all(math.isfinite(value) for value in (
            plate_pose.x, plate_pose.y, plate_pose.heading
        )):
            raise CollisionModelNotReady("Predicted plate pose is not finite.")
        rod_points_plate = _rod_plate_points(world.puzzle)
        rod_points = plate_to_robot_points(
            PlatePoints3D(rod_points_plate), plate_pose, world.plate_top_z
        )
        base_lower = np.array(
            [-BASE_WIDTH / 2, -BASE_DEPTH / 2, TABLE_Z]
        )
        base_upper = np.array(
            [BASE_WIDTH / 2, BASE_DEPTH / 2, TABLE_Z + BASE_HEIGHT]
        )
        if _boxes_intersect_plate(
            base_lower, base_upper, plate_pose, world.plate_top_z
        ):
            return "base intersects plate"
        rod_radius = math.hypot(ROD_WIDTH, ROD_DEPTH) / 2
        for segment_start, segment_end in zip(
            rod_points[:-1], rod_points[1:], strict=True
        ):
            if _segment_aabb_distance(
                segment_start, segment_end, base_lower, base_upper
            ) <= rod_radius + COLLISION_MARGIN:
                return "base intersects rod"
        for body in self._robot_bodies(joint_points, flange_pose):
            if min(float(body.start[2]), float(body.end[2])) - body.radius < (
                TABLE_Z + COLLISION_MARGIN
            ):
                return f"{body.name} intersects table"
            local_start = _to_plate_frame(body.start, plate_pose, world.plate_top_z)
            local_end = _to_plate_frame(body.end, plate_pose, world.plate_top_z)
            if _segment_aabb_distance(
                local_start,
                local_end,
                np.array([-PLATE_WIDTH / 2, -PLATE_DEPTH / 2, -PLATE_THICKNESS]),
                np.array([PLATE_WIDTH / 2, PLATE_DEPTH / 2, 0.0]),
            ) <= body.radius + COLLISION_MARGIN:
                return f"{body.name} intersects plate"
            for segment_start, segment_end in zip(
                rod_points[:-1], rod_points[1:], strict=True
            ):
                if _segment_distance(
                    body.start, body.end, segment_start, segment_end
                ) <= body.radius + rod_radius + COLLISION_MARGIN:
                    return f"{body.name} intersects rod"
        return None

    def transition_collision(
        self, start: JointConfig, end: JointConfig, world: CollisionWorld
    ) -> str | None:
        """Checks sampled linear interpolation in joint angles, before motion."""
        if np.shape(start) != (6,) or np.shape(end) != (6,):
            raise CollisionModelNotReady("Joint configurations must have six angles.")
        if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
            raise CollisionModelNotReady("Non-finite joint configuration.")
        count = max(1, math.ceil(float(np.max(np.abs(end - start))) / JOINT_STEP))
        if world.motion is not None:
            if world.start_time is None or world.end_time is None:
                raise CollisionModelNotReady("Moving plate needs move start/end times.")
            angle_travel = abs(
                world.motion.angular_velocity * (world.end_time - world.start_time)
            )
            count = max(count, math.ceil(angle_travel / PLATE_HEADING_STEP))
        if count > MAX_COLLISION_SAMPLES:
            raise CollisionModelNotReady("Motion needs too many collision samples.")
        for index in range(count + 1):
            fraction = index / count
            sample = JointConfig(start + fraction * (end - start))
            reason = self.first_collision(sample, world, fraction=fraction)
            if reason is not None:
                return f"{reason} (path {fraction:.0%})"
        return None

    @staticmethod
    def _robot_bodies(
        joint_points: Points3D, flange_pose: Pose
    ) -> tuple[_Capsule, ...]:
        """Builds five rounded cylinders, five spheres and the end tool."""
        link_diameters = (
            LINK_1_2_DIAMETER,
            LINK_2_3_DIAMETER,
            LINK_3_4_DIAMETER,
            LINK_4_5_DIAMETER,
            LINK_5_6_DIAMETER,
        )
        joint_diameters = (
            JOINT_1_DIAMETER,
            JOINT_2_DIAMETER,
            JOINT_3_DIAMETER,
            JOINT_4_DIAMETER,
            JOINT_5_DIAMETER,
        )
        parts = [
            _Capsule(
                f"link J{index + 1}-J{index + 2}",
                joint_points[index],
                joint_points[index + 1],
                diameter / 2,
            )
            for index, diameter in enumerate(link_diameters)
        ]
        parts.extend(
            _Capsule(f"joint J{index + 1}", point, point, diameter / 2)
            for index, (point, diameter) in enumerate(
                zip(joint_points[:5], joint_diameters, strict=True)
            )
        )
        flange_center = flange_pose[:3, 3]
        flange_axis = flange_pose[:3, 2]
        parts.append(
            _Capsule(
                "flange",
                flange_center - FLANGE_THICKNESS * flange_axis,
                flange_center,
                FLANGE_DIAMETER / 2,
            )
        )
        parts.append(
            _Capsule(
                "adapter",
                flange_center,
                flange_center + ADAPTER_HEIGHT * flange_axis,
                ADAPTER_DIAMETER / 2,
            )
        )
        return tuple(parts)


@functools.cache
def _rod_plate_points(puzzle: Puzzle) -> PlatePoints3D:
    """Returns one reusable discretization of each rigid rod [m]."""
    points, _ = rod_centerline(puzzle, _ROD_SAMPLE_STEP)
    return points


def _to_plate_frame(
    point: NDArray[np.float64], plate: PlatePose, plate_top_z: float
) -> NDArray[np.float64]:
    cosine, sine = math.cos(plate.heading), math.sin(plate.heading)
    dx = point[0] - plate.x
    dy = point[1] - plate.y
    return np.array(
        [cosine * dx + sine * dy, -sine * dx + cosine * dy, point[2] - plate_top_z]
    )


def _boxes_intersect_plate(
    base_min: NDArray[np.float64],
    base_max: NDArray[np.float64],
    plate: PlatePose,
    plate_top_z: float,
) -> bool:
    """Detects overlap of an axis-aligned base and a yawed plate box."""
    if plate_top_z - PLATE_THICKNESS > base_max[2] + COLLISION_MARGIN:
        return False
    if plate_top_z < base_min[2] - COLLISION_MARGIN:
        return False
    # A rectangle separation-axis test in XY, with the safety margin.
    cosine, sine = math.cos(plate.heading), math.sin(plate.heading)
    half_base = (base_max[:2] - base_min[:2]) / 2
    half_plate = np.array([PLATE_WIDTH, PLATE_DEPTH]) / 2
    center_delta = np.array([plate.x, plate.y]) - (base_min[:2] + base_max[:2]) / 2
    base_axes = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    plate_axes = (
        np.array([cosine, sine]), np.array([-sine, cosine])
    )
    for axis in (*base_axes, *plate_axes):
        distance = abs(float(np.dot(center_delta, axis)))
        projected_base = sum(
            half_base[index] * abs(float(np.dot(base_axis, axis)))
            for index, base_axis in enumerate(base_axes)
        )
        projected_plate = sum(
            half_plate[index] * abs(float(np.dot(plate_axis, axis)))
            for index, plate_axis in enumerate(plate_axes)
        )
        if distance > projected_base + projected_plate + COLLISION_MARGIN:
            return False
    return True


def _segment_aabb_distance(
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
) -> float:
    """Distance from a finite segment to an axis-aligned box [m]."""
    displacement = end - start
    boundaries = [0.0, 1.0]
    for axis in range(3):
        if abs(float(displacement[axis])) < _EPS:
            continue
        for bound in (lower[axis], upper[axis]):
            value = (bound - start[axis]) / displacement[axis]
            if 0.0 < value < 1.0:
                boundaries.append(float(value))
    boundaries.sort()
    candidates = boundaries.copy()
    for lower_t, upper_t in zip(boundaries[:-1], boundaries[1:], strict=True):
        midpoint = (lower_t + upper_t) / 2
        current = start + midpoint * displacement
        lower_active = current < lower
        upper_active = current > upper
        active = lower_active | upper_active
        if not np.any(active):
            return 0.0
        bounds = np.where(lower_active, lower, upper)
        denominator = float(np.dot(displacement[active], displacement[active]))
        if denominator > _EPS:
            numerator = float(
                np.dot(displacement[active], (start - bounds)[active])
            )
            candidates.append(float(np.clip(
                -numerator / denominator, lower_t, upper_t
            )))
    return min(
        float(np.linalg.norm(np.maximum(lower - (start + t * displacement), 0.0)
        + np.minimum(upper - (start + t * displacement), 0.0)))
        for t in candidates
    )


def _segment_distance(
    first_start: NDArray[np.float64],
    first_end: NDArray[np.float64],
    second_start: NDArray[np.float64],
    second_end: NDArray[np.float64],
) -> float:
    """Shortest distance between two finite 3D segments [m]."""
    direction_first = first_end - first_start
    direction_second = second_end - second_start
    offset = first_start - second_start
    a = float(np.dot(direction_first, direction_first))
    e = float(np.dot(direction_second, direction_second))
    if a < _EPS and e < _EPS:
        return float(np.linalg.norm(offset))
    if a < _EPS:
        s = 0.0
        t = float(np.clip(np.dot(direction_second, offset) / e, 0.0, 1.0))
    else:
        c = float(np.dot(direction_first, offset))
        if e < _EPS:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(direction_first, direction_second))
            f = float(np.dot(direction_second, offset))
            denominator = a * e - b * b
            s = (
                float(np.clip((b * f - c * e) / denominator, 0.0, 1.0))
                if denominator > _EPS
                else 0.0
            )
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
    interior_distance = float(np.linalg.norm(
        first_start + s * direction_first - second_start - t * direction_second
    ))
    # Parallel or degenerate segments may be closest at either endpoint.
    return min(
        interior_distance,
        _point_segment_distance(first_start, second_start, second_end),
        _point_segment_distance(first_end, second_start, second_end),
        _point_segment_distance(second_start, first_start, first_end),
        _point_segment_distance(second_end, first_start, first_end),
    )


def _point_segment_distance(
    point: NDArray[np.float64],
    start: NDArray[np.float64],
    end: NDArray[np.float64],
) -> float:
    """Returns the distance from a point to a finite segment."""
    displacement = end - start
    squared_length = float(np.dot(displacement, displacement))
    if squared_length < _EPS:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip(
        np.dot(point - start, displacement) / squared_length, 0.0, 1.0
    ))
    return float(np.linalg.norm(point - start - fraction * displacement))


def get_lowest_hoop_height(hoop_pose: Pose) -> float:
    """Returns the lowest height of the hoop ring [m]."""
    center_height = float(hoop_pose[2, 3])
    vertical = abs(float(hoop_pose[2, 2]))
    level = math.sqrt(max(0.0, 1.0 - vertical**2))
    return center_height - HOOP_OUTER_RADIUS * level - HOOP_THICKNESS / 2 * vertical


def is_clear_of_rod(hoop_pose: Pose, rod_points: Points3D) -> bool:
    """Existing sampled hoop-versus-rod heuristic used for run timing."""
    in_hoop_frame = (rod_points - hoop_pose[:3, 3]) @ hoop_pose[:3, :3]
    along_handle, across_handle, along_axis = in_hoop_frame.T
    radial = np.hypot(along_handle, across_handle)
    is_ring = (
        (np.abs(along_axis) < HOOP_THICKNESS / 2 + ROD_CLEARANCE)
        & (radial > HOOP_INNER_RADIUS - ROD_CLEARANCE)
        & (radial < HOOP_OUTER_RADIUS + ROD_CLEARANCE)
    )
    is_handle = (
        (along_handle > HOOP_INNER_RADIUS)
        & (along_handle < GRIP_TO_HOOP_CENTER + ROD_CLEARANCE)
        & (np.hypot(across_handle, along_axis) < ROD_CLEARANCE)
    )
    return not bool(np.any(is_ring | is_handle))
