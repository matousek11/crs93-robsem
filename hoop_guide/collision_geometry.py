"""Offline robot-vs-plate-and-rod collision diagnostics; no motion commands.

Robot envelopes are approximations: rounded cylindrical links J1-J6, spheres
at joints J1-J5, and rounded flange/adapter cylinders. No hoop, table-plane,
or self-collision checks are performed. This is not a motion safety gate.
"""

import dataclasses
import functools
import math

import numpy as np
from numpy.typing import NDArray

from hoop_guide.plate import PlatePose
from hoop_guide.plate import plate_to_robot_points
from hoop_guide.robot_geometry import joint_centers_and_flange
from hoop_guide.rods import Puzzle
from hoop_guide.rods import rod_centerline
from hoop_guide.types import JointConfig
from hoop_guide.types import PlatePoints3D

# Envelope dimensions measured for the CRS93 [m]. Fixed for this diagnostic.
BASE_HEIGHT = 0.025
BASE_WIDTH = 0.200
BASE_DEPTH = 0.200
LINK_DIAMETERS = (0.200, 0.150, 0.130, 0.140, 0.140)
JOINT_DIAMETERS = (0.170, 0.150, 0.100, 0.120, 0.090)
FLANGE_DIAMETER = 0.060
FLANGE_THICKNESS = 0.020
ADAPTER_HEIGHT = 0.010
ADAPTER_DIAMETER = 0.070
PLATE_WIDTH = 0.125
PLATE_DEPTH = 0.125
PLATE_THICKNESS = 0.012
ROD_WIDTH = 0.010
ROD_DEPTH = 0.010
COLLISION_MARGIN = 0.010
ROD_SAMPLE_STEP = 0.010
_EPS = 1e-12


@dataclasses.dataclass(frozen=True)
class Capsule:
    """Rounded cylinder from start to end, including zero-length spheres."""

    name: str
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    radius: float


@dataclasses.dataclass(frozen=True)
class CollisionObservation:
    """Closest envelope-to-obstacle clearance for a single configuration.

    Clearance is surface-to-surface distance [m], without safety margin.
    Negative values indicate overlapping simplified envelopes.
    """

    is_collision: bool
    body: str
    obstacle: str
    clearance_m: float


@functools.cache
def _rod_points(puzzle: Puzzle) -> PlatePoints3D:
    """Returns the complete centerline, including the mounting end [m]."""
    points, _ = rod_centerline(puzzle, ROD_SAMPLE_STEP)
    return points


def robot_capsules(joint_config: JointConfig) -> tuple[Capsule, ...]:
    """Returns five arm links, five joint spheres, flange and adapter."""
    centers, flange_pose = joint_centers_and_flange(joint_config)
    bodies = [
        Capsule(
            f"link J{index + 1}-J{index + 2}",
            centers[index], centers[index + 1], diameter / 2,
        )
        for index, diameter in enumerate(LINK_DIAMETERS)
    ]
    bodies.extend(
        Capsule(f"joint J{index + 1}", center, center, diameter / 2)
        for index, (center, diameter) in enumerate(
            zip(centers[:5], JOINT_DIAMETERS, strict=True)
        )
    )
    origin = flange_pose[:3, 3]
    axis = flange_pose[:3, 2]
    bodies.append(Capsule(
        "flange", origin - FLANGE_THICKNESS * axis,
        origin, FLANGE_DIAMETER / 2,
    ))
    bodies.append(Capsule(
        "adapter", origin, origin + ADAPTER_HEIGHT * axis,
        ADAPTER_DIAMETER / 2,
    ))
    return tuple(bodies)


def _to_plate_frame(
    point: NDArray[np.float64], plate: PlatePose, plate_top_z: float
) -> NDArray[np.float64]:
    """Returns a robot-frame point in the yaw-rotated plate frame."""
    cosine = math.cos(plate.heading)
    sine = math.sin(plate.heading)
    x_delta = point[0] - plate.x
    y_delta = point[1] - plate.y
    return np.array([
        cosine * x_delta + sine * y_delta,
        -sine * x_delta + cosine * y_delta,
        point[2] - plate_top_z,
    ])


def segment_box_distance(
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
) -> float:
    """Returns exact shortest distance between a segment and an AABB [m]."""
    displacement = end - start
    boundaries = [0.0, 1.0]
    for axis in range(3):
        if abs(float(displacement[axis])) < _EPS:
            continue
        for bound in (lower[axis], upper[axis]):
            fraction = float((bound - start[axis]) / displacement[axis])
            if 0.0 < fraction < 1.0:
                boundaries.append(fraction)
    boundaries.sort()
    candidates = boundaries.copy()
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        midpoint = start + (left + right) * 0.5 * displacement
        is_below = midpoint < lower
        is_above = midpoint > upper
        active = is_below | is_above
        if not np.any(active):
            return 0.0
        bounds = np.where(is_below, lower, upper)
        denominator = float(np.dot(displacement[active], displacement[active]))
        if denominator > _EPS:
            numerator = float(np.dot(
                displacement[active], (start - bounds)[active]
            ))
            candidates.append(float(np.clip(
                -numerator / denominator, left, right
            )))

    def box_distance(fraction: float) -> float:
        point = start + fraction * displacement
        delta = np.maximum(lower - point, 0.0) + np.minimum(
            upper - point, 0.0
        )
        return float(np.linalg.norm(delta))

    return min(box_distance(fraction) for fraction in candidates)


def _point_to_segments(
    point: NDArray[np.float64],
    starts: NDArray[np.float64],
    ends: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Distances between one point and many finite 3D segments [m]."""
    directions = ends - starts
    squared_lengths = np.einsum("ij,ij->i", directions, directions)
    fractions = np.divide(
        np.einsum("ij,ij->i", point - starts, directions),
        squared_lengths,
        out=np.zeros(len(starts)),
        where=squared_lengths > _EPS,
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    closest = starts + fractions[:, None] * directions
    return np.linalg.norm(point - closest, axis=1)


def segment_to_segments_distance(
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    segment_starts: NDArray[np.float64],
    segment_ends: NDArray[np.float64],
) -> float:
    """Minimum distance between one segment and many segments [m]."""
    directions = segment_ends - segment_starts
    first_direction = end - start
    first_length2 = float(np.dot(first_direction, first_direction))
    distances = np.minimum(
        _point_to_segments(start, segment_starts, segment_ends),
        _point_to_segments(end, segment_starts, segment_ends),
    )
    if first_length2 <= _EPS:
        return float(np.min(distances))

    # Minimum with a point on the moving segment and an endpoint of a rod.
    for endpoints in (segment_starts, segment_ends):
        fractions = np.clip(
            (endpoints - start) @ first_direction / first_length2, 0.0, 1.0
        )
        differences = start + fractions[:, None] * first_direction - endpoints
        distances = np.minimum(distances, np.linalg.norm(differences, axis=1))

    # Interior-to-interior minimizers matter for skew segments.
    dot_u_v = directions @ first_direction
    dot_v_v = np.einsum("ij,ij->i", directions, directions)
    offsets = start - segment_starts
    dot_u_w = offsets @ first_direction
    dot_v_w = np.einsum("ij,ij->i", offsets, directions)
    determinant = first_length2 * dot_v_v - dot_u_v**2
    is_nonparallel = determinant > _EPS
    first_fraction = np.divide(
        dot_u_v * dot_v_w - dot_v_v * dot_u_w,
        determinant,
        out=np.zeros(len(directions)),
        where=is_nonparallel,
    )
    rod_fraction = np.divide(
        first_length2 * dot_v_w - dot_u_v * dot_u_w,
        determinant,
        out=np.zeros(len(directions)),
        where=is_nonparallel,
    )
    interior = (
        is_nonparallel & (first_fraction >= 0.0) & (first_fraction <= 1.0)
        & (rod_fraction >= 0.0) & (rod_fraction <= 1.0)
    )
    if np.any(interior):
        difference = (
            start + first_fraction[interior, None] * first_direction
            - segment_starts[interior]
            - rod_fraction[interior, None] * directions[interior]
        )
        distances[interior] = np.minimum(
            distances[interior], np.linalg.norm(difference, axis=1)
        )
    return float(np.min(distances))


def _base_intersects_plate(plate: PlatePose, plate_top_z: float) -> bool:
    """Tests fixed base/rotated plate-box overlap including the margin."""
    if plate_top_z - PLATE_THICKNESS > BASE_HEIGHT + COLLISION_MARGIN:
        return False
    if plate_top_z < -COLLISION_MARGIN:
        return False
    cosine, sine = math.cos(plate.heading), math.sin(plate.heading)
    center = np.array([plate.x, plate.y])
    plate_axes = (
        np.array([cosine, sine]), np.array([-sine, cosine])
    )
    for axis in (np.eye(2)[0], np.eye(2)[1], *plate_axes):
        extent_base = (BASE_WIDTH * abs(axis[0]) + BASE_DEPTH * abs(axis[1])) / 2
        extent_plate = sum(
            half_width * abs(float(np.dot(edge_axis, axis)))
            for half_width, edge_axis in zip(
                (PLATE_WIDTH / 2, PLATE_DEPTH / 2), plate_axes, strict=True
            )
        )
        if abs(float(center @ axis)) > (
            extent_base + extent_plate + COLLISION_MARGIN
        ):
            return False
    return True


def check_robot_collision(
    joint_config: JointConfig,
    plate_pose: PlatePose,
    plate_top_z: float,
    puzzle: Puzzle,
) -> CollisionObservation:
    """Returns the closest observed robot-to-plate/rod clearance.

    Does not contact a robot controller or change the project's planning.
    """
    if not all(math.isfinite(value) for value in (
        plate_pose.x, plate_pose.y, plate_pose.heading, plate_top_z
    )):
        raise ValueError("Plate pose and height must be finite.")
    if not isinstance(puzzle, Puzzle):
        raise ValueError("Unknown puzzle model.")

    rod_points = plate_to_robot_points(
        _rod_points(puzzle), plate_pose, plate_top_z
    )
    rod_starts, rod_ends = rod_points[:-1], rod_points[1:]
    plate_lower = np.array([
        -PLATE_WIDTH / 2, -PLATE_DEPTH / 2, -PLATE_THICKNESS
    ])
    plate_upper = np.array([PLATE_WIDTH / 2, PLATE_DEPTH / 2, 0.0])
    base_lower = np.array([-BASE_WIDTH / 2, -BASE_DEPTH / 2, 0.0])
    base_upper = np.array([BASE_WIDTH / 2, BASE_DEPTH / 2, BASE_HEIGHT])
    rod_radius = math.hypot(ROD_WIDTH, ROD_DEPTH) / 2
    best = CollisionObservation(False, "none", "none", math.inf)

    def record(body: str, obstacle: str, clearance: float) -> None:
        nonlocal best
        if clearance < best.clearance_m:
            best = CollisionObservation(
                clearance <= COLLISION_MARGIN, body, obstacle, clearance
            )

    if _base_intersects_plate(plate_pose, plate_top_z):
        record("base", "plate", 0.0)
    for rod_start, rod_end in zip(rod_starts, rod_ends, strict=True):
        distance = segment_box_distance(
            rod_start, rod_end, base_lower, base_upper
        )
        record("base", "rod", distance - rod_radius)

    for body in robot_capsules(joint_config):
        start = _to_plate_frame(body.start, plate_pose, plate_top_z)
        end = _to_plate_frame(body.end, plate_pose, plate_top_z)
        plate_clearance = segment_box_distance(
            start, end, plate_lower, plate_upper
        ) - body.radius
        record(body.name, "plate", plate_clearance)
        rod_clearance = segment_to_segments_distance(
            body.start, body.end, rod_starts, rod_ends
        ) - body.radius - rod_radius
        record(body.name, "rod", rod_clearance)

    return best
