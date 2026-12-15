"""Conservative sampled check of rod D against wrist links and hoop.

This is a coarse geometry model, not a certified swept-volume proof. It uses
planned joint interpolation, a predicted turning rod, and verified FK. No IK
calls are made here. Physical radii and controller interpolation must be
validated before using the result as a safety barrier on the real robot.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Protocol

import numpy as np

from hoop_guide.collision import ARM_RADIUS
from hoop_guide.collision import FLANGE_RADIUS
from hoop_guide.collision import HOOP_OUTER_RADIUS
from hoop_guide.collision import ROD_CLEARANCE
from hoop_guide.collision import WRIST_RADIUS
from hoop_guide.models.hoop_mount import GRIP_TO_HOOP_CENTER
from hoop_guide.models.hoop_mount import HOOP_INNER_RADIUS
from hoop_guide.models.hoop_mount import HOOP_THICKNESS
from hoop_guide.planning import RodPlanner
from hoop_guide.run_schedule import RunPhase
from hoop_guide.run_schedule import SimulatedStep
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose

# The rod is square 10 x 10 mm.  Its circumscribed circle encloses corners.
ROD_HALF_DIAGONAL = math.sqrt(2.0) * 0.005
# Rod centerline points are 5 mm apart; account for up to 2.5 mm between them.
ROD_SAMPLE_ALLOWANCE = 0.0025
# Extra clearance for simplified link/hoop geometry and model discrepancies.
ADDITIONAL_CLEARANCE = 0.003
# Noncertified interpolation: sample each move in time and joint displacement.
MAX_CHECK_INTERVAL = 0.08  # [s]
MAX_JOINT_SAMPLE = math.radians(2.0)
# The small runtime guard does not recompute the collision geometry.
MAX_RUNTIME_JOINT_DRIFT = math.radians(1.0)
MAX_RUNTIME_TIME_DRIFT = 0.30  # [s]
MAX_RUNTIME_PHASE_DRIFT = math.radians(1.0)


class SweepKinematics(Protocol):
    """Minimal pure FK interface for checking an arbitrary joint state."""

    def get_link_points(self, angles: JointConfig) -> Points3D:
        """Six joint-frame origins, last the flange [m]."""

    def get_collision_hoop_pose(self, angles: JointConfig) -> Pose:
        """Pose of the physical hoop at the given angles [m]."""


@dataclasses.dataclass(frozen=True)
class CorridorStep:
    """One prechecked movement, used only for a cheap runtime comparison."""

    phase: RunPhase
    index: int
    sent_time: float
    arrival_time: float
    start_angles: JointConfig
    target_angles: JointConfig


@dataclasses.dataclass(frozen=True)
class CollisionCorridor:
    """Result of a nominal descent and bottom simulation before approach."""

    start_time: float
    start_heading: float
    angular_speed: float
    minimum_clearance: float
    steps: tuple[CorridorStep, ...]
    start_plate_xy: tuple[float, float] | None = None

    def shifted(self, time_shift: float) -> "CollisionCorridor":
        """Translate the phase-aligned plan after camera re-timing."""
        return dataclasses.replace(
            self,
            start_time=self.start_time + time_shift,
            steps=tuple(
                dataclasses.replace(
                    step,
                    sent_time=step.sent_time + time_shift,
                    arrival_time=step.arrival_time + time_shift,
                )
                for step in self.steps
            ),
        )

    def check_step(
        self,
        planner: RodPlanner,
        phase: RunPhase,
        index: int,
        measured_start: JointConfig,
        planned_target: JointConfig,
        arrival_time: float,
        occurrence: int = 0,
    ) -> bool:
        """Checks proximity to the prevalidated schedule without IK or FK.

        Rejects new configurations or changed timing. The corridor is not a
        proof of continuous collision freedom if the real servo's path is
        different from the simulated interpolation.
        """
        matching = [
            step for step in self.steps
            if step.phase is phase and step.index == index
        ]
        if occurrence >= len(matching):
            return False
        reference = matching[occurrence]
        if abs(arrival_time - reference.arrival_time) > MAX_RUNTIME_TIME_DRIFT:
            return False
        if max(abs(measured_start - reference.start_angles)) > (
            MAX_RUNTIME_JOINT_DRIFT
        ):
            return False
        if max(abs(planned_target - reference.target_angles)) > (
            MAX_RUNTIME_JOINT_DRIFT
        ):
            return False
        expected_heading = self.start_heading + self.angular_speed * (
            arrival_time - self.start_time
        )
        actual_heading = planner.table_motion.predict(arrival_time).heading
        return abs(math.remainder(
            actual_heading - expected_heading, 2 * math.pi
        )) <= MAX_RUNTIME_PHASE_DRIFT


def _point_to_segment_distance(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> float:
    """Minimum Euclidean distance of sampled rod points from a link axis."""
    line = end - start
    squared = float(np.dot(line, line))
    if squared <= 1e-14:
        return float(np.min(np.linalg.norm(points - start, axis=1)))
    fraction = np.clip(((points - start) @ line) / squared, 0.0, 1.0)
    nearest = start + fraction[:, None] * line
    return float(np.min(np.linalg.norm(points - nearest, axis=1)))


def _hoop_clearance(hoop_pose: Pose, points: Points3D) -> float:
    """Distance from rod samples to ring/handle, less rod and model margin.

    The ring is a rectangular annular extrusion, the handle a capsule with
    an approximate 5 mm radius. The sampled rod is inflated for its square
    cross section and sample spacing.
    """
    local = (points - hoop_pose[:3, 3]) @ hoop_pose[:3, :3]
    x, y, z = local.T
    radial = np.hypot(x, y)
    radial_gap = np.maximum.reduce((
        HOOP_INNER_RADIUS - radial,
        radial - HOOP_OUTER_RADIUS,
        np.zeros(len(radial)),
    ))
    axial_gap = np.maximum(np.abs(z) - HOOP_THICKNESS / 2, 0.0)
    ring = float(np.min(np.hypot(radial_gap, axial_gap)))
    nearest_handle_x = np.clip(x, HOOP_INNER_RADIUS, GRIP_TO_HOOP_CENTER)
    handle = float(np.min(np.sqrt(
        (x - nearest_handle_x)**2 + y**2 + z**2
    ))) - 0.005
    return min(ring, handle) - (
        ROD_HALF_DIAGONAL + ROD_SAMPLE_ALLOWANCE + ADDITIONAL_CLEARANCE
    )


def configuration_clearance(
    kinematics: SweepKinematics,
    joint_angles: JointConfig,
    planner: RodPlanner,
    time: float,
) -> float:
    """Signed clearance of J4--J6, J5 sphere and hoop to rod D [m]."""
    rod = planner.get_rod_points(time)
    links = kinematics.get_link_points(joint_angles)
    if links.shape != (6, 3):
        raise ValueError("FK must return exactly six 3D joint origins.")
    inflated = ROD_HALF_DIAGONAL + ROD_SAMPLE_ALLOWANCE
    link45 = _point_to_segment_distance(rod, links[3], links[4]) - (
        ARM_RADIUS + inflated + ADDITIONAL_CLEARANCE
    )
    link56 = _point_to_segment_distance(rod, links[4], links[5]) - (
        FLANGE_RADIUS + inflated + ADDITIONAL_CLEARANCE
    )
    wrist = float(np.min(np.linalg.norm(rod - links[4], axis=1))) - (
        WRIST_RADIUS + ROD_CLEARANCE + ROD_SAMPLE_ALLOWANCE
    )
    hoop = _hoop_clearance(
        kinematics.get_collision_hoop_pose(joint_angles), rod
    )
    return min(link45, link56, wrist, hoop)


def check_segment(  # noqa: PLR0913
    kinematics: SweepKinematics,
    planner: RodPlanner,
    start: JointConfig,
    end: JointConfig,
    start_time: float,
    end_time: float,
    should_abort: Callable[[], bool] | None = None,
) -> float:
    """Sample both robot and moving rod over a joint-space move [m].

    Linearly interpolated joints approximate the controller trajectory;
    intervals between samples remain an unproven modelling uncertainty.
    """
    duration = end_time - start_time
    if duration < 0.0:
        raise ValueError("Collision check needs chronological movements.")
    count = max(
        1,
        math.ceil(duration / MAX_CHECK_INTERVAL),
        math.ceil(float(np.max(np.abs(end - start))) / MAX_JOINT_SAMPLE),
    )
    minimum = math.inf
    for step in range(count + 1):
        if should_abort is not None and should_abort():
            return -math.inf
        fraction = step / count
        angles = JointConfig((1.0 - fraction) * start + fraction * end)
        time = start_time + fraction * duration
        clearance = configuration_clearance(
            kinematics, angles, planner, time
        )
        minimum = min(minimum, clearance)
        if clearance <= 0.0:
            return clearance
    return minimum


def certify_descent(  # noqa: PLR0913
    kinematics: SweepKinematics,
    planner: RodPlanner,
    start_angles: JointConfig,
    waiting_angles: JointConfig,
    approach_sent_time: float,
    approach_arrival_time: float,
    scheduled_start_time: float,
    steps: tuple[SimulatedStep, ...],
    should_abort: Callable[[], bool] | None = None,
) -> CollisionCorridor | None:
    """Precheck approach, stationary waiting and planned down/bottom moves.

    Return None on a collision or cancellation; the return UP is explicitly
    not simulated by the existing D scheduler and is not certified here.
    """
    if should_abort is not None and should_abort():
        return None
    if approach_arrival_time > scheduled_start_time or not steps:
        return None
    previous_angles = waiting_angles
    previous_time = scheduled_start_time
    minimum = check_segment(
        kinematics, planner, start_angles, waiting_angles,
        approach_sent_time, approach_arrival_time, should_abort,
    )
    if minimum <= 0.0 or (should_abort is not None and should_abort()):
        return None
    minimum = min(minimum, check_segment(
        kinematics, planner, waiting_angles, waiting_angles,
        approach_arrival_time, scheduled_start_time, should_abort,
    ))
    if minimum <= 0.0 or (should_abort is not None and should_abort()):
        return None
    checked_steps: list[CorridorStep] = []
    for step in steps:
        if (should_abort is not None and should_abort()) or (
            step.arrival_time < previous_time
        ):
            return None
        clearance = check_segment(
            kinematics, planner, previous_angles, step.joint_angles,
            previous_time, step.arrival_time, should_abort,
        )
        if clearance <= 0.0:
            return None
        minimum = min(minimum, clearance)
        checked_steps.append(CorridorStep(
            step.phase, step.index, previous_time, step.arrival_time,
            JointConfig(previous_angles.copy()),
            JointConfig(step.joint_angles.copy()),
        ))
        previous_angles, previous_time = step.joint_angles, step.arrival_time
    start_plate = planner.table_motion.predict(scheduled_start_time)
    return CollisionCorridor(
        start_time=scheduled_start_time,
        start_heading=start_plate.heading,
        angular_speed=planner.table_motion.angular_velocity,
        minimum_clearance=minimum,
        steps=tuple(checked_steps),
        start_plate_xy=(start_plate.x, start_plate.y),
    )
