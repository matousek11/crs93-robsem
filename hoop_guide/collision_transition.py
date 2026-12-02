"""Offline sampling of robot-to-plate and robot-to-rod collision paths.

This diagnostic uses linear interpolation of joint angles and optionally a
constant angular velocity for the plate. It does not certify continuous
collision freedom or reproduce the robot controller's actual trajectory.
"""

import dataclasses
import math
import time

import numpy as np

from hoop_guide.collision_geometry import CollisionObservation
from hoop_guide.collision_geometry import check_robot_collision
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig


@dataclasses.dataclass(frozen=True)
class TransitionSample:
    """One sampled configuration and collision result along a path."""

    index: int
    fraction: float
    simulated_time_s: float
    joint_config: JointConfig
    plate_heading_rad: float
    observation: CollisionObservation
    duration_ms: float


@dataclasses.dataclass(frozen=True)
class TransitionReport:
    """Results for one complete sampled transition."""

    samples: tuple[TransitionSample, ...]
    total_duration_ms: float

    @property
    def is_start_clear(self) -> bool:
        """Whether the initial sampled configuration is collision-free."""
        return not self.samples[0].observation.is_collision

    @property
    def is_end_clear(self) -> bool:
        """Whether the final sampled configuration is collision-free."""
        return not self.samples[-1].observation.is_collision

    @property
    def first_collision(self) -> TransitionSample | None:
        """First sampled collision, if any."""
        return next(
            (sample for sample in self.samples if sample.observation.is_collision),
            None,
        )

    @property
    def is_interior_only_collision(self) -> bool:
        """True if endpoints are clear but at least one interior sample collides."""
        return (
            self.is_start_clear
            and self.is_end_clear
            and any(
                sample.observation.is_collision for sample in self.samples[1:-1]
            )
        )


def check_transition(
    q_start: JointConfig,
    q_end: JointConfig,
    plate_pose: PlatePose,
    plate_top_z: float,
    puzzle: Puzzle,
    samples: int = 61,
    duration_s: float = 1.0,
    plate_angular_velocity_rad_s: float = 0.0,
) -> TransitionReport:
    """Measure collisions along a linearly sampled joint-space transition.

    Both robot and plate pose are evaluated at the same interpolation fraction.
    The duration is a *virtual* time interval; it does not depend on how long
    collision computation takes. No robot or camera is accessed.

    Args:
        q_start: Initial six joint angles [rad].
        q_end: Target six joint angles [rad].
        plate_pose: Plate pose at the beginning of the virtual interval.
        plate_top_z: Height of the plate top in the robot frame [m].
        puzzle: Rod model attached to the plate.
        samples: Number of equally spaced checks, including both endpoints.
        duration_s: Assumed duration of the motion [s].
        plate_angular_velocity_rad_s: Assumed constant plate angular speed [rad/s].

    Returns:
        Results and compute times for every sample and the entire transition.

    Raises:
        ValueError: Invalid sample count, configuration or time parameters.
    """
    start = np.asarray(q_start, dtype=np.float64)
    end = np.asarray(q_end, dtype=np.float64)
    if start.shape != (6,) or end.shape != (6,):
        raise ValueError("Both joint configurations must contain six angles.")
    if not np.isfinite(start).all() or not np.isfinite(end).all():
        raise ValueError("Joint angles must be finite.")
    if samples < 2:
        raise ValueError("At least two samples, including both endpoints, are required.")
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError("Virtual movement duration must be finite and nonnegative.")
    if not math.isfinite(plate_angular_velocity_rad_s):
        raise ValueError("Plate angular velocity must be finite.")

    results: list[TransitionSample] = []
    transition_started = time.perf_counter()
    for index in range(samples):
        fraction = index / (samples - 1)
        simulated_time_s = duration_s * fraction
        configuration = JointConfig(start + fraction * (end - start))
        heading = (
            plate_pose.heading
            + plate_angular_velocity_rad_s * simulated_time_s
        )
        predicted_plate = PlatePose(plate_pose.x, plate_pose.y, heading)
        check_started = time.perf_counter()
        observation = check_robot_collision(
            configuration, predicted_plate, plate_top_z, puzzle
        )
        duration_ms = (time.perf_counter() - check_started) * 1000.0
        results.append(TransitionSample(
            index=index,
            fraction=fraction,
            simulated_time_s=simulated_time_s,
            joint_config=configuration,
            plate_heading_rad=heading,
            observation=observation,
            duration_ms=duration_ms,
        ))
    total_duration_ms = (time.perf_counter() - transition_started) * 1000.0
    return TransitionReport(tuple(results), total_duration_ms)
