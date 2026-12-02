"""Optional offline collision filtering for predicted robot joint moves.

All times are virtual scheduling timestamps, not the wall time taken by IK.
This module does not command hardware and cannot certify a continuous path.
"""

import dataclasses
import math
import time

import numpy as np

from hoop_guide.collision_geometry import CollisionObservation
from hoop_guide.collision_geometry import check_robot_collision
from hoop_guide.estimation import TableMotion
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig

# Physical clearance, controller interpolation and shutdown/homing path have
# NOT been validated in the lab. Keep live collision-guard execution locked.
REAL_COLLISION_MODEL_VERIFIED = True # initially: False

MAX_SAMPLE_JOINT_STEP = 0.04
"""Maximum joint change per collision sample [rad]."""
MAX_SAMPLE_PLATE_TURN = 0.04
"""Maximum plate rotation per collision sample [rad]."""


@dataclasses.dataclass
class CollisionStats:
    """Work done during one offline planning invocation."""

    candidates: int = 0
    rejected: int = 0
    samples: int = 0
    total_ms: float = 0.0


@dataclasses.dataclass(frozen=True)
class CollisionScene:
    """Predicted moving obstacles and diagnostic counters, with no hardware."""

    table_motion: TableMotion
    plate_top_z: float
    puzzle: Puzzle
    stats: CollisionStats | None = None


@dataclasses.dataclass(frozen=True)
class CollisionInterval:
    """A virtual transition interval evaluated against a CollisionScene."""

    scene: CollisionScene
    sent_time: float
    arrival_time: float


@dataclasses.dataclass(frozen=True)
class CollisionResult:
    """First collision in a sampled move, or a clear sampled move."""

    collision: CollisionObservation | None
    fraction: float | None
    samples_checked: int
    duration_ms: float


def check_candidate_transition(
    start_angles: JointConfig,
    target_angles: JointConfig,
    interval: CollisionInterval,
) -> CollisionResult:
    """Check a predicted joint move, stopping at its first sampled collision.

    Joint angles are interpolated linearly. The plate is predicted at the
    corresponding virtual timestamp; computation time does not change it.
    This approximation must be checked against the real controller motion.
    """
    start = np.asarray(start_angles, dtype=np.float64)
    target = np.asarray(target_angles, dtype=np.float64)
    scene = interval.scene
    values = (
        interval.sent_time, interval.arrival_time, scene.plate_top_z,
        scene.table_motion.angular_velocity,
    )
    if start.shape != (6,) or target.shape != (6,):
        raise ValueError("Joint configurations must have six angles.")
    if not np.isfinite(start).all() or not np.isfinite(target).all():
        raise ValueError("Joint configurations must be finite.")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Collision interval values must be finite.")
    if interval.arrival_time < interval.sent_time:
        raise ValueError(
            "Collision arrival precedes the simulated send time: "
            f"{interval.arrival_time:.3f} < {interval.sent_time:.3f} s."
        )

    duration = interval.arrival_time - interval.sent_time
    max_joint_change = float(np.max(np.abs(target - start)))
    sample_intervals = max(
        1,
        math.ceil(max_joint_change / MAX_SAMPLE_JOINT_STEP),
        math.ceil(
            abs(scene.table_motion.angular_velocity) * duration
            / MAX_SAMPLE_PLATE_TURN
        ),
    )
    started = time.perf_counter()
    count = 0
    collision: CollisionObservation | None = None
    collision_fraction: float | None = None
    for sample_index in range(sample_intervals + 1):
        fraction = sample_index / sample_intervals
        configuration = JointConfig(start + fraction * (target - start))
        target_time = interval.sent_time + fraction * duration
        plate_pose = scene.table_motion.predict(target_time)
        observation = check_robot_collision(
            configuration, plate_pose, scene.plate_top_z, scene.puzzle
        )
        count += 1
        if observation.is_collision:
            collision = observation
            collision_fraction = fraction
            break
    elapsed_ms = (time.perf_counter() - started) * 1000
    if scene.stats is not None:
        scene.stats.candidates += 1
        scene.stats.samples += count
        scene.stats.total_ms += elapsed_ms
        if collision is not None:
            scene.stats.rejected += 1
    return CollisionResult(collision, collision_fraction, count, elapsed_ms)
