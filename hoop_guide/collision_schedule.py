"""Validate complete virtual schedules against the rotating plate and rod.

This is a sampled approximation, not an independent hardware safety system.
The planner's virtual times are retained; elapsed CPU time is not a move time.
"""

import dataclasses

from hoop_guide.collision_planning import CollisionInterval
from hoop_guide.collision_planning import CollisionScene
from hoop_guide.collision_planning import check_candidate_transition
from hoop_guide.run_schedule import RunSchedule
from hoop_guide.types import JointConfig


@dataclasses.dataclass(frozen=True)
class ScheduleCollision:
    """The first failed interval within a candidate schedule."""

    phase: str
    path_index: int
    message: str


def first_schedule_collision(
    schedule: RunSchedule,
    starting_angles: JointConfig,
    scene: CollisionScene,
) -> ScheduleCollision | None:
    """Checks robot moves and stationary waits at predicted plate poses.

    Args:
        schedule: Existing simulation result with virtual absolute times.
        starting_angles: Joint configuration at schedule.start_time [rad].
        scene: Obstacle geometry and its motion estimate.

    Returns:
        First sampled collision or None if no collision was detected.
    """
    previous_angles = starting_angles
    previous_time = schedule.start_time
    for step in schedule.steps:
        if step.sent_time < previous_time:
            raise ValueError("Schedule sent times must be nondecreasing.")
        # The robot is stationary while the table/rod may still rotate.
        if step.sent_time > previous_time:
            waiting = check_candidate_transition(
                previous_angles,
                previous_angles,
                CollisionInterval(scene, previous_time, step.sent_time),
            )
            if waiting.collision is not None:
                collision = waiting.collision
                return ScheduleCollision(
                    step.phase.value, step.index,
                    f"waiting: {collision.body} vs {collision.obstacle} "
                    f"(clearance {collision.clearance_m * 1000:.1f} mm)",
                )
        movement = check_candidate_transition(
            previous_angles,
            step.joint_angles,
            CollisionInterval(scene, step.sent_time, step.arrival_time),
        )
        if movement.collision is not None:
            collision = movement.collision
            return ScheduleCollision(
                step.phase.value,
                step.index,
                f"move {100 * (movement.fraction or 0):.1f}%: "
                f"{collision.body} vs {collision.obstacle} "
                f"(clearance {collision.clearance_m * 1000:.1f} mm)",
            )
        previous_angles = step.joint_angles
        previous_time = step.arrival_time
    return None
