"""Offline collision-aware planning using the project's real IK and rod path.

Uses a virtual CRS93: no controller connection, homing, camera or motion.
The normal app planning and timing remain unchanged.
"""

import argparse
import csv
import json
import logging
import math
import statistics
import time
from pathlib import Path

import numpy as np

from hoop_guide.collision_geometry import check_robot_collision
from hoop_guide.collision_planning import CollisionScene
from hoop_guide.collision_planning import CollisionStats
from hoop_guide.estimation import TableMotion
from hoop_guide.logs import RUNS_DIR
from hoop_guide.logs import setup_logging
from hoop_guide.planning import HoopTurn
from hoop_guide.planning import NoJointConfigError
from hoop_guide.planning import Planning
from hoop_guide.planning import RodPlanner
from hoop_guide.planning import choose_hoop_turn
from hoop_guide.planning import plan_step
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig

_LOGGER = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    puzzle_choices = [*(item.value for item in Puzzle), "all"]
    parser.add_argument("--puzzle", choices=puzzle_choices, default="A1")
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--plate-x", type=float, default=0.45)
    parser.add_argument("--plate-y", type=float, default=0.0)
    parser.add_argument("--plate-top-z", type=float, default=PLATE_HEIGHT)
    parser.add_argument("--plate-heading-deg", type=float, default=0.0)
    parser.add_argument("--plate-omega-deg-s", type=float, default=0.0)
    parser.add_argument(
        "--seed-q-deg", type=float, nargs=6,
        default=[0.0, -90.0, 0.0, 0.0, 30.0, 0.0],
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help="Virtual IK reference angles; no physical joint state is read.",
    )
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    return parser


def _run(args: argparse.Namespace) -> Path:  # noqa: PLR0912, PLR0915
    """Plan a few real rod-path steps with and without collision filtering."""
    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive.")
    numbers = (
        args.plate_x, args.plate_y, args.plate_top_z,
        args.plate_heading_deg, args.plate_omega_deg_s, *args.seed_q_deg,
    )
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("All input numbers must be finite.")

    # Import here so --help and unit tests need no ctu_crs installation.
    from hoop_guide.hardware.robot import Robot  # noqa: PLC0415

    robot = Robot("crs93", is_real=False)
    planning = Planning(robot)
    run_dir = setup_logging(args.runs_dir)
    puzzles = list(Puzzle) if args.puzzle == "all" else [Puzzle(args.puzzle)]
    heading = math.radians(args.plate_heading_deg)
    plate_pose = PlatePose(args.plate_x, args.plate_y, heading)
    table_motion = TableMotion(
        center_x=plate_pose.x,
        center_y=plate_pose.y,
        angular_velocity=math.radians(args.plate_omega_deg_s),
        t_ref=0.0,
        pose_ref=plate_pose,
    )
    starting_angles = JointConfig(np.deg2rad(args.seed_q_deg))
    all_rows: list[dict[str, object]] = []
    summary: dict[str, object] = {
        "mode": "offline_real_ik_collision_diagnostics",
        "robot_moves": False,
        "controller_connected": False,
        "motion_model": "sampled_linear_joints_and_constant_plate_velocity",
        "sync_start": "search_handle_rotations_and_tilts_as_in_PuzzleMode",
        "puzzles": {},
    }
    _LOGGER.info(
        "Offline virtual CRS93. Puzzle=%s, plate=%s, omega=%.2f deg/s; "
        "max-steps=%d. No robot motion.",
        args.puzzle, plate_pose, args.plate_omega_deg_s, args.max_steps,
    )
    for puzzle in puzzles:
        planner = RodPlanner(puzzle, table_motion, args.plate_top_z)
        stats = CollisionStats()
        scene = CollisionScene(table_motion, args.plate_top_z, puzzle, stats)
        current_angles = starting_angles.copy()
        current_turn = HoopTurn()
        sent_time = 0.0  # Virtual clock, not time.monotonic().
        status = "CLEAR_IN_SAMPLES"
        reason = ""
        step_durations_ms: list[float] = []
        sync_started = time.perf_counter()
        sync_search_ms = 0.0
        try:
            # Match the real PuzzleMode start: allow alternative handle
            # rotations and tilts, and permit a larger first joint move.
            # A single zero-turn IK query incorrectly reports NO_SYNC for
            # poses that the real planner can reach with another hoop turn.
            current_turn, current_angles = choose_hoop_turn(
                planner,
                planning,
                0,
                sent_time,
                JointConfig(current_angles),
                previous_turn=current_turn,
                can_flip=True,
            )
            sync_search_ms = (time.perf_counter() - sync_started) * 1000
            _LOGGER.info(
                "puzzle=%s sync IK solved after %.1f ms; "
                "handle=%.1f deg, tilt=%.1f deg",
                puzzle.value,
                sync_search_ms,
                math.degrees(current_turn.handle_angle),
                math.degrees(current_turn.tilt),
            )
            sync_observation = check_robot_collision(
                current_angles, plate_pose, args.plate_top_z, puzzle
            )
            if sync_observation.is_collision:
                raise NoJointConfigError(
                    "Synchronization pose already intersects "
                    f"{sync_observation.obstacle} "
                    f"({sync_observation.body})."
                )
            for index in range(1, min(planner.point_count, args.max_steps + 1)):
                started = time.perf_counter()
                before_candidates = stats.candidates
                before_rejected = stats.rejected
                before_samples = stats.samples
                before_collision_ms = stats.total_ms
                try:
                    step = plan_step(
                        planner, planning, index, sent_time,
                        JointConfig(current_angles), hoop_turn=current_turn,
                        collision_scene=scene,
                    )
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    step_durations_ms.append(elapsed_ms)
                    all_rows.append({
                        "puzzle": puzzle.value, "path_index": index,
                        "virtual_sent_time_s": round(sent_time, 4),
                        "virtual_arrival_time_s": round(step.arrival_time, 4),
                        "status": "CLEAR_IN_SAMPLES",
                        "candidate_checks": (
                            stats.candidates - before_candidates
                        ),
                        "candidate_rejections": (
                            stats.rejected - before_rejected
                        ),
                        "samples_checked": stats.samples - before_samples,
                        "collision_compute_ms": round(
                            stats.total_ms - before_collision_ms, 2
                        ),
                        "step_planning_ms": round(elapsed_ms, 2),
                        "reason": "",
                    })
                    _LOGGER.info(
                        "puzzle=%s index=%d CLEAR_IN_SAMPLES; "
                        "virtual arrival=%.3f s; planning=%.1f ms; "
                        "candidates=%d rejected=%d collision=%.1f ms",
                        puzzle.value, index, step.arrival_time, elapsed_ms,
                        stats.candidates, stats.rejected, stats.total_ms,
                    )
                    sent_time = step.arrival_time
                    current_angles = JointConfig(step.joint_angles)
                    current_turn = step.hoop_turn
                except NoJointConfigError as error:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    status, reason = "NO_PLAN", str(error)
                    all_rows.append({
                        "puzzle": puzzle.value, "path_index": index,
                        "virtual_sent_time_s": round(sent_time, 4),
                        "virtual_arrival_time_s": "",
                        "status": status,
                        "candidate_checks": (
                            stats.candidates - before_candidates
                        ),
                        "candidate_rejections": (
                            stats.rejected - before_rejected
                        ),
                        "samples_checked": stats.samples - before_samples,
                        "collision_compute_ms": round(
                            stats.total_ms - before_collision_ms, 2
                        ),
                        "step_planning_ms": round(elapsed_ms, 2),
                        "reason": reason,
                    })
                    _LOGGER.warning(
                        "puzzle=%s index=%d NO_PLAN after %.1f ms: %s",
                        puzzle.value, index, elapsed_ms, reason,
                    )
                    break
        except NoJointConfigError as error:
            sync_search_ms = (time.perf_counter() - sync_started) * 1000
            status, reason = "NO_SYNC", str(error)
            _LOGGER.warning(
                "puzzle=%s NO_SYNC after %.1f ms: %s",
                puzzle.value, sync_search_ms, reason,
            )

        puzzle_summary = {
            "status": status,
            "reason": reason,
            "successful_steps": len(step_durations_ms),
            "sync_search_ms": round(sync_search_ms, 3),
            "candidate_checks": stats.candidates,
            "candidate_rejections": stats.rejected,
            "samples_checked": stats.samples,
            "collision_compute_ms": round(stats.total_ms, 3),
            "mean_step_planning_ms": (
                round(statistics.mean(step_durations_ms), 3)
                if step_durations_ms else None
            ),
        }
        cast_summary = summary["puzzles"]
        assert isinstance(cast_summary, dict)
        cast_summary[puzzle.value] = puzzle_summary
        print(
            f"{puzzle.value}: {status}; steps={len(step_durations_ms)}, "
            f"IK paths={stats.candidates}, rejected={stats.rejected}, "
            f"collision compute={stats.total_ms:.1f} ms"
        )

    fieldnames = [
        "puzzle", "path_index", "virtual_sent_time_s",
        "virtual_arrival_time_s", "status", "candidate_checks",
        "candidate_rejections", "samples_checked", "collision_compute_ms",
        "step_planning_ms", "reason",
    ]
    with (run_dir / "ik_collision_steps.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    (run_dir / "ik_collision_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Logs: {run_dir.resolve()}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    """Run offline IK filtering and save timing and rejection details."""
    _run(_parser().parse_args(argv))


if __name__ == "__main__":
    main()
