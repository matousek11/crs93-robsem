"""Benchmark sampled collision checks for a whole joint-space transition.

Usage: uv run python -m hoop_guide.collision_transition_diagnostics
This diagnostic never connects to robot hardware or moves the robot.
"""

import argparse
import csv
import json
import logging
import math
import statistics
from pathlib import Path

import numpy as np

from hoop_guide.collision_geometry import COLLISION_MARGIN
from hoop_guide.collision_transition import TransitionReport
from hoop_guide.collision_transition import check_transition
from hoop_guide.logs import setup_logging
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig

_LOGGER = logging.getLogger(__name__)

# Demonstrates clear endpoints with an interior rod collision in puzzle A1.
# These synthetic angles are not intended as robot commands.
_DEFAULT_START_DEG = (-60.0, -90.0, 0.0, 0.0, 0.0, 0.0)
_DEFAULT_END_DEG = (60.0, -90.0, 0.0, 0.0, 0.0, 0.0)


def _parser() -> argparse.ArgumentParser:
    """Parse options for a virtual transition benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--puzzle", default="A1", choices=["all", *(p.value for p in Puzzle)],
    )
    parser.add_argument("--plate-x", type=float, default=0.45)
    parser.add_argument("--plate-y", type=float, default=0.0)
    parser.add_argument("--plate-heading-deg", type=float, default=0.0)
    parser.add_argument("--plate-top-z", type=float, default=PLATE_HEIGHT)
    parser.add_argument("--q-start-deg", nargs=6, type=float, default=_DEFAULT_START_DEG)
    parser.add_argument("--q-end-deg", nargs=6, type=float, default=_DEFAULT_END_DEG)
    parser.add_argument("--samples", type=int, default=61)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--duration-s", type=float, default=1.0)
    parser.add_argument("--plate-omega-deg-s", type=float, default=0.0)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    return parser


def _result_status(report: TransitionReport) -> str:
    """Return a short classification of the sampled transition."""
    if report.is_interior_only_collision:
        return "INTERIOR_COLLISION"
    if report.first_collision is not None:
        return "COLLISION"
    return "CLEAR_IN_SAMPLES"


def _run(args: argparse.Namespace) -> Path:
    """Benchmark selected puzzle variants and write the standard run logs."""
    if args.samples < 2 or args.repeat < 1:
        raise ValueError("--samples must be >= 2 and --repeat must be >= 1.")
    values = (
        args.plate_x, args.plate_y, args.plate_heading_deg,
        args.plate_top_z, args.duration_s, args.plate_omega_deg_s,
        *args.q_start_deg, *args.q_end_deg,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("All input numbers must be finite.")
    if args.duration_s < 0:
        raise ValueError("--duration-s must be nonnegative.")

    plate = PlatePose(
        args.plate_x, args.plate_y, math.radians(args.plate_heading_deg)
    )
    start = JointConfig(np.deg2rad(args.q_start_deg))
    end = JointConfig(np.deg2rad(args.q_end_deg))
    puzzles = list(Puzzle) if args.puzzle == "all" else [Puzzle(args.puzzle)]
    run_dir = setup_logging(args.runs_dir)
    _LOGGER.info("Offline transition diagnostic: no hardware or motion commands.")
    _LOGGER.info(
        "Synthetic q_start=%s deg; q_end=%s deg; samples=%d; repeats=%d; "
        "virtual duration=%.3f s; plate omega=%.3f deg/s; margin=%.1f mm",
        args.q_start_deg, args.q_end_deg, args.samples, args.repeat,
        args.duration_s, args.plate_omega_deg_s, COLLISION_MARGIN * 1000,
    )
    _LOGGER.info(
        "Plate x=%.3f m; y=%.3f m; top_z=%.3f m; heading=%.2f deg",
        plate.x, plate.y, args.plate_top_z, args.plate_heading_deg,
    )
    max_angle_step_deg = (
        max(abs(float(angle)) for angle in np.subtract(
            args.q_end_deg, args.q_start_deg
        )) / (args.samples - 1)
    )
    if max_angle_step_deg > 5.0:
        _LOGGER.warning(
            "Joint sampling step %.2f deg exceeds 5 deg: "
            "short collisions can be missed.", max_angle_step_deg,
        )

    csv_file = run_dir / "transition_checks.csv"
    summary_file = run_dir / "transition_summary.json"
    fieldnames = [
        "puzzle", "repeat", "sample", "fraction", "virtual_time_s",
        "plate_heading_deg", *(f"q{i}_deg" for i in range(1, 7)),
        "status", "body", "obstacle", "clearance_mm", "duration_ms",
    ]
    summary: dict[str, object] = {
        "mode": "diagnostic_only_transition",
        "robot_moves": False,
        "motion_model": "linear_joint_interpolation_and_constant_plate_angular_speed",
        "samples_per_transition": args.samples,
        "repeats": args.repeat,
        "joint_sampling_step_deg_max": round(max_angle_step_deg, 4),
        "virtual_duration_s": args.duration_s,
        "plate_omega_deg_s": args.plate_omega_deg_s,
        "q_start_deg": list(args.q_start_deg),
        "q_end_deg": list(args.q_end_deg),
        "plate": {
            "x_m": plate.x, "y_m": plate.y,
            "heading_deg": args.plate_heading_deg,
            "top_z_m": args.plate_top_z,
        },
        "margin_mm": COLLISION_MARGIN * 1000,
        "results": {},
    }

    with csv_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for puzzle in puzzles:
            total_times_ms: list[float] = []
            check_times_ms: list[float] = []
            reference_report: TransitionReport | None = None
            for repetition in range(args.repeat):
                report = check_transition(
                    start, end, plate, args.plate_top_z, puzzle,
                    samples=args.samples,
                    duration_s=args.duration_s,
                    plate_angular_velocity_rad_s=math.radians(
                        args.plate_omega_deg_s
                    ),
                )
                if reference_report is None:
                    reference_report = report
                total_times_ms.append(report.total_duration_ms)
                for sample in report.samples:
                    observation = sample.observation
                    check_times_ms.append(sample.duration_ms)
                    writer.writerow({
                        "puzzle": puzzle.value,
                        "repeat": repetition,
                        "sample": sample.index,
                        "fraction": round(sample.fraction, 6),
                        "virtual_time_s": round(sample.simulated_time_s, 6),
                        "plate_heading_deg": round(
                            math.degrees(sample.plate_heading_rad), 4
                        ),
                        **{
                            f"q{axis + 1}_deg": round(float(angle), 4)
                            for axis, angle in enumerate(
                                np.rad2deg(sample.joint_config)
                            )
                        },
                        "status": (
                            "COLLISION" if observation.is_collision else "CLEAR"
                        ),
                        "body": observation.body,
                        "obstacle": observation.obstacle,
                        "clearance_mm": round(observation.clearance_m * 1000, 3),
                        "duration_ms": round(sample.duration_ms, 3),
                    })
                first_collision = report.first_collision
                if first_collision is not None:
                    _LOGGER.info(
                        "puzzle=%s repeat=%d %s; first collision at %.1f%% "
                        "(virtual t=%.3f s): %s/%s clearance=%.2f mm; "
                        "total check time=%.2f ms",
                        puzzle.value, repetition, _result_status(report),
                        first_collision.fraction * 100,
                        first_collision.simulated_time_s,
                        first_collision.observation.body,
                        first_collision.observation.obstacle,
                        first_collision.observation.clearance_m * 1000,
                        report.total_duration_ms,
                    )
                else:
                    _LOGGER.info(
                        "puzzle=%s repeat=%d CLEAR_IN_SAMPLES; "
                        "total check time=%.2f ms",
                        puzzle.value, repetition, report.total_duration_ms,
                    )

            assert reference_report is not None
            first = reference_report.first_collision
            result_summary = {
                "status": _result_status(reference_report),
                "start_clear": reference_report.is_start_clear,
                "end_clear": reference_report.is_end_clear,
                "interior_only_collision": (
                    reference_report.is_interior_only_collision
                ),
                "collision_samples": sum(
                    sample.observation.is_collision
                    for sample in reference_report.samples
                ),
                "first_collision_fraction": (
                    round(first.fraction, 6) if first is not None else None
                ),
                "first_collision_body": (
                    first.observation.body if first is not None else None
                ),
                "first_collision_obstacle": (
                    first.observation.obstacle if first is not None else None
                ),
                "mean_total_ms": round(statistics.mean(total_times_ms), 3),
                "median_total_ms": round(statistics.median(total_times_ms), 3),
                "p95_total_ms": round(float(np.percentile(total_times_ms, 95)), 3),
                "max_total_ms": round(max(total_times_ms), 3),
                "mean_check_ms": round(statistics.mean(check_times_ms), 3),
                "p95_check_ms": round(float(np.percentile(check_times_ms, 95)), 3),
            }
            results = summary["results"]
            assert isinstance(results, dict)
            results[puzzle.value] = result_summary
            print(
                f"{puzzle.value}: {result_summary['status']} "
                f"(start={'CLEAR' if result_summary['start_clear'] else 'COLLISION'}, "
                f"end={'CLEAR' if result_summary['end_clear'] else 'COLLISION'}), "
                f"first collision at {result_summary['first_collision_fraction']}, "
                f"median transition check={result_summary['median_total_ms']} ms"
            )

    summary_file.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Logs: {run_dir.resolve()}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    """Execute offline transition diagnostics from the command line."""
    arguments = _parser().parse_args(argv)
    _run(arguments)


if __name__ == "__main__":
    main()
