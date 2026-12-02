"""Run offline robot-vs-plate-and-rod collision benchmarks.

Usage: uv run python -m hoop_guide.collision_diagnostics --puzzle all
This module never connects to a robot, starts a camera or sends motion.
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

from hoop_guide.collision_geometry import COLLISION_MARGIN
from hoop_guide.collision_geometry import check_robot_collision
from hoop_guide.logs import setup_logging
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.plate import PlatePose
from hoop_guide.robot_geometry import joint_centers_and_flange
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig

_LOGGER = logging.getLogger(__name__)
_DEFAULT_START_DEG = (0.0, -20.0, 35.0, 0.0, 20.0, 0.0)
_DEFAULT_END_DEG = (15.0, -30.0, 65.0, 20.0, 30.0, 10.0)
_FK_POSITION_TOLERANCE = 0.002
_FK_ORIENTATION_TOLERANCE = math.radians(2.0)


def _parser() -> argparse.ArgumentParser:
    """Returns command-line options for offline collision measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--puzzle", default="all", choices=["all", *(p.value for p in Puzzle)],
        help="Rod model, or all five variants (default: all).",
    )
    parser.add_argument("--plate-x", type=float, default=0.45)
    parser.add_argument("--plate-y", type=float, default=0.0)
    parser.add_argument("--plate-heading-deg", type=float, default=0.0)
    parser.add_argument("--plate-top-z", type=float, default=PLATE_HEIGHT)
    parser.add_argument("--q-start-deg", nargs=6, type=float, default=_DEFAULT_START_DEG)
    parser.add_argument("--q-end-deg", nargs=6, type=float, default=_DEFAULT_END_DEG)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--check-fk", action="store_true",
        help="Compare URDF flange against virtual ctu_crs FK, if installed.",
    )
    return parser


def _fk_comparison(angles: JointConfig) -> dict[str, float] | None:
    """Checks URDF pose against ctu_crs using a virtual robot only."""
    try:
        from ctu_crs import CRS93  # noqa: PLC0415
    except ImportError:
        _LOGGER.warning("ctu_crs is unavailable: FK comparison skipped.")
        return None
    robot = CRS93(tty_dev=None)
    _, flange = joint_centers_and_flange(angles)
    reference = np.asarray(robot.fk(angles), dtype=np.float64)
    position_error = float(np.linalg.norm(flange[:3, 3] - reference[:3, 3]))
    relative_rotation = flange[:3, :3] @ reference[:3, :3].T
    cosine = float(np.clip((np.trace(relative_rotation) - 1.0) / 2, -1.0, 1.0))
    orientation_error = math.acos(cosine)
    _LOGGER.info(
        "URDF vs ctu_crs FK: position=%.2f mm, orientation=%.2f deg",
        position_error * 1000, math.degrees(orientation_error),
    )
    if (position_error > _FK_POSITION_TOLERANCE
            or orientation_error > _FK_ORIENTATION_TOLERANCE):
        _LOGGER.warning(
            "URDF and ctu_crs FK disagree. Diagnostic envelopes may be misplaced."
        )
    return {
        "position_error_mm": round(position_error * 1000, 4),
        "orientation_error_deg": round(math.degrees(orientation_error), 4),
    }


def _run(args: argparse.Namespace) -> Path:
    """Runs measurements and writes CSV, JSON and the standard project log."""
    if args.samples < 2 or args.repeat < 1:
        raise ValueError("--samples must be >= 2 and --repeat must be >= 1.")
    values = (
        args.plate_x, args.plate_y, args.plate_heading_deg,
        args.plate_top_z, *args.q_start_deg, *args.q_end_deg,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("All plate and joint parameters must be finite.")

    run_dir = setup_logging(args.runs_dir)
    plate = PlatePose(
        args.plate_x, args.plate_y, math.radians(args.plate_heading_deg)
    )
    start = JointConfig(np.deg2rad(args.q_start_deg))
    end = JointConfig(np.deg2rad(args.q_end_deg))
    puzzles = list(Puzzle) if args.puzzle == "all" else [Puzzle(args.puzzle)]
    _LOGGER.info("Offline only: no hardware, no trajectory selection, no motion.")
    _LOGGER.info(
        "Plate x=%.3f y=%.3f heading=%.2f deg top_z=%.3f m; "
        "collision margin=%.1f mm",
        plate.x, plate.y, args.plate_heading_deg, args.plate_top_z,
        COLLISION_MARGIN * 1000,
    )
    _LOGGER.info(
        "Synthetic q_start=%s deg, q_end=%s deg; samples=%d, repeats=%d",
        args.q_start_deg, args.q_end_deg, args.samples, args.repeat,
    )
    fk_comparison = _fk_comparison(start) if args.check_fk else None
    csv_file = run_dir / "collision_checks.csv"
    summary_file = run_dir / "collision_summary.json"
    fieldnames = [
        "puzzle", "repeat", "sample", "fraction",
        *(f"q{i}_deg" for i in range(1, 7)),
        "status", "body", "obstacle", "clearance_mm", "duration_ms",
    ]
    summary: dict[str, object] = {
        "mode": "diagnostic_only",
        "robot_moves": False,
        "geometry_model": "supplied_URDF_joint_origins_and_measured_envelopes",
        "plate": {
            "x_m": plate.x, "y_m": plate.y,
            "heading_deg": args.plate_heading_deg,
            "top_z_m": args.plate_top_z,
        },
        "margin_mm": COLLISION_MARGIN * 1000,
        "fk_comparison": fk_comparison,
        "results": {},
    }
    with csv_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for puzzle in puzzles:
            timings_ms: list[float] = []
            collision_count = 0
            for repeat in range(args.repeat):
                for index, fraction in enumerate(np.linspace(0.0, 1.0, args.samples)):
                    joint_config = JointConfig(start + float(fraction) * (end - start))
                    started = time.perf_counter()
                    result = check_robot_collision(
                        joint_config, plate, args.plate_top_z, puzzle
                    )
                    duration_ms = 1000 * (time.perf_counter() - started)
                    timings_ms.append(duration_ms)
                    collision_count += int(result.is_collision)
                    status = "COLLISION" if result.is_collision else "CLEAR"
                    row = {
                        "puzzle": puzzle.value, "repeat": repeat, "sample": index,
                        "fraction": round(float(fraction), 6),
                        **{
                            f"q{axis + 1}_deg": round(float(angle), 4)
                            for axis, angle in enumerate(np.rad2deg(joint_config))
                        },
                        "status": status, "body": result.body,
                        "obstacle": result.obstacle,
                        "clearance_mm": round(result.clearance_m * 1000, 3),
                        "duration_ms": round(duration_ms, 3),
                    }
                    writer.writerow(row)
                    _LOGGER.info(
                        "puzzle=%s sample=%d/%d status=%s nearest=%s/%s "
                        "clearance=%.2f mm duration=%.2f ms",
                        puzzle.value, index + 1, args.samples, status,
                        result.body, result.obstacle,
                        result.clearance_m * 1000, duration_ms,
                    )
            p95_ms = float(np.percentile(timings_ms, 95))
            result_summary = {
                "checks": len(timings_ms),
                "collision_checks": collision_count,
                "mean_ms": round(statistics.mean(timings_ms), 3),
                "median_ms": round(statistics.median(timings_ms), 3),
                "p95_ms": round(p95_ms, 3),
                "max_ms": round(max(timings_ms), 3),
                "total_ms": round(sum(timings_ms), 3),
            }
            results = summary["results"]
            assert isinstance(results, dict)
            results[puzzle.value] = result_summary
            _LOGGER.info("SUMMARY %s: %s", puzzle.value, result_summary)
            print(
                f"{puzzle.value}: {result_summary['checks']} checks, "
                f"{collision_count} with detected collision, "
                f"median={result_summary['median_ms']} ms, "
                f"p95={result_summary['p95_ms']} ms"
            )
    summary_file.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Logs: {run_dir.resolve()}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    """Runs an offline benchmark from command-line arguments."""
    arguments = _parser().parse_args(argv)
    _run(arguments)


if __name__ == "__main__":
    main()
