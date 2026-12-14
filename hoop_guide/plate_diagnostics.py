"""Camera-only test of plate markers, geometry and angular velocity.

The diagnostic deliberately does not change the plate pose or motion used by
PuzzleMode. It never commands robot motion.
"""

import csv
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from hoop_guide.camera_stream import CameraStream
from hoop_guide.plate import MARKER_SIZE
from hoop_guide.plate import estimate_marker_plate_poses
from hoop_guide.plate import estimate_plate_pose
from hoop_guide.types import Homography
from hoop_guide.ui import UserInterface
from hoop_guide.vision import Frame
from hoop_guide.vision import MarkerDetection
from hoop_guide.vision import image_to_plane

logger = logging.getLogger(__name__)

DIAGNOSTIC_FILE_NAME = "plate_diagnostics.csv"
STATIONARY_SECONDS = 15.0
ROTATING_SECONDS = 40.0
POLL_PERIOD = 0.04
ROTATION_SETTLE_SECONDS = 3.0

FIELDS = (
    "phase", "elapsed_s", "frame_time_monotonic_s", "frame_age_ms",
    "image_width_px", "image_height_px", "known_marker_ids",
    "plate_x_mm", "plate_y_mm", "plate_heading_deg",
    "marker_1_u_px", "marker_1_v_px", "marker_1_side_px",
    "marker_1_projected_side_mm",
    "marker_1_x_mm", "marker_1_y_mm", "marker_1_heading_deg",
    "marker_2_u_px", "marker_2_v_px", "marker_2_side_px",
    "marker_2_projected_side_mm",
    "marker_2_x_mm", "marker_2_y_mm", "marker_2_heading_deg",
    "inter_marker_dx_mm", "inter_marker_dy_mm", "inter_marker_mm",
    "inter_marker_dx_plate_mm", "inter_marker_dy_plate_mm",
    "inter_marker_heading_deg",
)

CsvValue = str | int | float | None
Row = dict[str, CsvValue]


def _marker_pixels(marker: MarkerDetection) -> tuple[float, float, float]:
    """Returns image center and average side length of one marker [px]."""
    corners = marker.corners
    side_lengths = np.linalg.norm(
        corners - np.roll(corners, -1, axis=0), axis=1
    )
    center = corners.mean(axis=0)
    return float(center[0]), float(center[1]), float(side_lengths.mean())


def frame_record(
    frame: Frame, homography: Homography, phase: str, phase_start: float,
    now: float,
) -> Row:
    """Returns CSV fields for one frame without modifying any measurement."""
    row: Row = {field: None for field in FIELDS}
    row.update({
        "phase": phase,
        "elapsed_s": frame.timestamp - phase_start,
        "frame_time_monotonic_s": frame.timestamp,
        "frame_age_ms": 1000.0 * max(0.0, now - frame.timestamp),
        "image_width_px": frame.image.shape[1],
        "image_height_px": frame.image.shape[0],
    })
    known = {marker.marker_id: marker for marker in frame.markers
             if marker.marker_id in (1, 2)}
    row["known_marker_ids"] = ",".join(str(i) for i in sorted(known))
    estimates = dict(estimate_marker_plate_poses(frame.markers, homography))
    for marker_id, marker in known.items():
        u, v, side = _marker_pixels(marker)
        pose = estimates[marker_id]
        mapped = image_to_plane(marker.corners, homography)
        projected_side = float(np.linalg.norm(
            mapped - np.roll(mapped, -1, axis=0), axis=1).mean())
        prefix = f"marker_{marker_id}_"
        row.update({
            prefix + "u_px": u,
            prefix + "v_px": v,
            prefix + "side_px": side,
            prefix + "projected_side_mm": 1000.0 * projected_side,
            prefix + "x_mm": 1000.0 * pose.x,
            prefix + "y_mm": 1000.0 * pose.y,
            prefix + "heading_deg": math.degrees(pose.heading),
        })
    fused = estimate_plate_pose(frame.markers, homography)
    if fused is not None:
        row.update({
            "plate_x_mm": 1000.0 * fused.x,
            "plate_y_mm": 1000.0 * fused.y,
            "plate_heading_deg": math.degrees(fused.heading),
        })
    if 1 in estimates and 2 in estimates and fused is not None:
        first, second = estimates[1], estimates[2]
        dx = first.x - second.x
        dy = first.y - second.y
        c, s = math.cos(fused.heading), math.sin(fused.heading)
        row.update({
            "inter_marker_dx_mm": dx * 1000.0,
            "inter_marker_dy_mm": dy * 1000.0,
            "inter_marker_mm": 1000.0 * math.hypot(dx, dy),
            "inter_marker_dx_plate_mm": 1000.0 * (c * dx + s * dy),
            "inter_marker_dy_plate_mm": 1000.0 * (-s * dx + c * dy),
            "inter_marker_heading_deg": math.degrees(math.remainder(
                first.heading - second.heading, 2 * math.pi)),
        })
    return row


def _values(rows: list[Row], field: str) -> np.ndarray:
    return np.asarray([float(value) for row in rows
                       if (value := row[field]) is not None], dtype=float)


def _fit_speed(
    rows: list[Row], field: str, *, skip: float
) -> tuple[float, float] | None:
    """Fits heading versus time; returns angular speed and RMS residual."""
    pairs = [(float(row["elapsed_s"]), math.radians(float(row[field])))
             for row in rows if row[field] is not None
             and float(row["elapsed_s"]) >= skip]
    if len(pairs) < 8 or pairs[-1][0] - pairs[0][0] < 5.0:
        return None
    times = np.asarray([pair[0] for pair in pairs], dtype=float)
    headings = np.unwrap(np.asarray([pair[1] for pair in pairs], dtype=float))
    coefficients = np.polyfit(times - times[0], headings, 1)
    residuals = headings - np.polyval(coefficients, times - times[0])
    root_mean_square = np.sqrt(np.mean(residuals**2))
    return float(coefficients[0]), float(np.degrees(root_mean_square))


def summarize_phase(phase: str, rows: list[Row]) -> list[str]:
    """Summarizes visibility, disagreement, jitter and independent speeds."""
    if not rows:
        return [f"Plate diagnostics {phase}: no camera frames received."]
    total = len(rows)
    both = sum(row["known_marker_ids"] == "1,2" for row in rows)
    none = sum(row["known_marker_ids"] == "" for row in rows)
    delta = _values(rows, "inter_marker_mm")
    message = (f"Plate diagnostics {phase}: {total} frames, both markers "
               f"{100 * both / total:.1f}%, neither {100 * none / total:.1f}%")
    if delta.size:
        message += (f", inter-marker median {np.median(delta):.2f} mm, "
                    f"p95 {np.percentile(delta, 95):.2f} mm")
        dx = _values(rows, "inter_marker_dx_plate_mm")
        dy = _values(rows, "inter_marker_dy_plate_mm")
        message += (f", mean delta in PLATE axes "
                    f"({dx.mean():+.2f}, {dy.mean():+.2f}) mm")
    messages = [message + "."]
    for marker_id in (1, 2):
        side = _values(rows, f"marker_{marker_id}_projected_side_mm")
        if side.size:
            messages.append(
                f"Plate diagnostics {phase}: marker {marker_id} mapped side "
                f"median {np.median(side):.2f} mm (nominal "
                f"{MARKER_SIZE * 1000:.1f} mm)."
            )
    if phase == "stationary":
        # This is spread of the measured center, not calibrated accuracy.
        for name in ("plate", "marker_1", "marker_2"):
            x, y = _values(rows, f"{name}_x_mm"), _values(rows, f"{name}_y_mm")
            if x.size > 2 and y.size > 2:
                rms = math.hypot(float(x.std()), float(y.std()))
                messages.append(f"Plate diagnostics stationary: {name} "
                                f"center jitter RMS {rms:.2f} mm.")
    else:
        for name in ("plate", "marker_1", "marker_2"):
            result = _fit_speed(rows, f"{name}_heading_deg",
                                skip=ROTATION_SETTLE_SECONDS)
            if result is not None:
                speed, rms_deg = result
                messages.append(f"Plate diagnostics rotating: {name} "
                                f"omega {speed:+.6f} rad/s, "
                                f"heading fit RMS {rms_deg:.2f} deg.")
    return messages


class PlateDiagnostics:
    """A camera-only menu action recording stationary and rotating tests.

    Args:
        stream: Already running background camera stream.
        homography: Current image-to-robot-plane matrix.
        run_dir: This run's log folder.
        ui: Console for instructions and concise summaries.
        clock: Monotonic clock, injectable for unit tests.
        sleep: Sleep function, injectable for unit tests.
    """

    def __init__(
        self, stream: CameraStream, homography: Homography | None,
        run_dir: Path, ui: UserInterface, *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._stream = stream
        self._homography = homography
        self._run_dir = run_dir
        self._ui = ui
        self._clock = clock
        self._sleep = sleep

    def run(self) -> None:
        """Records two phases and writes CSV plus app.log summaries.

        Only reads existing camera frames; it sends no commands to the robot.
        The operator controls the rotating plate between the two phases.
        """
        if self._homography is None:
            self._ui.warning("Plate diagnostics needs config/homography.json.")
            logger.warning(
                "Plate diagnostics: missing homography, not started."
            )
            return
        self._ui.confirm(
            "Stop the TABLE; keep both ArUco markers visible. "
            "Press Enter for a 15 s stationary-camera test..."
        )
        path = self._run_dir / DIAGNOSTIC_FILE_NAME
        self._run_dir.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            self._record_phase("stationary", STATIONARY_SECONDS, writer)
            self._ui.confirm(
                "Now START the table rotating, keep the robot still, "
                "and press Enter for a 40 s rotation test..."
            )
            self._record_phase("rotating", ROTATING_SECONDS, writer)
        logger.info("Plate diagnostics CSV saved to %s.", path)
        self._ui.info(f"Plate diagnostics saved to {path} (also app.log).")

    def _record_phase(
        self, phase: str, duration: float, writer: csv.DictWriter[str],
    ) -> None:
        start = self._clock()
        last_frame_time: float | None = None
        rows: list[Row] = []
        logger.info("Plate diagnostics %s: recording %.0f s.", phase, duration)
        while self._clock() - start < duration:
            frame = self._stream.latest
            if frame is not None and frame.timestamp != last_frame_time:
                last_frame_time = frame.timestamp
                if frame.timestamp >= start:
                    assert self._homography is not None
                    row = frame_record(
                        frame, self._homography, phase, start, self._clock())
                    writer.writerow(row)
                    rows.append(row)
            self._sleep(POLL_PERIOD)
        for message in summarize_phase(phase, rows):
            logger.info(message)
            self._ui.info(message)
