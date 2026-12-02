"""Bounded camera phase correction for a table rotating at constant speed.

This reduces phase drift; it does not estimate motor/controller latency and is
not a safety system. Outliers never silently replace the motion model.
"""

import dataclasses
import math

from hoop_guide.estimation import TableMotion
from hoop_guide.plate import PlatePose
from hoop_guide.run_check import get_plate_error

PHASE_GAIN = 0.35
MAX_PHASE_CORRECTION = math.radians(1.0)
MAX_HEADING_RESIDUAL = math.radians(8.0)
MAX_CENTER_RESIDUAL = 0.02  # m; large mismatch may be bad calibration


@dataclasses.dataclass(frozen=True)
class PhaseCorrection:
    """Result of one camera observation; invalid observations are rejected."""

    motion: TableMotion
    center_error: float
    heading_error: float
    accepted: bool


def correct_phase(
    motion: TableMotion, measured: PlatePose, exposure_time: float
) -> PhaseCorrection:
    """Apply a small, bounded heading correction around the measured turn axis.

    The center of rotation and angular velocity stay fixed. A large mismatch
    makes the observation invalid rather than causing the target to jump.
    """
    predicted = motion.predict(exposure_time)
    center_error, heading_error = get_plate_error(measured, predicted)
    if (
        not all(math.isfinite(value) for value in (
            center_error, heading_error, exposure_time
        ))
        or center_error > MAX_CENTER_RESIDUAL
        or abs(heading_error) > MAX_HEADING_RESIDUAL
    ):
        return PhaseCorrection(motion, center_error, heading_error, False)
    delta = max(
        -MAX_PHASE_CORRECTION,
        min(MAX_PHASE_CORRECTION, PHASE_GAIN * heading_error),
    )
    cosine, sine = math.cos(delta), math.sin(delta)
    dx = predicted.x - motion.center_x
    dy = predicted.y - motion.center_y
    corrected = PlatePose(
        motion.center_x + cosine * dx - sine * dy,
        motion.center_y + sine * dx + cosine * dy,
        predicted.heading + delta,
    )
    return PhaseCorrection(
        dataclasses.replace(
            motion, pose_ref=corrected, t_ref=exposure_time
        ),
        center_error,
        heading_error,
        True,
    )
