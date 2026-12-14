"""Two-height pinhole projection calibration for the plane of the markers.

The calibration target is the measured center of the hoop. Nine corresponding
XY positions are captured at each of two distinct safe Z heights. No robot
motion is issued by this module.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from hoop_guide.calibration import CALIBRATION_POINT_COUNT
from hoop_guide.plate import MARKER_SIZE
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.plate import estimate_marker_plate_poses
from hoop_guide.types import Homography
from hoop_guide.types import Point3D
from hoop_guide.vision import Frame
from hoop_guide.vision import image_to_plane

HEIGHT_POINT_COUNT = 2 * CALIBRATION_POINT_COUNT
HEIGHT_LEVEL_TOLERANCE = 0.004  # [m], within a single calibration plane
HEIGHT_SEPARATION_MIN = 0.04  # [m]
MATCHING_XY_TOLERANCE = 0.005  # [m]
MAX_HEIGHT_CALIBRATION_RMS = 0.002  # [m]
MARKER_SIZE_TOLERANCE = 0.003  # [m]
MARKER_CENTER_TOLERANCE = 0.003  # [m]


@dataclasses.dataclass(frozen=True)
class MarkerValidation:
    """Result of checking both marker measurements in the target plane."""

    marker_1_side: float
    marker_2_side: float
    center_difference: float

    @property
    def is_valid(self) -> bool:
        """Whether the measured markers are consistent with their model."""
        return (
            abs(self.marker_1_side - MARKER_SIZE) <= MARKER_SIZE_TOLERANCE
            and abs(self.marker_2_side - MARKER_SIZE) <= MARKER_SIZE_TOLERANCE
            and self.center_difference <= MARKER_CENTER_TOLERANCE
        )


def _normalize_points(
    points: NDArray[np.float64], radius: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalizes Euclidean points to zero mean and target RMS radius."""
    center = points.mean(axis=0)
    deviations = points - center
    rms_radius = float(np.sqrt(np.mean(np.sum(deviations**2, axis=1))))
    if rms_radius < 1e-10:
        raise ValueError("Calibration points do not span enough positions.")
    scale = radius / rms_radius
    transform = np.eye(points.shape[1] + 1)
    transform[:-1, :-1] *= scale
    transform[:-1, -1] = -scale * center
    homogeneous = np.column_stack((points, np.ones(len(points))))
    normalized = (transform @ homogeneous.T).T
    return normalized, transform


def estimate_projection(
    image_points: NDArray[np.float64],
    world_points: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fits a 3x4 pinhole camera projection from noncoplanar pixel/XYZ pairs.

    The observations are normalized before homogeneous least squares.
    The calibration does not estimate or correct lens distortion.
    """
    if (
        image_points.shape != (HEIGHT_POINT_COUNT, 2)
        or world_points.shape != (HEIGHT_POINT_COUNT, 3)
        or not np.isfinite(image_points).all()
        or not np.isfinite(world_points).all()
    ):
        raise ValueError("Expected 18 finite image/XYZ calibration pairs.")
    pixels, pixel_transform = _normalize_points(image_points, np.sqrt(2.0))
    world, world_transform = _normalize_points(world_points, np.sqrt(3.0))
    equations = np.zeros((2 * len(world), 12), dtype=np.float64)
    for index, (world_point, pixel_point) in enumerate(
        zip(world, pixels, strict=True)
    ):
        equations[2 * index, :4] = world_point
        equations[2 * index, 8:] = -pixel_point[0] * world_point
        equations[2 * index + 1, 4:8] = world_point
        equations[2 * index + 1, 8:] = -pixel_point[1] * world_point
    _, singular_values, right_vectors = np.linalg.svd(equations)
    if singular_values[-2] < 1e-7:
        raise ValueError("Calibration camera geometry is degenerate.")
    projection = (
        np.linalg.inv(pixel_transform)
        @ right_vectors[-1].reshape(3, 4)
        @ world_transform
    )
    if not np.isfinite(projection).all():
        raise ValueError("Projection calibration contains invalid values.")
    return projection


def homography_at_height(
    projection: NDArray[np.float64], height: float
) -> Homography:
    """Creates pixel-to-robot-XY homography for the given constant Z [m]."""
    plane_to_image = np.column_stack((
        projection[:, 0],
        projection[:, 1],
        projection[:, 2] * height + projection[:, 3],
    ))
    if np.linalg.matrix_rank(plane_to_image) < 3:
        raise ValueError("Target height gives a singular camera projection.")
    image_to_world = np.linalg.inv(plane_to_image)
    if abs(image_to_world[2, 2]) < 1e-10:
        raise ValueError("Target plane cannot be normalized.")
    image_to_world /= image_to_world[2, 2]
    return Homography(image_to_world)


class HeightCalibrationSession:
    """Collects nine measured XY/hoop-center pairs at each of two Z levels."""

    def __init__(self) -> None:
        self._image_points: list[tuple[float, float]] = []
        self._hoop_positions: list[list[float]] = []

    @property
    def point_count(self) -> int:
        """Total number of accepted point pairs."""
        return len(self._image_points)

    @property
    def is_complete(self) -> bool:
        """Whether both nine-point levels have been recorded."""
        return self.point_count == HEIGHT_POINT_COUNT

    def record(self, pixel: tuple[float, float], position: Point3D) -> None:
        """Records one correspondence, requiring two matched level grids."""
        if self.is_complete:
            raise ValueError("Both height levels are already complete.")
        if not np.isfinite(pixel).all() or not np.isfinite(position).all():
            raise ValueError("Calibration positions must be finite.")
        index = self.point_count
        if index < CALIBRATION_POINT_COUNT:
            if (
                index > 0
                and abs(position[2] - self._hoop_positions[0][2])
                > HEIGHT_LEVEL_TOLERANCE
            ):
                raise ValueError(
                    "First nine points must have the same Z height"
                    " (within 4 mm)."
                )
        else:
            first_level = self._hoop_positions[0][2]
            second_level = (
                float(position[2])
                if index == CALIBRATION_POINT_COUNT
                else self._hoop_positions[CALIBRATION_POINT_COUNT][2]
            )
            if abs(second_level - first_level) < HEIGHT_SEPARATION_MIN:
                raise ValueError(
                    "Second level must differ by at least 40 mm in Z."
                )
            if abs(position[2] - second_level) > HEIGHT_LEVEL_TOLERANCE:
                raise ValueError(
                    "Second nine points must have the same Z height"
                    " (within 4 mm)."
                )
            xy_original = np.asarray(
                self._hoop_positions[index - CALIBRATION_POINT_COUNT][:2]
            )
            if (
                np.linalg.norm(np.asarray(position[:2]) - xy_original)
                > MATCHING_XY_TOLERANCE
            ):
                raise ValueError(
                    "Second-level XY must match the corresponding"
                    " first-level point within 5 mm."
                )
        self._image_points.append((float(pixel[0]), float(pixel[1])))
        self._hoop_positions.append([float(value) for value in position])

    def solve(self) -> tuple[Homography, float]:
        """Fits 3D projection and maps marker-plane pixels to robot XY."""
        if not self.is_complete:
            raise ValueError(
                "Record all 18 points before calculating calibration."
            )
        image_points = np.asarray(self._image_points, dtype=np.float64)
        world_points = np.asarray(self._hoop_positions, dtype=np.float64)
        projection = estimate_projection(image_points, world_points)
        projections = (
            np.column_stack((world_points, np.ones(len(world_points))))
            @ projection.T
        )
        if np.any(np.abs(projections[:, 2]) < 1e-10):
            raise ValueError("Invalid camera projection denominators.")
        pixel_residuals = (
            projections[:, :2] / projections[:, 2, None] - image_points
        )
        pixel_rms = float(np.sqrt(np.mean(np.sum(pixel_residuals**2, axis=1))))
        # Metric XY residuals at the measured heights.
        residuals: list[float] = []
        for image_point, world_point in zip(
            image_points, world_points, strict=True
        ):
            plane_h = homography_at_height(projection, float(world_point[2]))
            projected_xy = image_to_plane(
                image_point.reshape(1, 2), plane_h
            )[0]
            residuals.append(
                float(np.linalg.norm(projected_xy - world_point[:2]))
            )
        metric_rms = float(np.sqrt(np.mean(np.square(residuals))))
        if (
            not np.isfinite(pixel_rms)
            or metric_rms > MAX_HEIGHT_CALIBRATION_RMS
        ):
            raise ValueError(
                f"3D calibration RMS {metric_rms * 1000:.2f} mm exceeds "
                f"{MAX_HEIGHT_CALIBRATION_RMS * 1000:.1f} mm; not activated."
            )
        return homography_at_height(projection, PLATE_HEIGHT), metric_rms

    def save_points(self, path: Path) -> None:
        """Saves all recorded calibration points to the current run folder."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as output:
            json.dump({
                "image_points_px": self._image_points,
                "hoop_positions_robot_m": self._hoop_positions,
                "target_marker_plane_z_m": PLATE_HEIGHT,
                "description": "Two nine-point grids at different hoop heights",
            }, output, indent=2)


def validate_markers(
    frame: Frame, homography: Homography
) -> MarkerValidation | None:
    """Checks measured marker sizes and disagreement of their plate centers."""
    markers = {
        marker.marker_id: marker
        for marker in frame.markers
        if marker.marker_id in (1, 2)
    }
    if len(markers) != 2:
        return None
    sizes = []
    for marker_id in (1, 2):
        marker_corners = image_to_plane(markers[marker_id].corners, homography)
        sides = np.linalg.norm(
            marker_corners - np.roll(marker_corners, -1, axis=0), axis=1
        )
        sizes.append(float(np.mean(sides)))
    estimates = dict(estimate_marker_plate_poses(frame.markers, homography))
    difference = float(
        np.hypot(
            estimates[1].x - estimates[2].x,
            estimates[1].y - estimates[2].y,
        )
    )
    return MarkerValidation(sizes[0], sizes[1], difference)
