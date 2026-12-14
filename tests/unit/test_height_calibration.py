"""Synthetic regression tests for two-height camera calibration."""

import time

import numpy as np
import pytest

from hoop_guide.height_calibration import HEIGHT_POINT_COUNT
from hoop_guide.height_calibration import HeightCalibrationSession
from hoop_guide.height_calibration import validate_markers
from hoop_guide.plate import MARKER_CENTERS
from hoop_guide.plate import MARKER_SIZE
from hoop_guide.plate import PLATE_HEIGHT
from hoop_guide.types import Image
from hoop_guide.types import PixelPoints
from hoop_guide.types import Point3D
from hoop_guide.vision import Frame
from hoop_guide.vision import MarkerDetection
from hoop_guide.vision import image_to_plane

_CAMERA = np.array([
    [850.0, 17.0, 130.0, 630.0],
    [12.0, 800.0, 110.0, 470.0],
    [0.07, -0.02, 0.28, 1.0],
])


def _project(point: np.ndarray) -> tuple[float, float]:
    pixel_homogeneous = _CAMERA @ np.r_[point, 1.0]
    result = pixel_homogeneous[:2] / pixel_homogeneous[2]
    return float(result[0]), float(result[1])


def _session() -> HeightCalibrationSession:
    session = HeightCalibrationSession()
    for z in (0.15, 0.20):
        for x in (-0.12, 0.0, 0.12):
            for y in (-0.09, 0.0, 0.09):
                point = np.array([x, y, z])
                session.record(_project(point), Point3D(point))
    return session


def _marker_frame() -> Frame:
    detections = []
    for marker_id, (cx, cy) in MARKER_CENTERS.items():
        half_side = MARKER_SIZE / 2
        corners = np.array([
            [cx - half_side, cy - half_side],
            [cx + half_side, cy - half_side],
            [cx + half_side, cy + half_side],
            [cx - half_side, cy + half_side],
        ])
        pixels = np.array([_project(np.r_[xy, PLATE_HEIGHT]) for xy in corners])
        detections.append(MarkerDetection(marker_id, PixelPoints(pixels)))
    return Frame(
        Image(np.zeros((1, 1, 3), dtype=np.uint8)),
        time.monotonic(),
        tuple(detections),
    )


def test_two_height_session_recovers_target_plane_mapping():
    session = _session()
    assert session.is_complete
    assert session.point_count == HEIGHT_POINT_COUNT
    homography, fit_error = session.solve()
    assert fit_error < 1e-10
    for xy in ((-0.1, 0.05), (0.0, 0.0), (0.1, -0.07)):
        pixel = np.array(_project(np.r_[xy, PLATE_HEIGHT])).reshape(1, 2)
        world = image_to_plane(pixel, homography)[0]
        np.testing.assert_allclose(world, xy, atol=1e-9)


def test_two_height_session_rejects_mismatched_heights_and_xy():
    session = HeightCalibrationSession()
    point = Point3D(np.array([0.0, 0.0, 0.15]))
    session.record((400.0, 500.0), point)
    with pytest.raises(ValueError, match="same Z height"):
        session.record((400.0, 500.0), Point3D(np.array([0.0, 0.0, 0.17])))
    assert session.point_count == 1
    for index in range(1, 9):
        x = index * 0.01
        session.record(
            (400.0 + index, 500.0),
            Point3D(np.array([x, 0.0, 0.15])),
        )
    with pytest.raises(ValueError, match="at least 40 mm"):
        session.record((400.0, 500.0), Point3D(np.array([0.0, 0.0, 0.16])))
    with pytest.raises(ValueError, match="XY must match"):
        session.record((400.0, 500.0), Point3D(np.array([0.02, 0.0, 0.20])))


def test_marker_geometry_gate_accepts_properly_calibrated_plane():
    homography, _ = _session().solve()
    evaluation = validate_markers(_marker_frame(), homography)
    assert evaluation is not None
    assert evaluation.is_valid
    assert evaluation.marker_1_side == pytest.approx(0.04, abs=1e-8)
    assert evaluation.marker_2_side == pytest.approx(0.04, abs=1e-8)
    assert evaluation.center_difference < 1e-7


def test_marker_geometry_gate_rejects_wrong_scale():
    homography, _ = _session().solve()
    wrong_homography = homography.copy()
    wrong_homography[:2, :] *= 0.8
    evaluation = validate_markers(_marker_frame(), wrong_homography)
    assert evaluation is not None
    assert not evaluation.is_valid


def test_marker_geometry_gate_needs_both_markers():
    homography, _ = _session().solve()
    frame = _marker_frame()
    only_first = Frame(frame.image, frame.timestamp, frame.markers[:1])
    assert validate_markers(only_first, homography) is None


def test_two_height_session_saves_raw_observations(tmp_path):
    session = _session()
    path = tmp_path / "height_calibration_points.json"
    session.save_points(path)
    import json
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload["image_points_px"]) == HEIGHT_POINT_COUNT
    assert len(payload["hoop_positions_robot_m"]) == HEIGHT_POINT_COUNT
    assert payload["target_marker_plane_z_m"] == pytest.approx(PLATE_HEIGHT)


def test_manual_height_calibration_backs_up_active_homography(tmp_path):
    from hoop_guide.calibration import load_homography
    from hoop_guide.calibration import save_homography
    from hoop_guide.manual_mode import ManualMode
    from hoop_guide.types import Homography

    active_file = tmp_path / "config" / "homography.json"
    save_homography(active_file, Homography(np.eye(3)))
    run_dir = tmp_path / "runs" / "test"
    mode = ManualMode(
        None, None, None, None, active_file,
        height_aware=True, run_dir=run_dir,
    )
    success, message = mode._save_height_homography(_session(), _marker_frame())
    assert success
    assert "activated" in message
    backup = run_dir / "homography_before_height_calibration.json"
    np.testing.assert_array_equal(load_homography(backup), np.eye(3))
    assert not np.allclose(load_homography(active_file), np.eye(3))
    assert (run_dir / "height_calibration_points.json").is_file()
    assert (run_dir / "height_homography_candidate.json").is_file()


def test_manual_height_calibration_does_not_activate_bad_markers(tmp_path):
    from hoop_guide.calibration import load_homography
    from hoop_guide.calibration import save_homography
    from hoop_guide.manual_mode import ManualMode
    from hoop_guide.types import Homography

    active_file = tmp_path / "homography.json"
    save_homography(active_file, Homography(np.eye(3)))
    mode = ManualMode(
        None, None, None, None, active_file,
        height_aware=True, run_dir=tmp_path / "logs",
    )
    correct_frame = _marker_frame()
    displaced = MarkerDetection(
        correct_frame.markers[1].marker_id,
        PixelPoints(correct_frame.markers[1].corners + [30.0, 0.0]),
    )
    broken_frame = Frame(
        correct_frame.image,
        time.monotonic(),
        (correct_frame.markers[0], displaced),
    )
    success, message = mode._save_height_homography(_session(), broken_frame)
    assert not success
    assert "NOT activated" in message
    np.testing.assert_array_equal(load_homography(active_file), np.eye(3))
    assert (tmp_path / "logs" / "height_homography_candidate.json").exists()
