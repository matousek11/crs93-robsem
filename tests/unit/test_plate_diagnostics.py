"""Camera-only plate diagnostic tests."""

import csv
import math

import numpy as np
import pytest

from hoop_guide.plate_diagnostics import PlateDiagnostics
from hoop_guide.plate_diagnostics import frame_record
from hoop_guide.plate_diagnostics import summarize_phase
from hoop_guide.types import Homography
from hoop_guide.types import Image
from hoop_guide.types import PixelPoints
from hoop_guide.vision import Frame
from hoop_guide.vision import MarkerDetection

IDENTITY_MM = Homography(np.diag([0.001, 0.001, 1.0]))


def marker(marker_id, center_x, center_y):
    half = 20.0
    corners = [
        (center_x - half, center_y + half),
        (center_x + half, center_y + half),
        (center_x + half, center_y - half),
        (center_x - half, center_y - half),
    ]
    return MarkerDetection(marker_id, PixelPoints(np.array(corners, float)))


def make_frame(t, offset_mm=0.0, marker_ids=(1, 2)):
    # True plate center (0.500, 0.500) m, heading 0 rad.
    candidates = {
        1: marker(1, 462.5, 537.5),
        2: marker(2, 537.5 + offset_mm, 462.5),
    }
    image = Image(np.zeros((640, 640, 3), dtype=np.uint8))
    return Frame(image, t, tuple(candidates[i] for i in marker_ids))


def test_frame_record_independent_marker_difference_and_plate_frame():
    record = frame_record(make_frame(10.0, offset_mm=4.5), IDENTITY_MM,
                          "stationary", 9.0, 10.02)
    assert record["known_marker_ids"] == "1,2"
    assert record["inter_marker_mm"] == pytest.approx(4.5)
    assert record["inter_marker_dx_plate_mm"] == pytest.approx(-4.5)
    assert record["inter_marker_dy_plate_mm"] == pytest.approx(0.0)
    assert record["plate_x_mm"] == pytest.approx(502.25)
    assert record["frame_age_ms"] == pytest.approx(20.0)
    assert record["marker_1_projected_side_mm"] == pytest.approx(40.0)
    assert record["marker_2_projected_side_mm"] == pytest.approx(40.0)


def test_missing_marker_retains_individual_measurement():
    record = frame_record(make_frame(3.0, marker_ids=(2,)),
                          IDENTITY_MM, "rotating", 1.0, 3.0)
    assert record["known_marker_ids"] == "2"
    assert record["marker_1_x_mm"] is None
    assert record["inter_marker_mm"] is None
    assert record["marker_2_x_mm"] == pytest.approx(500.0)


def test_stationary_summary_reports_marker_disagreement():
    rows = [frame_record(make_frame(float(t), offset_mm=4.0), IDENTITY_MM,
                         "stationary", 0.0, float(t)) for t in range(1, 12)]
    summary = "\n".join(summarize_phase("stationary", rows))
    assert "inter-marker median 4.00 mm" in summary
    assert "mean delta in PLATE axes (-4.00, +0.00) mm" in summary
    assert "marker 1 mapped side median 40.00 mm" in summary


def test_rotating_summary_fits_heading_slope():
    rows = []
    for t in np.arange(0.0, 25.0, 0.5):
        rows.append({
            "elapsed_s": float(t),
            "plate_heading_deg": math.degrees(0.225 * t),
            "marker_1_heading_deg": math.degrees(0.225 * t),
            "marker_2_heading_deg": math.degrees(0.225 * t + 0.01),
            "known_marker_ids": "1,2",
            "inter_marker_mm": 4.0,
            "inter_marker_dx_plate_mm": 2.0,
            "inter_marker_dy_plate_mm": 3.46,
            "marker_1_projected_side_mm": 40.0,
            "marker_2_projected_side_mm": 40.0,
        })
    result = "\n".join(summarize_phase("rotating", rows))
    assert "omega +0.225000 rad/s" in result
    assert "heading fit RMS 0.00 deg" in result


def test_menu_test_writes_csv_without_robot_commands(tmp_path, monkeypatch):
    import hoop_guide.plate_diagnostics as diag

    monkeypatch.setattr(diag, "STATIONARY_SECONDS", 0.15)
    monkeypatch.setattr(diag, "ROTATING_SECONDS", 0.15)
    monkeypatch.setattr(diag, "POLL_PERIOD", 0.01)

    class FakeStream:
        @property
        def latest(self):
            import time
            return make_frame(time.monotonic())

    class FakeUi:
        def __init__(self):
            self.confirms = []
            self.messages = []

        def confirm(self, message):
            self.confirms.append(message)

        def info(self, message):
            self.messages.append(message)

    ui = FakeUi()
    session = PlateDiagnostics(FakeStream(), IDENTITY_MM, tmp_path, ui)
    session.run()
    with (tmp_path / "plate_diagnostics.csv").open(newline="") as file:
        records = list(csv.DictReader(file))
    assert len(records) > 5
    assert {row["phase"] for row in records} == {"stationary", "rotating"}
    assert len(ui.confirms) == 2
    assert "plate_diagnostics.csv" in ui.messages[-1]
