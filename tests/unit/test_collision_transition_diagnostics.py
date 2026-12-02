"""Tests for offline transition CSV and summary logs."""

import csv
import json

from hoop_guide.collision_transition_diagnostics import main


def test_transition_diagnostics_logs_interior_collision(tmp_path):
    main([
        "--puzzle", "A1", "--samples", "11", "--repeat", "2",
        "--runs-dir", str(tmp_path),
    ])

    [run_dir] = list(tmp_path.iterdir())
    with (run_dir / "transition_checks.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((run_dir / "transition_summary.json").read_text())
    assert len(rows) == 22
    assert all(float(row["duration_ms"]) >= 0 for row in rows)
    assert summary["robot_moves"] is False
    assert summary["results"]["A1"]["start_clear"] is True
    assert summary["results"]["A1"]["end_clear"] is True
    assert summary["results"]["A1"]["interior_only_collision"] is True
    assert (run_dir / "app.log").exists()
