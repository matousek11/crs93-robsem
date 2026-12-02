"""Tests that the offline diagnostics record data without robot hardware."""

import csv
import json

from hoop_guide.collision_diagnostics import main


def test_diagnostics_write_readable_csv_and_json(tmp_path):
    main([
        "--puzzle", "D", "--samples", "2", "--repeat", "2",
        "--runs-dir", str(tmp_path),
    ])
    [run_dir] = list(tmp_path.iterdir())
    with (run_dir / "collision_checks.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert all(row["puzzle"] == "D" for row in rows)
    assert all(float(row["duration_ms"]) >= 0.0 for row in rows)
    summary = json.loads((run_dir / "collision_summary.json").read_text())
    assert summary["robot_moves"] is False
    assert summary["results"]["D"]["checks"] == 4
    assert (run_dir / "app.log").exists()
