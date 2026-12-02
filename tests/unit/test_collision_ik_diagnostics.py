"""Offline IK diagnostic never connects or sends physical motion commands."""

import csv
import json
import sys
import types

import numpy as np

from hoop_guide.collision_geometry import CollisionObservation
from hoop_guide.collision_ik_diagnostics import _parser
from hoop_guide.collision_ik_diagnostics import _run
from hoop_guide.types import JointConfig
from hoop_guide.types import JointSpeeds
from hoop_guide.types import Points3D


class VirtualFakeRobot:
    def __init__(self, name, is_real):
        assert name == "crs93" and not is_real

    @property
    def joint_speeds(self):
        return JointSpeeds(np.ones(6))

    @property
    def joint_limits(self):
        return JointConfig(-3 * np.ones(6)), JointConfig(3 * np.ones(6))

    def get_ik_options(self, flange_pose):
        return [JointConfig(np.array([0.1, -0.5, 0.2, 0.0, 0.4, 0.0]))]

    def is_in_limits(self, config):
        return bool(np.all(np.abs(config) < 3))

    def get_link_points(self, config):
        return Points3D(np.full((6, 3), 0.4))

    def set_joint_angles(self, config):
        raise AssertionError("Never command a real or fake robot")


def test_virtual_offline_ik_diagnostic_saves_logs(tmp_path, monkeypatch):
    import hoop_guide.collision_ik_diagnostics as diagnostics
    import hoop_guide.collision_planning as collision_planning

    fake_hardware = types.ModuleType("hoop_guide.hardware.robot")
    fake_hardware.Robot = VirtualFakeRobot
    monkeypatch.setitem(sys.modules, "hoop_guide.hardware.robot", fake_hardware)
    sync_calls = []
    real_search = diagnostics.choose_hoop_turn

    def recorded_sync_search(*args, **kwargs):
        sync_calls.append((args[2], kwargs.get("can_flip")))
        return real_search(*args, **kwargs)

    monkeypatch.setattr(diagnostics, "choose_hoop_turn", recorded_sync_search)
    clear = CollisionObservation(False, "none", "none", 0.2)
    monkeypatch.setattr(diagnostics, "check_robot_collision", lambda *a: clear)
    monkeypatch.setattr(
        collision_planning, "check_robot_collision", lambda *a: clear
    )

    arguments = _parser().parse_args([
        "--puzzle", "A1", "--max-steps", "2", "--runs-dir", str(tmp_path)
    ])
    run_dir = _run(arguments)
    summary = json.loads((run_dir / "ik_collision_summary.json").read_text())
    rows = list(csv.DictReader((run_dir / "ik_collision_steps.csv").open()))
    assert summary["robot_moves"] is False
    assert summary["controller_connected"] is False
    assert summary["puzzles"]["A1"]["status"] == "CLEAR_IN_SAMPLES"
    assert summary["puzzles"]["A1"]["sync_search_ms"] >= 0.0
    assert sync_calls == [(0, True)]
    assert len(rows) == 2
    assert all(row["status"] == "CLEAR_IN_SAMPLES" for row in rows)
    assert (run_dir / "app.log").exists()
