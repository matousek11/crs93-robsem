"""Pure-geometry regression checks for the D collision preflight."""

import numpy as np

from hoop_guide.run_schedule import RunPhase
from hoop_guide.run_schedule import SimulatedStep
from hoop_guide.swept_collision import CollisionCorridor
from hoop_guide.swept_collision import CorridorStep
from hoop_guide.swept_collision import certify_descent
from hoop_guide.swept_collision import check_segment
from hoop_guide.swept_collision import configuration_clearance
from hoop_guide.types import JointConfig
from hoop_guide.types import Points3D
from hoop_guide.types import Pose


class StaticRod:
    angular_velocity = 0.0

    def __init__(self):
        self.table_motion = self

    def get_rod_points(self, time):
        return Points3D(np.array([[0, 0, 0.2], [0, 0, 0.205]]))

    def predict(self, time):
        class Heading:
            heading = 0.0
            x = 0.0
            y = 0.0

        return Heading()


class MovingWrist:
    def get_link_points(self, angles):
        x = float(angles[0])
        links = np.array([[1.0, 1.0, 1.0]] * 6)
        links[3] = [x, 0, 0.3]
        links[4] = [x, 0, 0.1]
        links[5] = [x, 0, 0.4]
        return Points3D(links)

    def get_collision_hoop_pose(self, angles):
        pose = np.eye(4)
        pose[:3, 3] = [1.0, 1.0, 1.0]
        return Pose(pose)


def joint(x):
    return JointConfig(np.r_[x, np.zeros(5)])


def test_capsule_detects_collision_midway_through_a_move():
    kin = MovingWrist()
    rod = StaticRod()
    assert configuration_clearance(kin, joint(-0.2), rod, 0) > 0
    assert configuration_clearance(kin, joint(+0.2), rod, 2) > 0
    assert check_segment(kin, rod, joint(-0.2), joint(+0.2), 0, 2) < 0


def test_full_preflight_rejects_bad_approach_before_motion():
    steps = (SimulatedStep(
        RunPhase.DOWN, 1, 3, 4, None, joint(0.2)
    ),)
    assert certify_descent(
        MovingWrist(), StaticRod(), joint(-0.2), joint(0.2),
        0, 2, 3, steps,
    ) is None


def test_valid_preflight_returns_a_checkable_corridor():
    start = joint(0.4)
    steps = (SimulatedStep(RunPhase.DOWN, 1, 3, 4, None, start),)
    certificate = certify_descent(
        MovingWrist(), StaticRod(), start, start,
        0, 2, 3, steps,
    )
    assert certificate is not None
    assert certificate.minimum_clearance > 0
    assert certificate.check_step(
        StaticRod(), RunPhase.DOWN, 1, start, start, 4,
    )
    assert not certificate.check_step(
        StaticRod(), RunPhase.DOWN, 1, start, joint(0.44), 4,
    )
    assert not certificate.check_step(
        StaticRod(), RunPhase.DOWN, 1, start, start, 4.5,
    )


def test_shift_preserves_stored_phase_and_shifts_timestamps():
    start = joint(0.4)
    certificate = CollisionCorridor(
        3, 0, 0,
        0.02,
        (CorridorStep(RunPhase.DOWN, 1, 3, 4, start, start),),
    )
    shifted = certificate.shifted(1.0)
    assert shifted.start_time == 4
    assert shifted.steps[0].arrival_time == 5
    assert shifted.check_step(
        StaticRod(), RunPhase.DOWN, 1, start, start, 5,
    )


def test_hoop_ring_collides_even_if_wrist_is_clear():
    class HoopAtRod(MovingWrist):
        def get_collision_hoop_pose(self, angles):
            pose = np.eye(4)
            pose[:3, 3] = [-0.032, 0, 0.2]
            return Pose(pose)

    assert configuration_clearance(
        HoopAtRod(), joint(0.5), StaticRod(), 0
    ) < 0
