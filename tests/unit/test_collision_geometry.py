"""Tests that offline collision geometry has expected collision behavior."""

import numpy as np
import pytest

from hoop_guide.collision_geometry import COLLISION_MARGIN
from hoop_guide.collision_geometry import check_robot_collision
from hoop_guide.collision_geometry import robot_capsules
from hoop_guide.collision_geometry import segment_box_distance
from hoop_guide.collision_geometry import segment_to_segments_distance
from hoop_guide.plate import PlatePose
from hoop_guide.rods import Puzzle
from hoop_guide.types import JointConfig


def test_robot_bodies_are_five_links_five_spheres_and_end_tool():
    bodies = robot_capsules(JointConfig(np.zeros(6)))
    assert len(bodies) == 12
    assert [body.name for body in bodies] == [
        "link J1-J2", "link J2-J3", "link J3-J4",
        "link J4-J5", "link J5-J6",
        "joint J1", "joint J2", "joint J3", "joint J4", "joint J5",
        "flange", "adapter",
    ]


def test_segment_crossing_box_has_zero_distance():
    distance = segment_box_distance(
        np.array([-2.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
        np.full(3, -1.0), np.ones(3),
    )
    assert distance == pytest.approx(0.0)


def test_segment_above_box_has_exact_distance():
    distance = segment_box_distance(
        np.array([-2.0, 0.0, 2.0]),
        np.array([2.0, 0.0, 2.0]),
        np.full(3, -1.0), np.ones(3),
    )
    assert distance == pytest.approx(1.0)


def test_skew_segments_cross_even_if_endpoints_are_far():
    distance = segment_to_segments_distance(
        np.array([-1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([[0.0, -1.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0]]),
    )
    assert distance == pytest.approx(0.0)


def test_parallel_segments_keep_separation():
    distance = segment_to_segments_distance(
        np.array([-1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([[-1.0, 0.2, 0.0]]),
        np.array([[1.0, 0.2, 0.0]]),
    )
    assert distance == pytest.approx(0.2)


@pytest.mark.parametrize("puzzle", list(Puzzle))
def test_each_puzzle_can_be_checked_offline(puzzle):
    observation = check_robot_collision(
        JointConfig(np.zeros(6)), PlatePose(2.0, 2.0, 0.0), 0.07, puzzle
    )
    assert not observation.is_collision
    assert observation.clearance_m > COLLISION_MARGIN


def test_rod_near_robot_is_reported():
    observation = check_robot_collision(
        JointConfig(np.zeros(6)), PlatePose(0.0, 0.0, 0.0), 0.07, Puzzle.A1
    )
    assert observation.is_collision
    assert observation.obstacle in ("rod", "plate")
