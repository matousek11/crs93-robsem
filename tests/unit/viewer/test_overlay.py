import math

import numpy as np
import pytest

from hoop_guide.estimation import TableMotion
from hoop_guide.plate import PlatePose
from hoop_guide.types import Homography
from hoop_guide.types import Image
from hoop_guide.types import PixelPoints
from hoop_guide.viewer.overlay import AXIS_X_COLOR
from hoop_guide.viewer.overlay import AXIS_Y_COLOR
from hoop_guide.viewer.overlay import FIRST_CORNER_COLOR
from hoop_guide.viewer.overlay import HOOP_CENTER_COLOR
from hoop_guide.viewer.overlay import HOOP_CENTER_RADIUS
from hoop_guide.viewer.overlay import LINE_THICKNESS
from hoop_guide.viewer.overlay import MARKER_COLOR
from hoop_guide.viewer.overlay import REFERENCE_IMAGE_WIDTH
from hoop_guide.viewer.overlay import ROD_ORIGIN_COLOR
from hoop_guide.viewer.overlay import ROD_ORIGIN_RADIUS
from hoop_guide.viewer.overlay import TEXT_ORIGIN
from hoop_guide.viewer.overlay import draw_hoop_center
from hoop_guide.viewer.overlay import draw_markers
from hoop_guide.viewer.overlay import draw_plate_pose
from hoop_guide.viewer.overlay import draw_rod_origin
from hoop_guide.viewer.overlay import draw_text
from hoop_guide.viewer.overlay import get_marker_agreement
from hoop_guide.viewer.overlay import render
from hoop_guide.viewer.overlay import status_line
from hoop_guide.vision import Frame
from hoop_guide.vision import MarkerDetection

# One pixel is one millimeter on the table plane.
MM_PER_PIXEL = Homography(np.diag([0.001, 0.001, 1.0]))


@pytest.fixture
def image():
    return np.zeros((200, 200, 3), dtype=np.uint8)


def marker(marker_id, left, top, size):
    corners = [
        (left, top),
        (left + size, top),
        (left + size, top + size),
        (left, top + size),
    ]
    return MarkerDetection(marker_id, PixelPoints(np.array(corners, float)))


def color_at(image, x, y):
    return tuple(int(c) for c in image[y, x])


def test_draw_markers_outlines_marker(image):
    result = draw_markers(image, [marker(7, 50, 50, 80)])

    assert color_at(result, 90, 50) == MARKER_COLOR
    assert color_at(result, 90, 130) == MARKER_COLOR
    assert color_at(result, 60, 115) == (0, 0, 0)


def test_draw_markers_without_markers_returns_same_content(image):
    result = draw_markers(image, [])

    np.testing.assert_array_equal(result, image)


@pytest.mark.parametrize(
    ("heading", "x_axis_pixel", "y_axis_pixel"),
    [(0.0, (125, 100), (100, 125)), (math.pi / 2, (100, 125), (75, 100))],
    ids=["aligned", "quarter-turn"],
)
def test_draw_plate_pose_draws_axes_from_plate_center(
    image, heading, x_axis_pixel, y_axis_pixel
):
    pose = PlatePose(x=0.1, y=0.1, heading=heading)

    result = draw_plate_pose(image, pose, MM_PER_PIXEL)

    assert color_at(result, *x_axis_pixel) == AXIS_X_COLOR
    assert color_at(result, *y_axis_pixel) == AXIS_Y_COLOR


@pytest.mark.parametrize(
    "draw",
    [
        lambda image: draw_markers(image, [marker(1, 10, 10, 50)]),
        lambda image: draw_plate_pose(
            image, PlatePose(0.1, 0.1, 0.0), MM_PER_PIXEL
        ),
        lambda image: draw_hoop_center(image, (100.0, 100.0)),
        lambda image: draw_rod_origin(
            image, PlatePose(0.1, 0.1, 0.0), MM_PER_PIXEL
        ),
    ],
    ids=["markers", "plate-pose", "hoop-center", "rod-origin"],
)
def test_drawing_leaves_input_image_unchanged(image, draw):
    original = image.copy()

    draw(image)

    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize(
    ("marker_ids", "fps", "is_rotating_leftwise", "expected"),
    [
        ([1, 0], 9.96, None, "10.0 fps | markers: 0, 1 | rotation: --"),
        ([], 10.0, True, "10.0 fps | markers: none | rotation: Left"),
        ([3], None, False, "-- fps | markers: 3 | rotation: Right"),
    ],
    ids=["sorted-ids-no-rotation", "no-markers-left", "unknown-fps-right"],
)
def test_status_line_shows_fps_and_marker_ids(
    image, marker_ids, fps, is_rotating_leftwise, expected
):
    frame = Frame(image, 0.0, tuple(marker(i, 0, 0, 10) for i in marker_ids))

    assert status_line(frame, fps, is_rotating_leftwise) == expected


def test_render_draws_markers_and_status_line(image):
    frame = Frame(image, 0.0, (marker(7, 50, 100, 80),))

    result = render(frame, 10.0)

    assert color_at(result, 90, 180) == MARKER_COLOR
    assert result[: TEXT_ORIGIN[1], : TEXT_ORIGIN[1] * 3].any()


def test_draw_hoop_center_draws_a_dot_at_the_center(image):
    result = draw_hoop_center(image, (120.4, 79.6))

    assert color_at(result, 120, 80) == HOOP_CENTER_COLOR
    assert color_at(result, 120 + HOOP_CENTER_RADIUS + 2, 80) == (0, 0, 0)


def test_render_draws_the_detected_hoop_center(image):
    frame = Frame(image, 0.0, (), hoop_center=(150.0, 160.0))

    result = render(frame, 10.0)

    assert color_at(result, 150, 160) == HOOP_CENTER_COLOR


def test_render_without_a_detected_hoop_draws_no_dot(image):
    frame = Frame(image, 0.0, ())

    result = render(frame, 10.0)

    assert HOOP_CENTER_COLOR not in {
        tuple(int(c) for c in pixel) for pixel in result.reshape(-1, 3)
    }


def test_render_draws_plate_pose_when_provided(image):
    frame = Frame(image, 0.0, ())
    pose = PlatePose(x=0.1, y=0.1, heading=0.0)

    result = render(frame, 10.0, plate_pose=pose, homography=MM_PER_PIXEL)

    assert color_at(result, 125, 100) == AXIS_X_COLOR
    assert color_at(result, 100, 125) == AXIS_Y_COLOR


def test_draw_rod_origin_draws_a_dot_at_the_plate_center(image):
    pose = PlatePose(x=0.12, y=0.08, heading=1.0)

    result = draw_rod_origin(image, pose, MM_PER_PIXEL)

    assert color_at(result, 120, 80) == ROD_ORIGIN_COLOR
    assert color_at(result, 120 + ROD_ORIGIN_RADIUS + 2, 80) == (0, 0, 0)


def test_render_draws_the_rod_origin_over_the_plate_axes(image):
    frame = Frame(image, 0.0, ())
    pose = PlatePose(x=0.1, y=0.1, heading=0.0)

    result = render(frame, 10.0, plate_pose=pose, homography=MM_PER_PIXEL)

    assert color_at(result, 100, 100) == ROD_ORIGIN_COLOR
    # Still on the x axis, but inside the dot.
    assert color_at(result, 103, 100) == ROD_ORIGIN_COLOR


def test_render_includes_rotation_from_table_estimation(image):
    frame = Frame(image, 0.0, ())
    motion = TableMotion(0.0, 0.0, 0.5, 0.0, PlatePose(0.0, 0.0, 0.0))

    result = render(frame, 10.0, table_estimation=motion)

    assert result[: TEXT_ORIGIN[1], : TEXT_ORIGIN[1] * 3].any()


SIZE_SCALE = 3
WIDE_IMAGE_WIDTH = SIZE_SCALE * REFERENCE_IMAGE_WIDTH


def reference_image():
    return Image(np.zeros((480, REFERENCE_IMAGE_WIDTH, 3), dtype=np.uint8))


def wide_image():
    return Image(np.zeros((1200, WIDE_IMAGE_WIDTH, 3), dtype=np.uint8))


def drawn_rows(image):
    """Number of image rows with at least one pixel that is not black."""
    return int(np.count_nonzero(image.any(axis=(1, 2))))


def test_draw_markers_marks_the_first_corner(image):
    result = draw_markers(image, [marker(7, 50, 50, 80)])

    assert color_at(result, 50, 50) == FIRST_CORNER_COLOR
    assert color_at(result, 130, 130) == MARKER_COLOR


def test_draw_markers_writes_the_id_in_the_middle_of_the_marker(image):
    without_id = draw_markers(image, [])

    result = draw_markers(image, [marker(7, 50, 50, 80)])

    middle = result[80:100, 80:100]
    assert (middle != without_id[80:100, 80:100]).any()


def test_marker_outline_is_thicker_in_a_wider_image():
    inside_outline = LINE_THICKNESS  # [px] from the middle of the line
    reference = reference_image()

    in_reference = draw_markers(reference, [marker(7, 100, 100, 300)])
    in_wide = draw_markers(wide_image(), [marker(7, 100, 100, 300)])

    assert color_at(in_reference, 250, 100 + inside_outline) == (0, 0, 0)
    assert color_at(in_wide, 250, 100 + inside_outline) == MARKER_COLOR


def test_text_grows_with_the_image_width():
    reference = reference_image()

    rows_in_reference = drawn_rows(draw_text(reference, "10.0 fps"))
    rows_in_wide = drawn_rows(draw_text(wide_image(), "10.0 fps"))

    assert rows_in_wide == pytest.approx(
        SIZE_SCALE * rows_in_reference, rel=0.2
    )


def test_sizes_do_not_shrink_in_a_narrower_image(image):
    reference = reference_image()

    rows_in_narrow = drawn_rows(draw_text(image, "10"))
    rows_in_reference = drawn_rows(draw_text(reference, "10"))

    assert rows_in_narrow == rows_in_reference


def test_marker_agreement_is_shown_only_for_two_plate_markers():
    # Marker 1 and marker 2 have matching plate coordinates in millimeters.
    first = marker(1, 42.5, 37.5, 40.0)
    second = marker(2, 117.5, -37.5, 40.0)
    # The second measured marker is displaced by 3 mm in the robot x axis.
    second = MarkerDetection(
        2, PixelPoints(np.asarray(second.corners) + [3.0, 0.0])
    )

    agreement = get_marker_agreement((first, second), MM_PER_PIXEL)

    assert agreement == pytest.approx((3.0, 0.0), abs=1e-10)
    assert get_marker_agreement((first,), MM_PER_PIXEL) is None
    message = status_line(
        Frame(
            Image(np.zeros((200, 200, 3), dtype=np.uint8)),
            0.0,
            (first, second),
        ),
        10.0,
        True,
        agreement,
    )
    assert "marker delta: 3.0 mm, 0.0 deg" in message
