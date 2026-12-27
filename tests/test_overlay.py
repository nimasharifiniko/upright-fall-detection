from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from upright.overlay import RED, draw_fall, format_label

BOX = (100, 100, 300, 250)


def black_frame(height: int = 480, width: int = 640) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_border_pixels_are_red_in_bgr() -> None:
    result = draw_fall(black_frame(), BOX, track_id=7)

    assert RED == (0, 0, 255)
    assert tuple(result[175, 100]) == (0, 0, 255)
    assert tuple(result[175, 300]) == (0, 0, 255)
    assert tuple(result[250, 200]) == (0, 0, 255)
    assert tuple(result[100, 100]) == (0, 0, 255)


def test_box_is_an_outline_not_a_filled_rectangle() -> None:
    result = draw_fall(black_frame(), BOX, track_id=7)
    assert tuple(result[175, 200]) == (0, 0, 0)


def test_returned_frame_keeps_original_dimensions_and_type() -> None:
    frame = black_frame()
    result = draw_fall(frame, BOX, track_id=7)
    assert result.shape == (480, 640, 3)
    assert result.dtype == np.uint8


def test_input_frame_is_not_modified() -> None:
    frame = black_frame()
    before = frame.copy()
    result = draw_fall(frame, BOX, track_id=7)

    assert result is not frame
    np.testing.assert_array_equal(frame, before)
    assert not np.array_equal(result, before)


def test_read_only_input_frame_is_accepted() -> None:
    frame = black_frame()
    frame.flags.writeable = False
    assert draw_fall(frame, BOX, track_id=1).shape == frame.shape


def test_only_the_given_person_is_marked() -> None:
    result = draw_fall(black_frame(), BOX, track_id=7)
    assert not result[:, 400:].any()
    assert not result[300:].any()


def test_label_is_drawn_above_the_box_with_red_background_and_white_text() -> None:
    result = draw_fall(black_frame(), BOX, track_id=7)
    label_area = result[60:100, 100:260]

    red = np.all(label_area == (0, 0, 255), axis=-1)
    white = np.all(label_area > 200, axis=-1)
    assert red.sum() > 500
    assert white.sum() > 50


def test_label_text_contains_fall_and_track_id() -> None:
    text = format_label(85)
    assert "FALL" in text
    assert "85" in text


def test_label_moves_inside_the_box_when_there_is_no_room_above() -> None:
    result = draw_fall(black_frame(), (50, 0, 300, 250), track_id=12)
    label_area = result[5:40, 55:200]
    assert np.all(label_area > 200, axis=-1).sum() > 50


def test_box_touching_or_crossing_the_image_edges_is_clamped() -> None:
    result = draw_fall(black_frame(), (-20, -10, 700, 500), track_id=3)

    assert result.shape == (480, 640, 3)
    assert tuple(result[240, 0]) == (0, 0, 255)
    assert tuple(result[240, 639]) == (0, 0, 255)
    assert tuple(result[479, 320]) == (0, 0, 255)


def test_box_in_bottom_right_corner_keeps_label_inside_the_frame() -> None:
    result = draw_fall(black_frame(), (560, 400, 639, 479), track_id=99)
    assert result.shape == (480, 640, 3)
    assert tuple(result[440, 560]) == (0, 0, 255)


def test_numpy_numbers_are_accepted() -> None:
    box = np.array([100.4, 100.2, 299.6, 249.8])
    result = draw_fall(black_frame(), box, track_id=np.int64(5))
    assert tuple(result[175, 100]) == (0, 0, 255)


def test_large_frames_get_a_visible_border() -> None:
    result = draw_fall(black_frame(1080, 1920), (400, 200, 900, 900), track_id=2)
    assert tuple(result[500, 400]) == (0, 0, 255)
    assert tuple(result[500, 396]) == (0, 0, 255)


@pytest.mark.parametrize(
    "box",
    [
        (1, 2, 3),
        (1, 2, 3, 4, 5),
        (),
        None,
        "abcd",
        [[1, 2], [3, 4]],
        (100, 100, float("nan"), 250),
        (100, 100, float("inf"), 250),
        (300, 100, 100, 250),
        (100, 250, 300, 100),
        (100, 100, 100, 250),
        (100, 100, 300, 100),
        (700, 100, 800, 250),
        (100, 500, 300, 600),
        (-50, -50, -10, -10),
    ],
)
def test_invalid_boxes_raise_a_clear_error(box: Any) -> None:
    with pytest.raises(ValueError, match="box"):
        draw_fall(black_frame(), box, track_id=1)


@pytest.mark.parametrize(
    "frame",
    [
        None,
        [[0, 0, 0]],
        np.zeros((480, 640), dtype=np.uint8),
        np.zeros((480, 640, 4), dtype=np.uint8),
        np.zeros((480, 640, 3), dtype=np.float32),
        np.zeros((0, 640, 3), dtype=np.uint8),
        np.zeros((480, 0, 3), dtype=np.uint8),
        np.zeros((2, 480, 640, 3), dtype=np.uint8),
    ],
)
def test_invalid_frames_raise_a_clear_error(frame: Any) -> None:
    with pytest.raises(ValueError, match="frame"):
        draw_fall(frame, BOX, track_id=1)


@pytest.mark.parametrize("track_id", ["7", 7.5, None, True])
def test_invalid_track_id_raises(track_id: Any) -> None:
    with pytest.raises(ValueError, match="track_id"):
        draw_fall(black_frame(), BOX, track_id=track_id)
