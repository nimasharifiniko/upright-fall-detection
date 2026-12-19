"""Unit tests for upright.features (synthetic NumPy data only)."""

from __future__ import annotations

import numpy as np
import pytest

from upright.features import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    bbox_aspect,
    hip_center_y,
    torso_angle_deg,
    torso_length,
)

TORSO_INDICES = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]


def make_kp(
    shoulder: tuple[float, float] = (100.0, 100.0),
    hip: tuple[float, float] = (100.0, 200.0),
    conf: float = 0.9,
    spread: float = 20.0,
) -> np.ndarray:
    """Keypoints where the torso goes from ``hip`` centre to ``shoulder`` centre.

    Left/right points are placed ``spread`` pixels apart around each centre, so
    the *averaged* centres are exactly ``shoulder`` and ``hip``.
    """
    kp = np.zeros((17, 3), dtype=float)
    kp[LEFT_SHOULDER] = (shoulder[0] - spread, shoulder[1], conf)
    kp[RIGHT_SHOULDER] = (shoulder[0] + spread, shoulder[1], conf)
    kp[LEFT_HIP] = (hip[0] - spread, hip[1], conf)
    kp[RIGHT_HIP] = (hip[0] + spread, hip[1], conf)
    return kp


# --------------------------------------------------------------- torso_angle_deg
def test_vertical_torso_is_zero_degrees() -> None:
    assert torso_angle_deg(
        make_kp(shoulder=(100, 100), hip=(100, 200))
    ) == pytest.approx(0.0)


def test_horizontal_torso_is_ninety_degrees() -> None:
    assert torso_angle_deg(
        make_kp(shoulder=(100, 200), hip=(200, 200))
    ) == pytest.approx(90.0)


def test_equal_dx_and_dy_is_forty_five_degrees() -> None:
    assert torso_angle_deg(
        make_kp(shoulder=(150, 100), hip=(100, 150))
    ) == pytest.approx(45.0)


def test_angle_ignores_lean_direction_and_head_up_or_down() -> None:
    expected = torso_angle_deg(make_kp(shoulder=(130, 100), hip=(100, 200)))
    assert expected == pytest.approx(np.degrees(np.arctan2(30, 100)))
    # mirrored left/right, and shoulders below hips
    assert torso_angle_deg(
        make_kp(shoulder=(70, 100), hip=(100, 200))
    ) == pytest.approx(expected)
    assert torso_angle_deg(
        make_kp(shoulder=(130, 300), hip=(100, 200))
    ) == pytest.approx(expected)


def test_angle_uses_centers_of_both_sides() -> None:
    kp = np.zeros((17, 3))
    # Left/right points at different heights: centres are (100, 100) and (100, 200).
    kp[LEFT_SHOULDER] = (80, 90, 0.9)
    kp[RIGHT_SHOULDER] = (120, 110, 0.9)
    kp[LEFT_HIP] = (80, 210, 0.9)
    kp[RIGHT_HIP] = (120, 190, 0.9)
    assert torso_angle_deg(kp) == pytest.approx(0.0)


@pytest.mark.parametrize("index", TORSO_INDICES)
def test_low_confidence_required_keypoint_returns_none(index: int) -> None:
    kp = make_kp()
    kp[index, 2] = 0.49
    assert torso_angle_deg(kp) is None
    assert torso_length(kp) is None


def test_confidence_equal_to_threshold_is_accepted_and_threshold_is_configurable() -> (
    None
):
    assert torso_angle_deg(make_kp(conf=0.5)) == pytest.approx(0.0)
    assert torso_angle_deg(make_kp(conf=0.6), min_conf=0.7) is None
    assert torso_angle_deg(make_kp(conf=0.6), min_conf=0.3) == pytest.approx(0.0)


def test_low_confidence_on_unused_keypoints_is_ignored() -> None:
    kp = make_kp()
    kp[0:5, 2] = 0.0  # face keypoints are not needed
    kp[13:, 2] = 0.0  # knees and ankles are not needed
    assert torso_angle_deg(kp) == pytest.approx(0.0)


def test_nan_values_return_none() -> None:
    kp = make_kp()
    kp[LEFT_SHOULDER, 0] = np.nan
    assert torso_angle_deg(kp) is None
    kp = make_kp()
    kp[RIGHT_HIP, 2] = np.nan
    assert torso_angle_deg(kp) is None


def test_degenerate_torso_returns_none() -> None:
    assert torso_angle_deg(make_kp(shoulder=(100, 100), hip=(100, 100))) is None
    assert torso_length(make_kp(shoulder=(100, 100), hip=(100, 100))) is None


# -------------------------------------------------------------------- bbox_aspect
def test_bbox_aspect_wide_and_tall() -> None:
    assert bbox_aspect((0, 0, 2, 1)) == 2.0
    assert bbox_aspect((0, 0, 1, 2)) == 0.5
    assert bbox_aspect((10, 10, 20, 20)) == 1.0
    assert isinstance(bbox_aspect((0, 0, 2, 1)), float)


def test_bbox_aspect_accepts_lists_and_arrays_with_offset_origin() -> None:
    assert bbox_aspect([100, 50, 300, 150]) == 2.0
    assert bbox_aspect(np.array([100.0, 50.0, 300.0, 150.0])) == 2.0


@pytest.mark.parametrize(
    "box",
    [
        (0, 0, 10, 0),  # zero height
        (0, 0, 0, 10),  # zero width
        (5, 5, 5, 5),  # a point
        (10, 0, 0, 10),  # x2 < x1
        (0, 10, 10, 0),  # y2 < y1
        (0, 0, float("nan"), 10),
        (0, 0, float("inf"), 10),
    ],
)
def test_bbox_aspect_unusable_boxes_return_none(box: tuple[float, ...]) -> None:
    assert bbox_aspect(box) is None


@pytest.mark.parametrize(
    "box", [(1, 2, 3), (1, 2, 3, 4, 5), [], "abcd", None, [[1, 2], [3, 4]]]
)
def test_bbox_aspect_malformed_boxes_raise(box: object) -> None:
    with pytest.raises(ValueError, match="box must"):
        bbox_aspect(box)  # type: ignore[arg-type]


# ------------------------------------------------------------------- hip_center_y
def test_hip_center_y_is_average_of_both_hips() -> None:
    kp = np.zeros((17, 3))
    kp[LEFT_HIP] = (90, 190, 0.9)
    kp[RIGHT_HIP] = (110, 210, 0.9)
    assert hip_center_y(kp) == pytest.approx(200.0)


@pytest.mark.parametrize("index", [LEFT_HIP, RIGHT_HIP])
def test_hip_center_y_low_confidence_returns_none(index: int) -> None:
    kp = make_kp()
    kp[index, 2] = 0.1
    assert hip_center_y(kp) is None


def test_hip_center_y_ignores_low_confidence_shoulders() -> None:
    kp = make_kp(hip=(100, 250))
    kp[LEFT_SHOULDER, 2] = 0.0
    assert hip_center_y(kp) == pytest.approx(250.0)


# ------------------------------------------------------------------- torso_length
def test_torso_length_vertical_and_diagonal() -> None:
    assert torso_length(make_kp(shoulder=(100, 100), hip=(100, 200))) == pytest.approx(
        100.0
    )
    # 3-4-5 triangle: dx=30, dy=40 -> 50
    assert torso_length(make_kp(shoulder=(130, 100), hip=(100, 140))) == pytest.approx(
        50.0
    )


def test_torso_length_threshold_is_configurable() -> None:
    kp = make_kp(conf=0.6)
    assert torso_length(kp, min_conf=0.7) is None
    assert torso_length(kp, min_conf=0.5) == pytest.approx(100.0)


# ----------------------------------------------------------------- invalid shapes
@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((17, 2)),
        np.zeros((16, 3)),
        np.zeros((18, 3)),
        np.zeros(51),
        np.zeros((1, 17, 3)),
        np.zeros((17, 3, 1)),
        None,
        "keypoints",
        [],
    ],
)
@pytest.mark.parametrize("func", [torso_angle_deg, hip_center_y, torso_length])
def test_invalid_keypoint_shapes_raise_value_error(func, bad: object) -> None:
    with pytest.raises(ValueError, match="keypoints must"):
        func(bad)


def test_keypoints_given_as_nested_lists_work() -> None:
    kp = make_kp().tolist()
    assert torso_angle_deg(kp) == pytest.approx(0.0)


def test_functions_do_not_modify_their_input() -> None:
    kp = make_kp(shoulder=(130, 100), hip=(100, 200))
    before = kp.copy()
    torso_angle_deg(kp)
    hip_center_y(kp)
    torso_length(kp)
    np.testing.assert_array_equal(kp, before)
