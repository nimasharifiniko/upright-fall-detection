"""Pure geometry helpers that turn pose keypoints / boxes into fall-detection features.

No camera, YOLO or OpenCV here: just NumPy maths on arrays, so everything is easy
to test with synthetic data.

Conventions
-----------
* Keypoints are a COCO array of shape ``(17, 3)``; each row is ``(x, y, confidence)``.
* Image coordinates: ``x`` grows to the right, ``y`` grows **downward**.
* Two kinds of "bad input" are treated differently on purpose:
  - **Malformed input** (wrong array shape, a box that is not 4 numbers) is a
    programming error, so it raises ``ValueError``.
  - **Unusable data** (low-confidence keypoints, NaN values, a zero-size box,
    shoulders and hips on the same point) is normal in real video, so the
    function returns ``None`` and the caller decides what to do.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12

NUM_KEYPOINTS = 17
DEFAULT_MIN_CONF = 0.5

# Shoulder and hip centres closer than this (pixels) count as the same point.
_MIN_TORSO_PIXELS = 1e-6


def _as_keypoints(kp: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Return ``kp`` as a float array of shape (17, 3) or raise ValueError."""
    try:
        array = np.asarray(kp, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"keypoints must be numeric, got {type(kp).__name__}."
        ) from error
    if array.shape != (NUM_KEYPOINTS, 3):
        raise ValueError(
            f"keypoints must have shape ({NUM_KEYPOINTS}, 3), got {array.shape}."
        )
    return array


def _torso_centers(
    kp: np.ndarray | Sequence[Sequence[float]], min_conf: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(shoulder_center, hip_center)`` as (x, y), or None if unusable."""
    array = _as_keypoints(kp)
    needed = array[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]]
    # "not >=" (instead of "<") also rejects NaN confidences.
    if not np.all(needed[:, 2] >= min_conf) or not np.all(np.isfinite(needed)):
        return None
    shoulder_center = needed[:2, :2].mean(axis=0)
    hip_center = needed[2:, :2].mean(axis=0)
    return shoulder_center, hip_center


def torso_angle_deg(
    kp: np.ndarray | Sequence[Sequence[float]], min_conf: float = DEFAULT_MIN_CONF
) -> float | None:
    """Angle of the torso (hip centre -> shoulder centre) relative to the vertical axis.

    ``0`` = upright, ``45`` = diagonal, ``90`` = horizontal. The angle is
    ``atan2(|dx|, |dy|)``, so leaning left or right, and head-up or head-down,
    give the same value: the function measures *how lying down* the torso is.

    Args:
        kp: Keypoints with shape (17, 3).
        min_conf: Minimum confidence required for shoulders 5, 6 and hips 11, 12.

    Returns:
        Degrees in ``[0, 90]``, or ``None`` if any of the four keypoints has
        confidence below ``min_conf`` (or is NaN/inf), or if the shoulder centre
        and hip centre are the same point (no direction can be computed).

    Raises:
        ValueError: If ``kp`` does not have shape (17, 3).
    """
    centers = _torso_centers(kp, min_conf)
    if centers is None:
        return None
    shoulder_center, hip_center = centers
    dx, dy = shoulder_center - hip_center
    if math.hypot(dx, dy) < _MIN_TORSO_PIXELS:
        return None
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def bbox_aspect(box: Sequence[float] | np.ndarray) -> float | None:
    """Width divided by height of a box ``(x1, y1, x2, y2)``.

    A standing person is usually ``< 1`` (tall box); a person lying down is
    usually ``> 1`` (wide box).

    Returns:
        The aspect ratio as a float, or ``None`` if the box is unusable: width
        or height is zero or negative (e.g. ``x2 <= x1``), or any value is
        NaN/inf. ``None`` is used instead of ``inf`` so a broken box can never
        look like "very wide" and trigger a false fall.

    Raises:
        ValueError: If ``box`` is not exactly four numbers.
    """
    try:
        values = np.asarray(box, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("box must be four numbers (x1, y1, x2, y2).") from error
    if values.shape != (4,):
        raise ValueError(f"box must have shape (4,), got {values.shape}.")
    if not np.all(np.isfinite(values)):
        return None

    x1, y1, x2, y2 = values
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return None
    return float(width / height)


def hip_center_y(
    kp: np.ndarray | Sequence[Sequence[float]], min_conf: float = DEFAULT_MIN_CONF
) -> float | None:
    """Average y-coordinate of the two hips (keypoints 11 and 12), in pixels.

    Remember that ``y`` grows downward, so a falling person makes this value *increase*.

    Returns:
        The average y, or ``None`` if either hip has confidence below ``min_conf``
        or non-finite values.

    Raises:
        ValueError: If ``kp`` does not have shape (17, 3).
    """
    array = _as_keypoints(kp)
    hips = array[[LEFT_HIP, RIGHT_HIP]]
    if not np.all(hips[:, 2] >= min_conf) or not np.all(np.isfinite(hips)):
        return None
    return float(hips[:, 1].mean())


def torso_length(
    kp: np.ndarray | Sequence[Sequence[float]], min_conf: float = DEFAULT_MIN_CONF
) -> float | None:
    """Euclidean distance (pixels) between the shoulder centre and the hip centre.

    Used as a body-size reference so speeds can be expressed in "torso lengths
    per second" regardless of how far the person is from the camera.

    Returns:
        The length, or ``None`` if any of keypoints 5, 6, 11, 12 has confidence
        below ``min_conf`` (or is non-finite), or if the length is ~0 (it could
        not be used as a divisor).

    Raises:
        ValueError: If ``kp`` does not have shape (17, 3).
    """
    centers = _torso_centers(kp, min_conf)
    if centers is None:
        return None
    shoulder_center, hip_center = centers
    length = float(np.linalg.norm(shoulder_center - hip_center))
    if length < _MIN_TORSO_PIXELS:
        return None
    return length
