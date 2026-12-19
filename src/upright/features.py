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
MIN_TORSO_PIXELS = 1e-6


def _as_keypoints(
    kp: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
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
    kp: np.ndarray | Sequence[Sequence[float]],
    min_conf: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    array = _as_keypoints(kp)
    needed = array[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]]

    if not np.all(needed[:, 2] >= min_conf):
        return None

    if not np.all(np.isfinite(needed)):
        return None

    shoulder_center = needed[:2, :2].mean(axis=0)
    hip_center = needed[2:, :2].mean(axis=0)

    return shoulder_center, hip_center


def torso_angle_deg(
    kp: np.ndarray | Sequence[Sequence[float]],
    min_conf: float = DEFAULT_MIN_CONF,
) -> float | None:
    centers = _torso_centers(kp, min_conf)

    if centers is None:
        return None

    shoulder_center, hip_center = centers
    dx, dy = shoulder_center - hip_center

    if math.hypot(dx, dy) < MIN_TORSO_PIXELS:
        return None

    return math.degrees(math.atan2(abs(dx), abs(dy)))


def bbox_aspect(
    box: Sequence[float] | np.ndarray,
) -> float | None:
    try:
        values = np.asarray(box, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("box must be four numbers (x1, y1, x2, y2).") from error

    if values.shape != (4,):
        raise ValueError(f"box must have shape (4,), got {values.shape}.")

    if not np.all(np.isfinite(values)):
        return None

    x1, y1, x2, y2 = values
    width = x2 - x1
    height = y2 - y1

    if width <= 0 or height <= 0:
        return None

    return float(width / height)


def hip_center_y(
    kp: np.ndarray | Sequence[Sequence[float]],
    min_conf: float = DEFAULT_MIN_CONF,
) -> float | None:
    array = _as_keypoints(kp)
    hips = array[[LEFT_HIP, RIGHT_HIP]]

    if not np.all(hips[:, 2] >= min_conf):
        return None

    if not np.all(np.isfinite(hips)):
        return None

    return float(hips[:, 1].mean())


def torso_length(
    kp: np.ndarray | Sequence[Sequence[float]],
    min_conf: float = DEFAULT_MIN_CONF,
) -> float | None:
    centers = _torso_centers(kp, min_conf)

    if centers is None:
        return None

    shoulder_center, hip_center = centers
    length = float(np.linalg.norm(shoulder_center - hip_center))

    if length < MIN_TORSO_PIXELS:
        return None

    return length
