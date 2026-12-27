from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import cv2
import numpy as np

RED = (0, 0, 255)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_PADDING = 6


def format_label(track_id: int) -> str:
    return f"FALL ID {track_id}"


def _check_frame(frame: object) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise ValueError("frame must be a NumPy array.")
    if frame.dtype != np.uint8:
        raise ValueError(f"frame must be uint8, got {frame.dtype}.")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"frame must have shape (height, width, 3), got {frame.shape}."
        )
    if frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError("frame must not be empty.")
    return frame


def _clamp_box(
    box: Sequence[float] | np.ndarray, width: int, height: int
) -> tuple[int, int, int, int]:
    try:
        values = np.asarray(box, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("box must be four numbers (x1, y1, x2, y2).") from error
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("box must be four finite numbers (x1, y1, x2, y2).")

    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError("box must satisfy x2 > x1 and y2 > y1.")
    if x2 < 0 or y2 < 0 or x1 > width - 1 or y1 > height - 1:
        raise ValueError("box lies outside the frame.")

    clipped_x = np.clip([x1, x2], 0, width - 1)
    clipped_y = np.clip([y1, y2], 0, height - 1)
    return (
        int(round(clipped_x[0])),
        int(round(clipped_y[0])),
        int(round(clipped_x[1])),
        int(round(clipped_y[1])),
    )


def draw_fall(
    frame: np.ndarray, box: Sequence[float] | np.ndarray, track_id: int
) -> np.ndarray:
    image = _check_frame(frame)
    if isinstance(track_id, bool) or not isinstance(track_id, Integral):
        raise ValueError("track_id must be an integer.")

    height, width = image.shape[:2]
    x1, y1, x2, y2 = _clamp_box(box, width, height)

    output = image.copy()
    size = min(height, width)
    thickness = max(3, size // 120)
    cv2.rectangle(output, (x1, y1), (x2, y2), RED, thickness)

    font_scale = max(0.6, size / 700)
    text_thickness = 2 if font_scale < 1.2 else 3
    text = format_label(int(track_id))
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, font_scale, text_thickness)
    label_w = text_w + 2 * LABEL_PADDING
    label_h = text_h + baseline + 2 * LABEL_PADDING

    left = int(np.clip(x1, 0, max(0, width - label_w)))
    top = y1 - label_h
    if top < 0:
        top = min(y1 + thickness, max(0, height - label_h))

    cv2.rectangle(output, (left, top), (left + label_w, top + label_h), RED, -1)
    text_origin = (left + LABEL_PADDING, top + LABEL_PADDING + text_h)
    cv2.putText(
        output, text, text_origin, FONT, font_scale, WHITE, text_thickness, cv2.LINE_AA
    )
    return output
