from __future__ import annotations

import contextlib
import math
import os
from datetime import datetime
from numbers import Integral, Real
from pathlib import Path

import cv2
import numpy as np

DEFAULT_QUALITY = 85
MIN_QUALITY = 30
QUALITY_STEP = 10
MAX_PHOTO_BYTES = 10_000_000
MAX_DIMENSION_SUM = 10_000
MAX_ASPECT_RATIO = 20


class SnapshotError(RuntimeError):
    pass


def _wall_clock() -> datetime:
    return datetime.now()


def _check_frame(frame: object) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise ValueError("frame must be a NumPy array.")
    if frame.dtype != np.uint8:
        raise ValueError(f"frame must be uint8, got {frame.dtype}.")
    is_gray = frame.ndim == 2
    is_color = frame.ndim == 3 and frame.shape[2] == 3
    if not (is_gray or is_color):
        raise ValueError(
            f"frame must have shape (height, width) or (height, width, 3), "
            f"got {frame.shape}."
        )
    height, width = frame.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("frame must not be empty.")
    if height + width > MAX_DIMENSION_SUM:
        raise ValueError(
            f"Telegram requires width + height <= {MAX_DIMENSION_SUM}, "
            f"got {width} + {height}."
        )
    if max(height, width) / min(height, width) > MAX_ASPECT_RATIO:
        raise ValueError(
            f"Telegram requires an aspect ratio of at most {MAX_ASPECT_RATIO}, "
            f"got {width}x{height}."
        )
    return frame


def _check_arguments(track_id: object, t: object, quality: object) -> None:
    if isinstance(track_id, bool) or not isinstance(track_id, Integral):
        raise ValueError("track_id must be an integer.")
    if isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t) or t < 0:
        raise ValueError("t must be a finite number of seconds, 0 or greater.")
    if isinstance(quality, bool) or not isinstance(quality, Integral):
        raise ValueError("quality must be an integer from 1 to 100.")
    if not 1 <= quality <= 100:
        raise ValueError("quality must be an integer from 1 to 100.")


def _encode(frame: np.ndarray, quality: int) -> bytes:
    try:
        success, buffer = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
    except cv2.error as error:
        raise SnapshotError(f"OpenCV failed to encode the JPEG: {error}") from error
    if not success or buffer is None:
        raise SnapshotError("OpenCV failed to encode the frame as JPEG.")
    return buffer.tobytes()


def _encode_within_limit(frame: np.ndarray, quality: int) -> bytes:
    qualities = list(range(quality, MIN_QUALITY - 1, -QUALITY_STEP)) or [quality]
    smallest = 0
    for current in qualities:
        data = _encode(frame, current)
        if len(data) < MAX_PHOTO_BYTES:
            return data
        smallest = len(data)
    raise SnapshotError(
        f"The JPEG is still {smallest} bytes at quality {qualities[-1]}, which is not "
        f"below the {MAX_PHOTO_BYTES}-byte Telegram limit, and the image is not "
        "resized."
    )


def _write_atomic(data: bytes, destination: Path) -> None:
    temp = destination.with_name(f"{destination.stem}.part.jpg")
    try:
        temp.write_bytes(data)
        os.replace(temp, destination)
    except PermissionError as error:
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
        raise SnapshotError(f"No permission to write {destination}: {error}") from error
    except OSError as error:
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
        raise SnapshotError(f"Could not write {destination}: {error}") from error


def save_snapshot(
    frame: np.ndarray,
    folder: str | os.PathLike[str],
    track_id: int,
    t: float,
    quality: int = DEFAULT_QUALITY,
) -> Path:
    image = _check_frame(frame)
    _check_arguments(track_id, t, quality)

    target = Path(folder)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SnapshotError(f"Could not create folder {target}: {error}") from error

    stamp = _wall_clock().strftime("%Y%m%d%H%M%S")
    name = f"fall_{stamp}_{int(track_id)}_t{round(float(t) * 1000)}ms.jpg"
    destination = target / name

    data = _encode_within_limit(image, int(quality))
    _write_atomic(data, destination)
    return destination
