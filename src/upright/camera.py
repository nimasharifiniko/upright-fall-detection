from __future__ import annotations

import math
import os
import sys
import time
from types import TracebackType
from typing import Self

import cv2
import numpy as np

OPEN_ERROR_MESSAGE = (
    "Failed to open video source. Please check the camera or file path."
)

_RTSP_PREFIXES = ("rtsp://", "rtsps://")


class VideoSourceError(RuntimeError):
    """Raised when a video source cannot be opened or is unusable."""


def _is_windows() -> bool:
    """Return True on Windows (separate function so tests can patch it)."""
    return sys.platform.startswith("win")


class FrameSource:
    """Read frames from a webcam, a video file or an RTSP (IP camera) stream.

    Args:
        source: An ``int`` webcam index (e.g. ``0``), a path to a video file,
            or an RTSP URL (``rtsp://...``).

    Raises:
        TypeError: If ``source`` is not an int, str or path.
        ValueError: If ``source`` is a negative index or an empty string.
        VideoSourceError: If the source cannot be opened, or a video file
            reports an invalid FPS.
    """

    def __init__(self, source: int | str | os.PathLike[str]) -> None:
        self._cap: cv2.VideoCapture | None = None
        self._frame_index = 0
        self._fps = 0.0

        if isinstance(source, bool) or not isinstance(source, (int, str, os.PathLike)):
            raise TypeError(
                "source must be a webcam index (int), a file path or an RTSP URL, "
                f"got {type(source).__name__}."
            )

        if isinstance(source, int):
            if source < 0:
                raise ValueError("Webcam index must be 0 or greater.")
            self._kind = "webcam"
            self._source: int | str = source
        else:
            text = os.fspath(source)
            if not text.strip():
                raise ValueError("Video source must not be empty.")
            self._source = text
            self._kind = "rtsp" if text.lower().startswith(_RTSP_PREFIXES) else "file"

        self._cap = self._open()

        if self._kind == "file":
            self._fps = self._validated_fps()

    # ------------------------------------------------------------------ open
    def _open(self) -> cv2.VideoCapture:
        """Create and return an opened ``cv2.VideoCapture`` or raise."""
        if self._kind == "file":
            path = str(self._source)
            if not os.path.isfile(path):
                raise VideoSourceError(f"Video file not found: {path}")
            cap = cv2.VideoCapture(path)
        elif self._kind == "rtsp":
            cap = cv2.VideoCapture(self._source)
        else:
            cap = self._open_webcam(int(self._source))

        if not cap.isOpened():
            cap.release()
            raise VideoSourceError(OPEN_ERROR_MESSAGE)

        if self._kind in ("webcam", "rtsp"):
            # Keep only the newest frame so the stream does not lag behind.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    @staticmethod
    def _open_webcam(index: int) -> cv2.VideoCapture:
        """Open a webcam; on Windows try DirectShow first, then the default backend."""
        if _is_windows():
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(index)

    def _validated_fps(self) -> float:
        """Return the file's FPS, or release the capture and raise if invalid."""
        assert self._cap is not None
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            self.release()
            raise VideoSourceError(
                f"Invalid video FPS ({fps}). The file may be corrupted or unsupported."
            )
        return fps

    # ------------------------------------------------------------ properties
    @property
    def is_file(self) -> bool:
        """True when the source is a video file (timestamps come from the FPS)."""
        return self._kind == "file"

    @property
    def fps(self) -> float:
        """FPS of a video file; ``0.0`` for live sources (webcam / RTSP)."""
        return self._fps

    # ------------------------------------------------------------------ read
    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Read the next frame.

        Returns:
            ``(success, frame, timestamp)``. ``timestamp`` is in seconds:
            ``frame_index / fps`` for video files and ``time.monotonic()`` for
            webcams and RTSP. When no frame is available (end of file, lost
            stream, source released) it returns ``(False, None, 0.0)``.
        """
        if self._cap is None:
            return False, None, 0.0

        success, frame = self._cap.read()
        if not success or frame is None:
            return False, None, 0.0

        if self._kind == "file":
            timestamp = self._frame_index / self._fps
        else:
            timestamp = time.monotonic()
        self._frame_index += 1
        return True, frame, timestamp

    # --------------------------------------------------------------- cleanup
    def release(self) -> None:
        """Release the capture resource. Safe to call more than once."""
        cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()
