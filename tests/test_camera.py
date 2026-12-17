"""Unit tests for upright.camera (no real webcam or IP camera needed)."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import pytest

from upright import camera
from upright.camera import FrameSource, VideoSourceError
from upright.camera_preview import parse_source

FPS = 10
DURATION_S = 2
WIDTH, HEIGHT = 64, 48


class FakeCapture:
    """Minimal stand-in for cv2.VideoCapture."""

    instances: ClassVar[list[FakeCapture]] = []

    def __init__(
        self, *args: object, opened: bool = True, fps: float = 25.0, frames: int = 3
    ):
        self.args = args
        self.opened = opened
        self.fps = fps
        self.frames_left = frames
        self.released = 0
        self.props: dict[int, float] = {}
        FakeCapture.instances.append(self)

    def isOpened(self) -> bool:  # noqa: N802 - mirrors OpenCV API
        return self.opened

    def get(self, prop: int) -> float:
        return self.fps if prop == cv2.CAP_PROP_FPS else 0.0

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.frames_left <= 0:
            return False, None
        self.frames_left -= 1
        return True, np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released += 1


@pytest.fixture(autouse=True)
def _reset_fakes() -> None:
    FakeCapture.instances.clear()


def _patch_capture(monkeypatch: pytest.MonkeyPatch, factory) -> None:
    monkeypatch.setattr(camera.cv2, "VideoCapture", factory)


def _make_video(path: Path) -> int:
    """Write a ~2 second MJPG video and return the number of frames written."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT)
    )
    if not writer.isOpened():
        writer.release()
        pytest.skip("cv2.VideoWriter (MJPG) is not available on this system")
    total = FPS * DURATION_S
    for i in range(total):
        frame = np.full((HEIGHT, WIDTH, 3), (i * 10) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("cv2.VideoWriter did not produce a readable video file")
    return total


# ---------------------------------------------------------------- required tests
def test_read_video_file_frames_and_timestamps(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    written = _make_video(video)

    source = FrameSource(str(video))
    timestamps: list[float] = []
    try:
        while True:
            success, frame, timestamp = source.read()
            if not success:
                break
            assert frame is not None and frame.shape == (HEIGHT, WIDTH, 3)
            timestamps.append(timestamp)
    finally:
        source.release()

    assert len(timestamps) == written
    assert all(b > a for a, b in pairwise(timestamps))
    assert timestamps[0] == 0.0
    assert timestamps[1] == pytest.approx(1 / FPS)


def test_invalid_video_path_raises_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(VideoSourceError, match="not found"):
        FrameSource(str(missing))


# -------------------------------------------------------------------- extra tests
def test_unreadable_file_raises_open_error(tmp_path: Path) -> None:
    bad = tmp_path / "not_a_video.mp4"
    bad.write_text("this is not a video")
    with pytest.raises(VideoSourceError, match="Failed to open video source"):
        FrameSource(str(bad))


@pytest.mark.parametrize("bad_fps", [0.0, -5.0, float("nan"), float("inf")])
def test_invalid_fps_raises_and_releases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_fps: float
) -> None:
    video = tmp_path / "x.mp4"
    video.write_bytes(b"placeholder")
    _patch_capture(monkeypatch, lambda *a: FakeCapture(*a, fps=bad_fps))

    with pytest.raises(VideoSourceError, match="Invalid video FPS"):
        FrameSource(str(video))
    assert FakeCapture.instances[0].released == 1


def test_release_is_safe_and_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_capture(monkeypatch, lambda *a: FakeCapture(*a))
    source = FrameSource(0)
    source.release()
    source.release()

    assert FakeCapture.instances[-1].released == 1
    assert source.read() == (False, None, 0.0)


def test_context_manager_releases(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_capture(monkeypatch, lambda *a: FakeCapture(*a))
    with FrameSource(0) as source:
        assert source.read()[0] is True
    assert FakeCapture.instances[-1].released == 1


def test_webcam_on_windows_falls_back_to_default_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(camera, "_is_windows", lambda: True)

    def factory(*args: object) -> FakeCapture:
        # First call uses CAP_DSHOW and fails; the retry (index only) succeeds.
        return FakeCapture(*args, opened=len(args) == 1)

    _patch_capture(monkeypatch, factory)
    source = FrameSource(0)

    first, second = FakeCapture.instances
    assert first.args == (0, cv2.CAP_DSHOW)
    assert first.released == 1
    assert second.args == (0,)
    assert second.props[cv2.CAP_PROP_BUFFERSIZE] == 1
    source.release()


def test_webcam_on_windows_uses_dshow_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(camera, "_is_windows", lambda: True)
    _patch_capture(monkeypatch, lambda *a: FakeCapture(*a))
    FrameSource(0).release()

    assert len(FakeCapture.instances) == 1
    assert FakeCapture.instances[0].args == (0, cv2.CAP_DSHOW)


def test_webcam_not_available_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(camera, "_is_windows", lambda: True)
    _patch_capture(monkeypatch, lambda *a: FakeCapture(*a, opened=False))

    with pytest.raises(VideoSourceError, match="check the camera or file path"):
        FrameSource(0)
    assert all(c.released == 1 for c in FakeCapture.instances)


def test_rtsp_uses_monotonic_time_and_small_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_capture(monkeypatch, lambda *a: FakeCapture(*a))
    monkeypatch.setattr(camera.time, "monotonic", lambda: 123.5)

    source = FrameSource("rtsp://user:pass@192.168.1.10/stream")
    success, frame, timestamp = source.read()

    assert success and frame is not None
    assert timestamp == 123.5
    assert FakeCapture.instances[0].props[cv2.CAP_PROP_BUFFERSIZE] == 1
    assert source.is_file is False
    assert source.fps == 0.0


def test_read_returns_failure_at_end_of_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_capture(monkeypatch, lambda *a: FakeCapture(*a, frames=1))
    source = FrameSource(0)
    assert source.read()[0] is True
    assert source.read() == (False, None, 0.0)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (-1, ValueError),
        ("", ValueError),
        ("   ", ValueError),
        (None, TypeError),
        (1.5, TypeError),
    ],
)
def test_invalid_source_arguments(bad: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        FrameSource(bad)  # type: ignore[arg-type]


def test_parse_source_for_preview() -> None:
    assert parse_source("0") == 0
    assert parse_source(" 2 ") == 2
    assert parse_source("clip.mp4") == "clip.mp4"
    assert parse_source("rtsp://host/stream") == "rtsp://host/stream"
