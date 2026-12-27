from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from upright import snapshot
from upright.snapshot import SnapshotError, save_snapshot

FIXED_TIME = datetime(2026, 12, 14, 15, 32, 10)
REAL_CLOCK = snapshot._wall_clock


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapshot, "_wall_clock", lambda: FIXED_TIME)


def noisy_frame(height: int = 480, width: int = 640) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def jpeg_size(frame: np.ndarray, quality: int) -> int:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return len(buffer)


def test_saves_a_readable_jpeg_with_the_same_dimensions(tmp_path: Path) -> None:
    frame = noisy_frame()
    path = save_snapshot(frame, tmp_path, 85, 12.4)

    assert isinstance(path, Path)
    assert path.is_file()
    assert path.suffix == ".jpg"
    assert path.stat().st_size < 10_000_000
    image = cv2.imread(str(path))
    assert image is not None
    assert image.shape == frame.shape


def test_missing_folders_are_created(tmp_path: Path) -> None:
    folder = tmp_path / "snapshots" / "2026" / "december"
    path = save_snapshot(noisy_frame(), folder, 1, 0.0)
    assert folder.is_dir()
    assert path.parent == folder


def test_filename_has_timestamp_track_id_and_stream_time(tmp_path: Path) -> None:
    path = save_snapshot(noisy_frame(), tmp_path, 85, 12.4)
    assert path.name == "fall_20261214153210_85_t12400ms.jpg"
    assert re.fullmatch(r"fall_\d{14}_85_t\d+ms\.jpg", path.name)


def test_filename_uses_wall_clock_not_the_stream_time(tmp_path: Path) -> None:
    video_time = save_snapshot(noisy_frame(), tmp_path, 3, 7.25)
    monotonic_time = save_snapshot(noisy_frame(), tmp_path, 3, 123456.789)

    assert video_time.name.startswith("fall_20261214153210_3_")
    assert monotonic_time.name.startswith("fall_20261214153210_3_")
    assert "1970" not in video_time.name
    assert video_time.name.endswith("_t7250ms.jpg")
    assert monotonic_time.name.endswith("_t123456789ms.jpg")


def test_different_stream_times_do_not_overwrite_each_other(tmp_path: Path) -> None:
    first = save_snapshot(noisy_frame(), tmp_path, 4, 1.0)
    second = save_snapshot(noisy_frame(), tmp_path, 4, 2.0)
    assert first != second
    assert len(list(tmp_path.iterdir())) == 2


def test_default_quality_is_85(tmp_path: Path) -> None:
    frame = noisy_frame()
    path = save_snapshot(frame, tmp_path, 1, 0.0)
    assert path.stat().st_size == jpeg_size(frame, 85)


def test_explicit_quality_is_used(tmp_path: Path) -> None:
    frame = noisy_frame()
    path = save_snapshot(frame, tmp_path, 1, 0.0, quality=60)
    assert path.stat().st_size == jpeg_size(frame, 60)


def test_grayscale_frames_are_saved(tmp_path: Path) -> None:
    frame = noisy_frame()[:, :, 0]
    path = save_snapshot(frame, tmp_path, 1, 0.0)
    assert cv2.imread(str(path), cv2.IMREAD_UNCHANGED).shape == frame.shape


def test_only_the_final_file_is_left_behind(tmp_path: Path) -> None:
    path = save_snapshot(noisy_frame(), tmp_path, 1, 0.0)
    assert list(tmp_path.iterdir()) == [path]


def test_quality_is_reduced_until_the_file_is_small_enough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = noisy_frame()
    sizes = {q: jpeg_size(frame, q) for q in (85, 75, 65, 55)}
    assert sizes[85] > sizes[75] > sizes[65] > sizes[55]
    limit = sizes[65] + 1
    monkeypatch.setattr(snapshot, "MAX_PHOTO_BYTES", limit)

    path = save_snapshot(frame, tmp_path, 1, 0.0)

    assert path.stat().st_size == sizes[65]
    assert path.stat().st_size < limit
    assert cv2.imread(str(path)).shape == frame.shape
    assert list(tmp_path.iterdir()) == [path]


def test_size_limit_is_strict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frame = noisy_frame()
    size_85 = jpeg_size(frame, 85)
    monkeypatch.setattr(snapshot, "MAX_PHOTO_BYTES", size_85)

    path = save_snapshot(frame, tmp_path, 1, 0.0)
    assert path.stat().st_size < size_85


def test_image_that_never_fits_raises_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(snapshot, "MAX_PHOTO_BYTES", 1000)
    folder = tmp_path / "out"

    with pytest.raises(SnapshotError, match="not resized"):
        save_snapshot(noisy_frame(), folder, 1, 0.0)
    assert list(folder.iterdir()) == []


def test_encoder_failure_raises_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(snapshot.cv2, "imencode", lambda *args: (False, None))

    with pytest.raises(SnapshotError, match="failed to encode"):
        save_snapshot(noisy_frame(), tmp_path, 1, 0.0)
    assert list(tmp_path.iterdir()) == []


def test_opencv_exception_is_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any) -> None:
        raise cv2.error("bad image")

    monkeypatch.setattr(snapshot.cv2, "imencode", boom)
    with pytest.raises(SnapshotError, match="failed to encode"):
        save_snapshot(noisy_frame(), tmp_path, 1, 0.0)


def test_folder_path_that_is_a_file_raises(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("x")
    with pytest.raises(SnapshotError, match="Could not create folder"):
        save_snapshot(noisy_frame(), blocker / "child", 1, 0.0)


def test_permission_error_is_reported_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(self: Path, data: bytes) -> int:
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "write_bytes", denied)
    with pytest.raises(SnapshotError, match="No permission"):
        save_snapshot(noisy_frame(), tmp_path, 1, 0.0)
    assert list(tmp_path.iterdir()) == []


def test_failure_while_writing_removes_the_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def partial(self: Path, data: bytes) -> int:
        with open(self, "wb") as file:
            file.write(data[:10])
        raise OSError("No space left on device")

    monkeypatch.setattr(Path, "write_bytes", partial)
    with pytest.raises(SnapshotError, match="Could not write"):
        save_snapshot(noisy_frame(), tmp_path, 1, 0.0)
    assert list(tmp_path.iterdir()) == []


def test_failure_while_renaming_removes_the_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any) -> None:
        raise OSError("disk error")

    monkeypatch.setattr(snapshot.os, "replace", fail)
    with pytest.raises(SnapshotError, match="Could not write"):
        save_snapshot(noisy_frame(), tmp_path, 1, 0.0)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "frame",
    [
        None,
        [[0, 0, 0]],
        np.zeros((480, 640, 3), dtype=np.float32),
        np.zeros((480, 640, 4), dtype=np.uint8),
        np.zeros((2, 480, 640, 3), dtype=np.uint8),
        np.zeros(10, dtype=np.uint8),
        np.zeros((0, 640, 3), dtype=np.uint8),
        np.zeros((480, 0, 3), dtype=np.uint8),
    ],
)
def test_invalid_frames_raise_and_create_nothing(frame: Any, tmp_path: Path) -> None:
    folder = tmp_path / "never_created"
    with pytest.raises(ValueError, match="frame"):
        save_snapshot(frame, folder, 1, 0.0)
    assert not folder.exists()


def test_frames_beyond_telegram_dimension_limits_are_rejected(tmp_path: Path) -> None:
    too_big = np.zeros((100, 10_000, 3), dtype=np.uint8)
    too_wide = np.zeros((10, 300, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="width \\+ height"):
        save_snapshot(too_big, tmp_path, 1, 0.0)
    with pytest.raises(ValueError, match="aspect ratio"):
        save_snapshot(too_wide, tmp_path, 1, 0.0)


@pytest.mark.parametrize("track_id", ["7", 7.5, None, True])
def test_invalid_track_id_raises(track_id: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="track_id"):
        save_snapshot(noisy_frame(), tmp_path, track_id, 0.0)


@pytest.mark.parametrize("t", [float("nan"), float("inf"), -1.0, "5", None, True])
def test_invalid_stream_time_raises(t: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="t must"):
        save_snapshot(noisy_frame(), tmp_path, 1, t)


@pytest.mark.parametrize("quality", [0, 101, -5, 85.5, "85", None, True])
def test_invalid_quality_raises(quality: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="quality"):
        save_snapshot(noisy_frame(), tmp_path, 1, 0.0, quality=quality)


def test_numpy_numbers_are_accepted(tmp_path: Path) -> None:
    path = save_snapshot(noisy_frame(), tmp_path, np.int64(9), np.float64(1.5))
    assert path.name == "fall_20261214153210_9_t1500ms.jpg"


def test_folder_can_be_given_as_a_string(tmp_path: Path) -> None:
    path = save_snapshot(noisy_frame(), str(tmp_path / "s"), 1, 0.0)
    assert path.is_file()


def test_real_clock_returns_the_current_local_time() -> None:
    before = datetime.now()
    now = REAL_CLOCK()
    assert before <= now <= datetime.now()
