"""Unit tests for upright.pose (fake models only: no weights, no GPU, no network)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from upright import pose
from upright.pose import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_IMGSZ,
    Person,
    PoseResultError,
    PoseTracker,
)

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class FakeTensor:
    """Tensor-like double: supports .detach().cpu().numpy() like a torch tensor."""

    def __init__(self, data: Any) -> None:
        self._data = np.asarray(data, dtype=np.float32)
        self.calls: list[str] = []

    def detach(self) -> FakeTensor:
        self.calls.append("detach")
        return self

    def cpu(self) -> FakeTensor:
        self.calls.append("cpu")
        return self

    def numpy(self) -> np.ndarray:
        self.calls.append("numpy")
        return self._data


class FakeModel:
    """Fake YOLO model that records track() calls and returns canned results."""

    def __init__(self, results: list[Any]) -> None:
        self.results = results
        self.calls: list[dict[str, Any]] = []

    def track(self, frame: np.ndarray, **kwargs: Any) -> list[Any]:
        self.calls.append({"frame": frame, **kwargs})
        return self.results


def make_result(ids: Any, boxes: Any, keypoints: Any) -> SimpleNamespace:
    """Build a fake Ultralytics result."""
    return SimpleNamespace(
        boxes=SimpleNamespace(id=ids, xyxy=boxes),
        keypoints=SimpleNamespace(data=keypoints),
    )


def make_keypoints(seed: float) -> np.ndarray:
    """17x3 keypoints whose values depend on ``seed`` so people are distinguishable."""
    base = np.arange(17 * 3, dtype=np.float32).reshape(17, 3)
    return base + seed * 1000


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def make_tracker(model: Any, tmp_path: Path, imgsz: int = 640) -> PoseTracker:
    config = write_config(tmp_path, f"pose:\n  imgsz: {imgsz}\n")
    return PoseTracker(model=model, config_path=config)


# ------------------------------------------------------------ parsing behaviour
def test_no_tracking_ids_returns_empty_list(tmp_path: Path) -> None:
    result = make_result(None, np.array([[1, 2, 3, 4]]), np.zeros((1, 17, 3)))
    tracker = make_tracker(FakeModel([result]), tmp_path)
    assert tracker.process(FRAME) == []


def test_two_tracked_people_are_parsed_independently(tmp_path: Path) -> None:
    kp_a, kp_b = make_keypoints(1), make_keypoints(2)
    result = make_result(
        ids=np.array([7, 12]),
        boxes=np.array([[10, 20, 110, 220], [300, 40, 400, 240]]),
        keypoints=np.stack([kp_a, kp_b]),
    )
    people = make_tracker(FakeModel([result]), tmp_path).process(FRAME)

    assert len(people) == 2
    first, second = people
    assert all(isinstance(p, Person) for p in people)
    assert (first.track_id, second.track_id) == (7, 12)
    assert first.bbox == (10.0, 20.0, 110.0, 220.0)
    assert second.bbox == (300.0, 40.0, 400.0, 240.0)
    assert first.keypoints.shape == second.keypoints.shape == (17, 3)
    np.testing.assert_array_equal(first.keypoints, kp_a)
    np.testing.assert_array_equal(second.keypoints, kp_b)
    assert isinstance(first.track_id, int)


def test_float_ids_from_tracker_become_ints(tmp_path: Path) -> None:
    result = make_result(
        FakeTensor([3.0]), FakeTensor([[0, 0, 5, 5]]), FakeTensor(np.zeros((1, 17, 3)))
    )
    (person,) = make_tracker(FakeModel([result]), tmp_path).process(FRAME)
    assert person.track_id == 3
    assert type(person.track_id) is int


def test_empty_results_do_not_crash(tmp_path: Path) -> None:
    assert make_tracker(FakeModel([]), tmp_path).process(FRAME) == []

    empty = make_result(np.zeros((0,)), np.zeros((0, 4)), np.zeros((0, 17, 3)))
    assert make_tracker(FakeModel([empty]), tmp_path).process(FRAME) == []

    no_boxes = SimpleNamespace(boxes=None, keypoints=None)
    assert make_tracker(FakeModel([no_boxes]), tmp_path).process(FRAME) == []


def test_tensor_like_and_numpy_inputs_both_work(tmp_path: Path) -> None:
    kp = make_keypoints(3)
    tensor_result = make_result(
        FakeTensor([5]), FakeTensor([[1, 2, 3, 4]]), FakeTensor(kp[None])
    )
    numpy_result = make_result(np.array([5]), np.array([[1, 2, 3, 4]]), kp[None])

    for result in (tensor_result, numpy_result):
        (person,) = make_tracker(FakeModel([result]), tmp_path).process(FRAME)
        assert person.track_id == 5
        assert person.bbox == (1.0, 2.0, 3.0, 4.0)
        np.testing.assert_array_equal(person.keypoints, kp)

    # Tensors are moved to the CPU before conversion.
    assert "cpu" in tensor_result.boxes.id.calls
    assert "numpy" in tensor_result.keypoints.data.calls


def test_keypoints_are_copied_not_shared(tmp_path: Path) -> None:
    source = np.zeros((1, 17, 3), dtype=np.float32)
    result = make_result(np.array([1]), np.array([[0, 0, 1, 1]]), source)
    (person,) = make_tracker(FakeModel([result]), tmp_path).process(FRAME)
    source[0, 0, 0] = 99
    assert person.keypoints[0, 0] == 0


def test_multiple_results_are_combined(tmp_path: Path) -> None:
    r1 = make_result(np.array([1]), np.array([[0, 0, 1, 1]]), make_keypoints(1)[None])
    r2 = make_result(np.array([2]), np.array([[2, 2, 3, 3]]), make_keypoints(2)[None])
    people = make_tracker(FakeModel([r1, r2]), tmp_path).process(FRAME)
    assert [p.track_id for p in people] == [1, 2]


@pytest.mark.parametrize(
    "result",
    [
        # 2 ids but 1 box
        make_result(np.array([1, 2]), np.array([[0, 0, 1, 1]]), np.zeros((2, 17, 3))),
        # 2 ids, 2 boxes, 1 keypoint set
        make_result(np.array([1, 2]), np.zeros((2, 4)), np.zeros((1, 17, 3))),
        # wrong keypoint count per person
        make_result(np.array([1]), np.zeros((1, 4)), np.zeros((1, 15, 3))),
        # wrong box width
        make_result(np.array([1]), np.zeros((1, 5)), np.zeros((1, 17, 3))),
        # keypoints missing entirely (not a pose model)
        SimpleNamespace(
            boxes=SimpleNamespace(id=np.array([1]), xyxy=np.zeros((1, 4))),
            keypoints=None,
        ),
    ],
)
def test_inconsistent_results_raise_instead_of_guessing(
    result: Any, tmp_path: Path
) -> None:
    with pytest.raises(PoseResultError):
        make_tracker(FakeModel([result]), tmp_path).process(FRAME)


def test_person_rejects_wrong_keypoint_shape() -> None:
    with pytest.raises(PoseResultError):
        Person(track_id=1, bbox=(0.0, 0.0, 1.0, 1.0), keypoints=np.zeros((17, 2)))


# --------------------------------------------------------- tracking API contract
def test_track_called_with_persistent_bytetrack_settings(tmp_path: Path) -> None:
    model = FakeModel([])
    tracker = make_tracker(model, tmp_path, imgsz=480)

    tracker.process(FRAME)
    tracker.process(FRAME)

    assert len(model.calls) == 2
    for call in model.calls:
        assert call["frame"] is FRAME
        assert call["persist"] is True
        assert call["tracker"] == "bytetrack.yaml"
        assert call["verbose"] is False
        assert call["imgsz"] == 480


# ------------------------------------------------------------------ configuration
def test_imgsz_loaded_from_config_file(tmp_path: Path) -> None:
    config = write_config(
        tmp_path, "fall_detection:\n  alert_cooldown: 60\npose:\n  imgsz: 320\n"
    )
    assert PoseTracker(model=FakeModel([]), config_path=config).imgsz == 320


@pytest.mark.parametrize(
    "text", ["pose: {}\n", "fall_detection:\n  x: 1\n", "", "pose:\n  imgsz:\n"]
)
def test_imgsz_defaults_when_setting_missing(tmp_path: Path, text: str) -> None:
    config = write_config(tmp_path, text)
    assert (
        PoseTracker(model=FakeModel([]), config_path=config).imgsz
        == DEFAULT_IMGSZ
        == 640
    )


def test_imgsz_defaults_when_config_file_missing(tmp_path: Path) -> None:
    tracker = PoseTracker(model=FakeModel([]), config_path=tmp_path / "nope.yaml")
    assert tracker.imgsz == 640


@pytest.mark.parametrize("bad", ["abc", "0", "-640", "640.5", "true"])
def test_invalid_imgsz_raises_clear_error(tmp_path: Path, bad: str) -> None:
    config = write_config(tmp_path, f"pose:\n  imgsz: {bad}\n")
    with pytest.raises(ValueError, match="pose.imgsz"):
        PoseTracker(model=FakeModel([]), config_path=config)


def test_project_config_has_pose_section_and_keeps_fall_detection() -> None:
    import yaml

    assert DEFAULT_CONFIG_PATH.is_file(), "config.yaml should be in the project root"
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(data["pose"]["imgsz"], int)
    assert "fall_detection" in data


# ------------------------------------------------------------------ model loading
def _install_fake_ultralytics(monkeypatch: pytest.MonkeyPatch, yolo: Any) -> None:
    module = types.ModuleType("ultralytics")
    module.YOLO = yolo  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)


def test_injected_model_never_loads_real_yolo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def forbidden(*_: Any, **__: Any) -> None:
        raise AssertionError("real YOLO must not be loaded when a model is injected")

    _install_fake_ultralytics(monkeypatch, forbidden)
    model = FakeModel([])
    assert make_tracker(model, tmp_path).model is model


def test_default_model_is_yolo26n_pose(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded: list[str] = []

    def fake_yolo(name: str) -> FakeModel:
        loaded.append(name)
        return FakeModel([])

    _install_fake_ultralytics(monkeypatch, fake_yolo)
    PoseTracker(config_path=write_config(tmp_path, "pose:\n  imgsz: 640\n"))
    assert loaded == ["yolo26n-pose.pt"]


def test_module_exposes_expected_constants() -> None:
    assert pose.TRACKER_CONFIG == "bytetrack.yaml"
    assert pose.NUM_KEYPOINTS == 17
