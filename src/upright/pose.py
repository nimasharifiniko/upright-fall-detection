"""Pose estimation and person tracking for UpRight.

Turns one video frame into a list of :class:`Person` objects (track ID, bounding
box, 17 pose keypoints) using an Ultralytics YOLO pose model with ByteTrack.
Everything runs locally; no frame leaves the machine. The only network use is
Ultralytics' one-time download of the model weights if they are not on disk yet.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_MODEL_NAME = "yolo26n-pose.pt"
DEFAULT_IMGSZ = 640
TRACKER_CONFIG = "bytetrack.yaml"
NUM_KEYPOINTS = 17

# pose.py -> upright -> src -> project root
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"

BBox = tuple[float, float, float, float]


class PoseResultError(ValueError):
    """Raised when the model output is malformed or inconsistent."""


@dataclass(frozen=True, eq=False)
class Person:
    """One tracked person in one frame.

    Attributes:
        track_id: Tracking ID that stays the same for this person across frames.
        bbox: Bounding box ``(x1, y1, x2, y2)`` in pixels.
        keypoints: Array of shape ``(17, 3)``; each row is ``(x, y, confidence)``
            in COCO order (5/6 = shoulders, 11/12 = hips).
    """

    track_id: int
    bbox: BBox
    keypoints: np.ndarray

    def __post_init__(self) -> None:
        if self.keypoints.shape != (NUM_KEYPOINTS, 3):
            raise PoseResultError(
                f"keypoints must have shape ({NUM_KEYPOINTS}, 3), "
                f"got {self.keypoints.shape}."
            )


def load_imgsz(config_path: str | Path | None = None) -> int:
    """Read ``pose.imgsz`` from the YAML config.

    Falls back to ``DEFAULT_IMGSZ`` if the file or the setting is missing.

    Raises:
        ValueError: If the value is present but is not a positive integer.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        return DEFAULT_IMGSZ

    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    section = data.get("pose") if isinstance(data, dict) else None
    value = section.get("imgsz") if isinstance(section, dict) else None
    if value is None:
        return DEFAULT_IMGSZ
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"pose.imgsz in {path} must be a positive integer, got {value!r}."
        )
    return value


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch tensor (CPU or GPU), array or list to a float32 NumPy copy."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.array(value, dtype=np.float32)  # np.array copies, so no shared memory


def _parse_result(result: Any) -> list[Person]:
    """Convert one Ultralytics result into people. Returns [] if nothing is tracked."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "id", None) is None:
        return []

    ids = _to_numpy(boxes.id)
    xyxy = _to_numpy(boxes.xyxy)

    keypoints_obj = getattr(result, "keypoints", None)
    if keypoints_obj is None:
        raise PoseResultError("Model result has no keypoints. Is this a pose model?")
    keypoints = _to_numpy(keypoints_obj.data)

    if ids.ndim != 1 or xyxy.ndim != 2 or xyxy.shape[1] != 4:
        raise PoseResultError(
            f"Unexpected shapes: ids {ids.shape}, boxes {xyxy.shape} "
            "(expected (N,) and (N, 4))."
        )
    if not (len(ids) == len(xyxy) == len(keypoints)):
        raise PoseResultError(
            f"Mismatched counts: {len(ids)} ids, {len(xyxy)} boxes, "
            f"{len(keypoints)} keypoint sets."
        )

    return [
        Person(
            track_id=int(track_id),
            bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            keypoints=person_keypoints,
        )
        for track_id, box, person_keypoints in zip(ids, xyxy, keypoints, strict=True)
    ]


def parse_results(results: Iterable[Any]) -> list[Person]:
    """Convert the list returned by ``model.track`` into a flat list of people."""
    people: list[Person] = []
    for result in results:
        people.extend(_parse_result(result))
    return people


class PoseTracker:
    """Detects people, estimates their pose and keeps a stable ID per person.

    Args:
        model: Optional ready-made model (e.g. a fake in unit tests). If ``None``,
            the real ``ultralytics.YOLO`` model is loaded from ``model_name``.
        config_path: Path to ``config.yaml``; defaults to the one in the project root.
        model_name: Weights file or name used when no model is injected.
    """

    def __init__(
        self,
        model: Any | None = None,
        config_path: str | Path | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.imgsz = load_imgsz(config_path)
        if model is None:
            # Imported here so tests and tools that inject a model never load
            # ultralytics / torch.
            from ultralytics import YOLO

            model = YOLO(model_name)
        self.model = model

    def process(self, frame: np.ndarray) -> list[Person]:
        """Run pose estimation + tracking on one BGR frame.

        ``persist=True`` tells the tracker that this frame follows the previous
        one, which is what keeps each person's ID stable over time.
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker=TRACKER_CONFIG,
            verbose=False,
            imgsz=self.imgsz,
        )
        return parse_results(results)
