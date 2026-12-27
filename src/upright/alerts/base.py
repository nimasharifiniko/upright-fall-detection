from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from upright.fall_detector import FallEvent


class Notifier(ABC):
    @abstractmethod
    def send(self, event: FallEvent, photo_path: Path | str | None) -> bool:
        raise NotImplementedError
