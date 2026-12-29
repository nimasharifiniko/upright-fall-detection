from __future__ import annotations

import argparse
import logging
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

import cv2
import numpy as np
import yaml

from upright.alerts import telegram
from upright.alerts.base import Notifier
from upright.alerts.manager import AlertManager, retry_delays_from_config
from upright.alerts.sms import SmsConfig, SmsNotifier
from upright.alerts.telegram import TelegramNotifier
from upright.camera import FrameSource
from upright.fall_detector import (
    FallDetector,
    FallEvent,
    FallMeasurement,
    FallState,
)
from upright.features import bbox_aspect, hip_center_y, torso_angle_deg, torso_length
from upright.logging_setup import PROJECT_ROOT, configure_logging
from upright.overlay import draw_fall
from upright.pose import Person, PoseTracker
from upright.snapshot import save_snapshot

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_SNAPSHOT_DIR = PROJECT_ROOT / "snapshots"
WINDOW_NAME = "UpRight"
QUIT_KEYS = (ord("q"), ord("Q"))
RECONNECT_DELAY_SECONDS = 5.0
READ_FAILURES_BEFORE_RECONNECT = 3
FLUSH_TIMEOUT_SECONDS = 15.0
SHUTDOWN_TIMEOUT_SECONDS = 5.0
RTSP_PREFIXES = ("rtsp://", "rtsps://")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2
EXIT_INTERRUPTED = 130


class ConfigError(ValueError):
    pass


class AlertSink(Protocol):
    def handle(
        self, event: FallEvent, photo_path: Path | str | None = None
    ) -> bool: ...

    def flush(self, timeout: float | None = None) -> bool: ...

    def shutdown(self, wait: bool = True, timeout: float = ...) -> bool: ...


@dataclass(frozen=True)
class Options:
    source: int | str
    config: Path
    display: bool


def parse_source(text: str) -> int | str:
    stripped = text.strip()
    if re.fullmatch(r"-?\d+", stripped):
        return int(stripped)
    return text


def describe_source(source: int | str) -> str:
    if isinstance(source, int):
        return f"webcam {source}"
    text = str(source)
    if text.lower().startswith(RTSP_PREFIXES):
        try:
            parts = urlsplit(text)
            host = parts.hostname or "unknown-host"
            port = f":{parts.port}" if parts.port else ""
        except ValueError:
            return "RTSP stream"
        suffix = "/..." if parts.path.strip("/") else ""
        return f"{parts.scheme}://{host}{port}{suffix}"
    return Path(text).name or text


def parse_args(argv: Sequence[str] | None = None) -> Options:
    parser = argparse.ArgumentParser(
        prog="python -m upright",
        description="UpRight: local fall detection with Telegram and SMS alerts.",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="webcam index, video file path or RTSP URL (default: 0)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="path to config.yaml (default: the one in the project root)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="do not open any OpenCV window",
    )
    namespace = parser.parse_args(argv)
    return Options(
        source=parse_source(namespace.source),
        config=namespace.config,
        display=not namespace.no_display,
    )


def load_config(path: Path | str) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigError(f"Config file not found: {file_path}")
    try:
        with file_path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError("Config file could not be read.") from error
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError("Config file must contain a mapping at the top level.")
    return data


def telegram_available() -> bool:
    token = os.environ.get(telegram.TOKEN_VARIABLE, "").strip()
    chat_id = os.environ.get(telegram.CHAT_ID_VARIABLE, "").strip()
    return bool(token and chat_id)


def build_notifiers(config: Mapping[str, Any]) -> list[Notifier]:
    sms_config = SmsConfig.from_mapping(config)
    notifiers: list[Notifier] = []
    telegram_notifier = TelegramNotifier()
    if telegram_available():
        notifiers.append(telegram_notifier)
    else:
        logger.warning("Telegram is not configured; photo alerts are disabled.")
    notifiers.append(SmsNotifier(sms_config))
    logger.info(
        "Alert channels: %s (SMS provider: %s).",
        ", ".join(type(item).__name__ for item in notifiers),
        sms_config.provider,
    )
    return notifiers


class UprightApp:
    def __init__(
        self,
        source: int | str,
        tracker: Any,
        detector: FallDetector,
        manager: AlertSink,
        *,
        source_factory: Callable[[int | str], Any] = FrameSource,
        snapshot_dir: Path | str = DEFAULT_SNAPSHOT_DIR,
        display: bool = True,
        sleep: Callable[[float], object] = time.sleep,
        reconnect_delay: float = RECONNECT_DELAY_SECONDS,
        flush_timeout: float = FLUSH_TIMEOUT_SECONDS,
        shutdown_timeout: float = SHUTDOWN_TIMEOUT_SECONDS,
    ) -> None:
        self._spec = source
        self._label = describe_source(source)
        self._tracker = tracker
        self._detector = detector
        self._manager = manager
        self._source_factory = source_factory
        self._snapshot_dir = Path(snapshot_dir)
        self._display = display
        self._sleep = sleep
        self._reconnect_delay = reconnect_delay
        self._flush_timeout = flush_timeout
        self._shutdown_timeout = shutdown_timeout
        self._source: Any | None = None
        self._window_shown = False
        self._cleaned = False
        self.frames = 0

    def run(self) -> int:
        logger.info("UpRight started (display %s).", "on" if self._display else "off")
        code = EXIT_OK
        try:
            self._source = self._source_factory(self._spec)
            logger.info("Source opened: %s", self._label)
            code = self._loop()
        except KeyboardInterrupt:
            logger.info("Interrupted by the user.")
            code = EXIT_INTERRUPTED
        except Exception as error:
            if self._source is None:
                logger.error(
                    "Source could not be opened: %s (%s).",
                    self._label,
                    type(error).__name__,
                )
            else:
                logger.error("UpRight stopped by an error (%s).", type(error).__name__)
            code = EXIT_ERROR
        finally:
            self._cleanup()
        logger.info(
            "UpRight stopped after %s frames (exit code %s).", self.frames, code
        )
        return code

    def _loop(self) -> int:
        failures = 0
        while True:
            assert self._source is not None
            success, frame, timestamp = self._source.read()
            if not success or frame is None:
                if self._source.is_file:
                    logger.info("End of video reached.")
                    return EXIT_OK
                failures += 1
                if failures >= READ_FAILURES_BEFORE_RECONNECT:
                    failures = 0
                    self._reconnect()
                continue
            failures = 0
            annotated = self._process(frame, timestamp)
            if self._display and self._show(annotated):
                logger.info("Quit requested from the window.")
                return EXIT_OK

    def _reconnect(self) -> None:
        logger.warning("Source disconnected: %s", self._label)
        self._release_source()
        attempt = 0
        while True:
            self._sleep(self._reconnect_delay)
            attempt += 1
            try:
                self._source = self._source_factory(self._spec)
            except Exception as error:
                logger.warning(
                    "Reconnect attempt %s failed (%s).", attempt, type(error).__name__
                )
                continue
            logger.info("Reconnected to %s after %s attempt(s).", self._label, attempt)
            return

    def _process(self, frame: np.ndarray, timestamp: float) -> np.ndarray:
        self.frames += 1
        people = self._tracker.process(frame)
        events: list[FallEvent] = []
        for person in people:
            measurement = FallMeasurement(
                timestamp=timestamp,
                torso_angle_deg=torso_angle_deg(person.keypoints),
                bbox_aspect=bbox_aspect(person.bbox),
                hip_center_y=hip_center_y(person.keypoints),
                torso_length=torso_length(person.keypoints),
            )
            event = self._detector.update(person.track_id, measurement)
            if event is not None:
                events.append(event)
        self._detector.prune(timestamp)

        annotated = frame
        for person in people:
            if self._detector.get_state(person.track_id) is FallState.FALL_CONFIRMED:
                annotated = self._mark(annotated, person)
        for event in events:
            self._alert(event, annotated)
        return annotated

    @staticmethod
    def _mark(frame: np.ndarray, person: Person) -> np.ndarray:
        try:
            return draw_fall(frame, person.bbox, person.track_id)
        except Exception as error:
            logger.warning(
                "Overlay failed for person %s (%s).",
                person.track_id,
                type(error).__name__,
            )
            return frame

    def _alert(self, event: FallEvent, frame: np.ndarray) -> None:
        logger.warning("Fall confirmed for person %s.", event.track_id)
        photo = self._save(event, frame)
        try:
            accepted = self._manager.handle(event, photo)
        except Exception as error:
            logger.error(
                "Alert for person %s could not be queued (%s).",
                event.track_id,
                type(error).__name__,
            )
            return
        if accepted:
            logger.info(
                "Alert queued for person %s (%s).",
                event.track_id,
                "with photo" if photo is not None else "without photo",
            )
        else:
            logger.error("Alert for person %s was rejected.", event.track_id)

    def _save(self, event: FallEvent, frame: np.ndarray) -> Path | None:
        try:
            path = save_snapshot(
                frame, self._snapshot_dir, event.track_id, event.timestamp
            )
        except Exception as error:
            logger.error(
                "Snapshot failed for person %s (%s).",
                event.track_id,
                type(error).__name__,
            )
            return None
        logger.info("Snapshot saved for person %s: %s", event.track_id, path.name)
        return path

    def _show(self, frame: np.ndarray) -> bool:
        try:
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
        except cv2.error as error:
            logger.warning(
                "Display is unavailable (%s); continuing without it.",
                type(error).__name__,
            )
            self._display = False
            return False
        self._window_shown = True
        return key in QUIT_KEYS

    def _release_source(self) -> None:
        source, self._source = self._source, None
        if source is None:
            return
        try:
            source.release()
        except Exception as error:
            logger.warning("Source release failed (%s).", type(error).__name__)

    def _cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        self._release_source()
        if self._window_shown:
            try:
                cv2.destroyAllWindows()
            except Exception as error:
                logger.warning("Closing windows failed (%s).", type(error).__name__)
        self._close_alerts()

    def _close_alerts(self) -> None:
        try:
            if not self._manager.flush(timeout=self._flush_timeout):
                logger.warning("Some alerts were still pending at shutdown.")
        except KeyboardInterrupt:
            logger.warning("Waiting for pending alerts was interrupted.")
        except Exception as error:
            logger.warning("Flushing alerts failed (%s).", type(error).__name__)
        try:
            if not self._manager.shutdown(timeout=self._shutdown_timeout):
                logger.warning("The alert worker did not stop in time.")
        except KeyboardInterrupt:
            logger.warning("Alert shutdown was interrupted.")
        except Exception as error:
            logger.warning("Alert shutdown failed (%s).", type(error).__name__)


def build_app(options: Options) -> UprightApp:
    config = load_config(options.config)
    detector = FallDetector(config)
    notifiers = build_notifiers(config)
    retry_delays_from_config(config)
    tracker = PoseTracker(config_path=options.config)
    manager = AlertManager.from_config(config, notifiers)
    return UprightApp(
        options.source,
        tracker,
        detector,
        manager,
        snapshot_dir=DEFAULT_SNAPSHOT_DIR,
        display=options.display,
    )


def main(argv: Sequence[str] | None = None) -> int:
    options = parse_args(argv)
    configure_logging()
    try:
        app = build_app(options)
    except KeyboardInterrupt:
        logger.info("Interrupted by the user.")
        return EXIT_INTERRUPTED
    except ValueError as error:
        logger.error("Configuration error: %s", error)
        return EXIT_CONFIG
    except ImportError as error:
        logger.error("A required package is missing: %s", error.name)
        return EXIT_ERROR
    except Exception as error:
        logger.error("UpRight could not start (%s).", type(error).__name__)
        return EXIT_ERROR
    return app.run()
