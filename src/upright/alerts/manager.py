from __future__ import annotations

import logging
import math
import queue
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

from upright.alerts.base import Notifier
from upright.fall_detector import FallEvent

logger = logging.getLogger(__name__)

DEFAULT_RETRY_DELAYS = (1.0, 3.0)
MAX_PENDING_ALERTS = 100
SHUTDOWN_TIMEOUT = 10.0
FORCED_STOP_TIMEOUT = 0.5
WORKER_NAME = "upright-alerts"
_STOP = object()


class _Job(NamedTuple):
    event: FallEvent
    photo_path: Path | str | None


def _clean_delays(value: object) -> tuple[float, ...]:
    message = "alerts.retry_delays must be a list of non-negative numbers."
    if isinstance(value, str) or not isinstance(value, list | tuple):
        raise ValueError(message)
    delays: list[float] = []
    for item in value:
        is_number = isinstance(item, int | float) and not isinstance(item, bool)
        if not is_number or not math.isfinite(item) or item < 0:
            raise ValueError(message)
        delays.append(float(item))
    return tuple(delays)


def retry_delays_from_config(config: Mapping[str, Any] | None) -> tuple[float, ...]:
    alerts = (config or {}).get("alerts") or {}
    if not isinstance(alerts, Mapping):
        raise ValueError("'alerts' in the config must be a mapping.")
    return _clean_delays(alerts.get("retry_delays", DEFAULT_RETRY_DELAYS))


class AlertManager:
    def __init__(
        self,
        notifiers: Iterable[Notifier],
        retry_delays: Iterable[float] = DEFAULT_RETRY_DELAYS,
        wait: Callable[[float], object] | None = None,
        max_pending: int = MAX_PENDING_ALERTS,
    ) -> None:
        self._notifiers = tuple(notifiers)
        self._retry_delays = _clean_delays(tuple(retry_delays))
        self._max_pending = max_pending
        self._stop = threading.Event()
        self._wait = wait or self._stop.wait
        self._queue: queue.Queue[Any] = queue.Queue()
        self._condition = threading.Condition()
        self._pending = 0
        self._closing = False
        self._worker = threading.Thread(target=self._run, name=WORKER_NAME, daemon=True)
        self._worker.start()

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
        notifiers: Iterable[Notifier],
        **kwargs: Any,
    ) -> AlertManager:
        return cls(notifiers, retry_delays=retry_delays_from_config(config), **kwargs)

    @property
    def retry_delays(self) -> tuple[float, ...]:
        return self._retry_delays

    def handle(self, event: FallEvent, photo_path: Path | str | None = None) -> bool:
        with self._condition:
            if self._closing:
                logger.warning(
                    "Alert for person %s rejected: manager is closed.", event.track_id
                )
                return False
            if self._pending >= self._max_pending:
                logger.warning(
                    "Alert queue is full; alert for person %s dropped.", event.track_id
                )
                return False
            self._pending += 1
            self._queue.put(_Job(event, photo_path))
        return True

    def flush(self, timeout: float | None = None) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: self._pending == 0, timeout)

    def shutdown(self, wait: bool = True, timeout: float = SHUTDOWN_TIMEOUT) -> bool:
        with self._condition:
            if not self._closing:
                self._closing = True
                self._queue.put(_STOP)
        if not wait:
            return not self._worker.is_alive()
        self._worker.join(timeout)
        if self._worker.is_alive():
            self._stop.set()
            self._worker.join(FORCED_STOP_TIMEOUT)
        return not self._worker.is_alive()

    def __enter__(self) -> AlertManager:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is _STOP:
                return
            try:
                if self._stop.is_set():
                    logger.warning(
                        "Alert for person %s dropped during shutdown.",
                        job.event.track_id,
                    )
                else:
                    self._deliver(job)
            except Exception as error:
                logger.error("Alert worker error (%s).", type(error).__name__)
            finally:
                with self._condition:
                    self._pending -= 1
                    self._condition.notify_all()

    def _deliver(self, job: _Job) -> None:
        pending = [n for n in self._notifiers if self._accepts(n, job)]
        attempts = len(self._retry_delays) + 1
        for attempt in range(attempts):
            if attempt:
                self._wait(self._retry_delays[attempt - 1])
                if self._stop.is_set():
                    self._abandon(pending, job)
                    return
            pending = [n for n in pending if not self._attempt(n, job, attempt + 1)]
            if not pending:
                return
        for notifier in pending:
            logger.error(
                "Alert channel %s failed for person %s after %s attempts.",
                type(notifier).__name__,
                job.event.track_id,
                attempts,
            )

    @staticmethod
    def _abandon(pending: list[Notifier], job: _Job) -> None:
        for notifier in pending:
            logger.error(
                "Alert channel %s abandoned for person %s during shutdown.",
                type(notifier).__name__,
                job.event.track_id,
            )

    @staticmethod
    def _accepts(notifier: Notifier, job: _Job) -> bool:
        if getattr(notifier, "requires_photo", False) and job.photo_path is None:
            logger.info(
                "Alert channel %s skipped for person %s: no photo available.",
                type(notifier).__name__,
                job.event.track_id,
            )
            return False
        return True

    @staticmethod
    def _attempt(notifier: Notifier, job: _Job, number: int) -> bool:
        name = type(notifier).__name__
        try:
            delivered = notifier.send(job.event, job.photo_path) is True
        except Exception as error:
            logger.warning(
                "Alert channel %s raised %s for person %s (attempt %s).",
                name,
                type(error).__name__,
                job.event.track_id,
                number,
            )
            return False
        if not delivered:
            logger.warning(
                "Alert channel %s failed for person %s (attempt %s).",
                name,
                job.event.track_id,
                number,
            )
        return delivered
