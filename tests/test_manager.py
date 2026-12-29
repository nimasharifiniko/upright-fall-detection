from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from upright.alerts import manager as manager_module
from upright.alerts.base import Notifier
from upright.alerts.manager import AlertManager, retry_delays_from_config
from upright.fall_detector import FallEvent

WAIT_LIMIT = 5.0


def make_event(track_id: int = 1) -> FallEvent:
    return FallEvent(
        track_id=track_id,
        timestamp=10.0,
        torso_angle_deg=85.0,
        bbox_aspect=1.8,
        hip_center_y=380.0,
        torso_length=60.0,
        suspect_since=8.5,
    )


class FakeNotifier(Notifier):
    def __init__(
        self,
        results: list[Any] | None = None,
        requires_photo: bool = False,
        gate: threading.Event | None = None,
    ) -> None:
        self.results = list(results) if results is not None else [True]
        self.requires_photo = requires_photo
        self.gate = gate
        self.calls: list[tuple[int, Path | str | None]] = []
        self.started = threading.Event()
        self.called = threading.Event()
        self._lock = threading.Lock()

    def send(self, event: FallEvent, photo_path: Path | str | None) -> bool:
        with self._lock:
            self.calls.append((event.track_id, photo_path))
            index = min(len(self.calls), len(self.results)) - 1
            outcome = self.results[index]
        self.started.set()
        self.called.set()
        if self.gate is not None:
            self.gate.wait(WAIT_LIMIT)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class Recorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, delay: float) -> None:
        self.delays.append(delay)


@pytest.fixture
def make_manager() -> Iterator[Callable[..., AlertManager]]:
    created: list[AlertManager] = []

    def factory(notifiers: list[Notifier], **kwargs: Any) -> AlertManager:
        kwargs.setdefault("wait", Recorder())
        manager = AlertManager(notifiers, **kwargs)
        created.append(manager)
        return manager

    yield factory
    for manager in created:
        manager.shutdown(timeout=1.0)


class TestDelivery:
    def test_delivers_to_all_channels(self, make_manager: Any) -> None:
        first, second = FakeNotifier(), FakeNotifier()
        manager = make_manager([first, second])
        assert manager.handle(make_event(3), "a.jpg") is True
        assert manager.flush(WAIT_LIMIT) is True
        assert first.calls == [(3, "a.jpg")]
        assert second.calls == [(3, "a.jpg")]

    def test_success_does_not_wait(self, make_manager: Any) -> None:
        recorder = Recorder()
        manager = make_manager([FakeNotifier()], wait=recorder)
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert recorder.delays == []

    def test_no_notifiers_is_harmless(self, make_manager: Any) -> None:
        manager = make_manager([])
        assert manager.handle(make_event()) is True
        assert manager.flush(WAIT_LIMIT) is True

    def test_channel_isolation_on_exception(self, make_manager: Any) -> None:
        broken = FakeNotifier([RuntimeError("boom")])
        healthy = FakeNotifier()
        manager = make_manager([broken, healthy])
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(healthy.calls) == 1
        assert len(broken.calls) == 3

    def test_channel_isolation_on_false(self, make_manager: Any) -> None:
        failing = FakeNotifier([False])
        healthy = FakeNotifier()
        manager = make_manager([failing, healthy])
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(failing.calls) == 3
        assert len(healthy.calls) == 1


class TestRetries:
    def test_exactly_three_attempts_with_delays(self, make_manager: Any) -> None:
        recorder = Recorder()
        notifier = FakeNotifier([False])
        manager = make_manager([notifier], wait=recorder)
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(notifier.calls) == 3
        assert recorder.delays == [1.0, 3.0]

    def test_default_delays_are_one_and_three(self, make_manager: Any) -> None:
        assert make_manager([]).retry_delays == (1.0, 3.0)

    def test_exceptions_count_as_failed_attempts(self, make_manager: Any) -> None:
        notifier = FakeNotifier([ValueError("x")])
        manager = make_manager([notifier])
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(notifier.calls) == 3

    def test_success_on_second_attempt_stops_retrying(self, make_manager: Any) -> None:
        recorder = Recorder()
        notifier = FakeNotifier([False, True])
        manager = make_manager([notifier], wait=recorder)
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(notifier.calls) == 2
        assert recorder.delays == [1.0]

    def test_success_on_third_attempt(self, make_manager: Any) -> None:
        recorder = Recorder()
        notifier = FakeNotifier([False, RuntimeError("x"), True])
        manager = make_manager([notifier], wait=recorder)
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(notifier.calls) == 3
        assert recorder.delays == [1.0, 3.0]

    def test_channels_retry_independently(self, make_manager: Any) -> None:
        flaky = FakeNotifier([False, False, True])
        steady = FakeNotifier([True])
        broken = FakeNotifier([False])
        manager = make_manager([flaky, steady, broken])
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(flaky.calls) == 3
        assert len(steady.calls) == 1
        assert len(broken.calls) == 3

    @pytest.mark.parametrize("value", [None, 1, "yes", [True], 0])
    def test_only_true_counts_as_success(self, make_manager: Any, value: Any) -> None:
        notifier = FakeNotifier([value])
        manager = make_manager([notifier])
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(notifier.calls) == 3

    def test_custom_delays(self, make_manager: Any) -> None:
        recorder = Recorder()
        notifier = FakeNotifier([False])
        manager = make_manager([notifier], retry_delays=[0.5], wait=recorder)
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert len(notifier.calls) == 2
        assert recorder.delays == [0.5]

    def test_failure_is_logged_once_per_channel_without_details(
        self, make_manager: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "https://api.telegram.org/bot123:SECRET/sendPhoto"
        notifier = FakeNotifier([RuntimeError(secret)])
        with caplog.at_level(logging.DEBUG, logger=manager_module.__name__):
            manager = make_manager([notifier])
            manager.handle(make_event(7), "a.jpg")
            manager.flush(WAIT_LIMIT)
        assert secret not in caplog.text
        assert "SECRET" not in caplog.text
        final = [r for r in caplog.records if "after 3 attempts" in r.getMessage()]
        assert len(final) == 1
        assert "RuntimeError" in caplog.text

    def test_no_failure_log_on_success(
        self, make_manager: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger=manager_module.__name__):
            manager = make_manager([FakeNotifier([False, True])])
            manager.handle(make_event(), "a.jpg")
            manager.flush(WAIT_LIMIT)
        assert "after 3 attempts" not in caplog.text

    def test_no_real_waiting(self, make_manager: Any) -> None:
        notifier = FakeNotifier([False])
        manager = make_manager([notifier])
        started = time.monotonic()
        manager.handle(make_event(), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert time.monotonic() - started < 1.0


class TestNonBlocking:
    def test_handle_returns_immediately_with_slow_notifier(
        self, make_manager: Any
    ) -> None:
        gate = threading.Event()
        slow = FakeNotifier(gate=gate)
        manager = make_manager([slow])
        started = time.monotonic()
        assert manager.handle(make_event(), "a.jpg") is True
        elapsed = time.monotonic() - started
        assert elapsed < 0.1
        assert slow.started.wait(WAIT_LIMIT)
        gate.set()
        assert manager.flush(WAIT_LIMIT) is True

    def test_handle_stays_fast_while_worker_is_busy(self, make_manager: Any) -> None:
        gate = threading.Event()
        slow = FakeNotifier(gate=gate)
        manager = make_manager([slow])
        manager.handle(make_event(1), "a.jpg")
        assert slow.started.wait(WAIT_LIMIT)
        started = time.monotonic()
        for index in range(2, 12):
            assert manager.handle(make_event(index), "a.jpg") is True
        assert time.monotonic() - started < 0.1
        gate.set()
        assert manager.flush(WAIT_LIMIT) is True

    def test_uses_a_single_worker_thread(self, make_manager: Any) -> None:
        before = threading.active_count()
        manager = make_manager([FakeNotifier()])
        for index in range(50):
            manager.handle(make_event(index), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert threading.active_count() == before + 1

    def test_worker_is_daemon_and_named(self, make_manager: Any) -> None:
        make_manager([])
        workers = [t for t in threading.enumerate() if t.name == "upright-alerts"]
        assert workers
        assert all(t.daemon for t in workers)

    def test_queue_limit_rejects_extra_alerts(
        self, make_manager: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        gate = threading.Event()
        slow = FakeNotifier(gate=gate)
        manager = make_manager([slow], max_pending=2)
        assert manager.handle(make_event(1), "a.jpg") is True
        assert manager.handle(make_event(2), "a.jpg") is True
        with caplog.at_level(logging.WARNING, logger=manager_module.__name__):
            assert manager.handle(make_event(3), "a.jpg") is False
        assert "dropped" in caplog.text
        gate.set()
        manager.flush(WAIT_LIMIT)
        assert [call[0] for call in slow.calls] == [1, 2]


class TestOrdering:
    def test_events_are_delivered_in_order(self, make_manager: Any) -> None:
        notifier = FakeNotifier()
        manager = make_manager([notifier])
        for index in range(20):
            manager.handle(make_event(index), f"{index}.jpg")
        manager.flush(WAIT_LIMIT)
        assert [call[0] for call in notifier.calls] == list(range(20))

    def test_order_preserved_across_retries(self, make_manager: Any) -> None:
        notifier = FakeNotifier([False, True, False, True])
        manager = make_manager([notifier])
        manager.handle(make_event(1), "a.jpg")
        manager.handle(make_event(2), "b.jpg")
        manager.flush(WAIT_LIMIT)
        assert [call[0] for call in notifier.calls] == [1, 1, 2, 2]


class TestPhotoCompatibility:
    def test_photo_channel_skipped_without_photo(self, make_manager: Any) -> None:
        photo_channel = FakeNotifier(requires_photo=True)
        text_channel = FakeNotifier(requires_photo=False)
        manager = make_manager([photo_channel, text_channel])
        manager.handle(make_event(), None)
        manager.flush(WAIT_LIMIT)
        assert photo_channel.calls == []
        assert text_channel.calls == [(1, None)]

    def test_skipped_channel_is_not_retried(self, make_manager: Any) -> None:
        recorder = Recorder()
        photo_channel = FakeNotifier([False], requires_photo=True)
        manager = make_manager([photo_channel], wait=recorder)
        manager.handle(make_event(), None)
        manager.flush(WAIT_LIMIT)
        assert photo_channel.calls == []
        assert recorder.delays == []

    def test_both_channels_with_photo(self, make_manager: Any) -> None:
        photo_channel = FakeNotifier(requires_photo=True)
        text_channel = FakeNotifier()
        manager = make_manager([photo_channel, text_channel])
        manager.handle(make_event(), Path("a.jpg"))
        manager.flush(WAIT_LIMIT)
        assert photo_channel.calls == [(1, Path("a.jpg"))]
        assert text_channel.calls == [(1, Path("a.jpg"))]

    def test_notifier_without_attribute_is_treated_as_photo_free(
        self, make_manager: Any
    ) -> None:
        class Legacy:
            def __init__(self) -> None:
                self.calls = 0

            def send(self, event: FallEvent, photo_path: Any) -> bool:
                self.calls += 1
                return True

        legacy = Legacy()
        manager = make_manager([legacy])
        manager.handle(make_event(), None)
        manager.flush(WAIT_LIMIT)
        assert legacy.calls == 1

    def test_real_notifiers_declare_capability(self) -> None:
        from upright.alerts.sms import SmsNotifier
        from upright.alerts.telegram import TelegramNotifier

        assert TelegramNotifier.requires_photo is True
        assert SmsNotifier.requires_photo is False
        assert Notifier.requires_photo is False


class TestFlush:
    def test_flush_waits_for_completion(self, make_manager: Any) -> None:
        gate = threading.Event()
        notifier = FakeNotifier(gate=gate)
        manager = make_manager([notifier])
        manager.handle(make_event(), "a.jpg")
        assert notifier.started.wait(WAIT_LIMIT)
        assert manager.flush(0.05) is False
        gate.set()
        assert manager.flush(WAIT_LIMIT) is True
        assert len(notifier.calls) == 1

    def test_flush_on_empty_manager(self, make_manager: Any) -> None:
        assert make_manager([]).flush(0.0) is True

    def test_flush_counts_queued_alerts(self, make_manager: Any) -> None:
        gate = threading.Event()
        notifier = FakeNotifier(gate=gate)
        manager = make_manager([notifier])
        manager.handle(make_event(1), "a.jpg")
        manager.handle(make_event(2), "b.jpg")
        assert notifier.started.wait(WAIT_LIMIT)
        gate.set()
        assert manager.flush(WAIT_LIMIT) is True
        assert len(notifier.calls) == 2


class TestShutdown:
    def test_shutdown_after_drain(self) -> None:
        notifier = FakeNotifier()
        manager = AlertManager([notifier], wait=Recorder())
        manager.handle(make_event(), "a.jpg")
        assert manager.shutdown() is True
        assert len(notifier.calls) == 1
        assert not manager._worker.is_alive()

    def test_shutdown_is_idempotent(self) -> None:
        manager = AlertManager([], wait=Recorder())
        assert manager.shutdown() is True
        assert manager.shutdown() is True

    def test_handle_after_shutdown_is_rejected(self) -> None:
        notifier = FakeNotifier()
        manager = AlertManager([notifier], wait=Recorder())
        manager.shutdown()
        assert manager.handle(make_event(), "a.jpg") is False
        assert notifier.calls == []

    def test_shutdown_never_blocks_on_stuck_notifier(self) -> None:
        gate = threading.Event()
        stuck = FakeNotifier(gate=gate)
        manager = AlertManager([stuck], wait=Recorder())
        manager.handle(make_event(), "a.jpg")
        assert stuck.started.wait(WAIT_LIMIT)
        started = time.monotonic()
        result = manager.shutdown(timeout=0.1)
        elapsed = time.monotonic() - started
        assert result is False
        assert elapsed < 2.0
        gate.set()
        manager._worker.join(WAIT_LIMIT)
        assert not manager._worker.is_alive()

    def test_shutdown_without_wait_returns_quickly(self) -> None:
        gate = threading.Event()
        stuck = FakeNotifier(gate=gate)
        manager = AlertManager([stuck], wait=Recorder())
        manager.handle(make_event(), "a.jpg")
        assert stuck.started.wait(WAIT_LIMIT)
        started = time.monotonic()
        assert manager.shutdown(wait=False) is False
        assert time.monotonic() - started < 0.5
        gate.set()
        manager._worker.join(WAIT_LIMIT)
        assert not manager._worker.is_alive()

    def test_shutdown_interrupts_default_retry_delay(self) -> None:
        notifier = FakeNotifier([False])
        manager = AlertManager([notifier], retry_delays=[30, 30])
        manager.handle(make_event(), "a.jpg")
        assert notifier.called.wait(WAIT_LIMIT)
        started = time.monotonic()
        assert manager.shutdown(timeout=0.2) is True
        assert time.monotonic() - started < 2.0
        assert len(notifier.calls) == 1

    def test_pending_alerts_are_delivered_before_stop(self) -> None:
        notifier = FakeNotifier()
        manager = AlertManager([notifier], wait=Recorder())
        for index in range(10):
            manager.handle(make_event(index), "a.jpg")
        assert manager.shutdown(timeout=WAIT_LIMIT) is True
        assert [call[0] for call in notifier.calls] == list(range(10))

    def test_context_manager_shuts_down(self) -> None:
        notifier = FakeNotifier()
        with AlertManager([notifier], wait=Recorder()) as manager:
            manager.handle(make_event(), "a.jpg")
        assert len(notifier.calls) == 1
        assert not manager._worker.is_alive()

    def test_no_thread_leak_after_many_managers(self) -> None:
        before = threading.active_count()
        for _ in range(5):
            manager = AlertManager([FakeNotifier()], wait=Recorder())
            manager.handle(make_event(), "a.jpg")
            manager.shutdown(timeout=WAIT_LIMIT)
        assert threading.active_count() == before


class TestWorkerSurvival:
    def test_raising_notifier_does_not_kill_worker(self, make_manager: Any) -> None:
        broken = FakeNotifier([RuntimeError("x")], requires_photo=False)
        manager = make_manager([broken])
        manager.handle(make_event(1), "a.jpg")
        manager.flush(WAIT_LIMIT)
        assert manager._worker.is_alive()
        broken.results = [True]
        broken.calls.clear()
        manager.handle(make_event(2), "b.jpg")
        assert manager.flush(WAIT_LIMIT) is True
        assert [call[0] for call in broken.calls] == [2]

    def test_base_exception_free_unexpected_error_in_delivery(
        self, make_manager: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        notifier = FakeNotifier()
        manager = make_manager([notifier])

        original = manager._deliver
        state = {"first": True}

        def flaky(job: Any) -> None:
            if state["first"]:
                state["first"] = False
                raise RuntimeError("internal")
            original(job)

        monkeypatch.setattr(manager, "_deliver", flaky)
        manager.handle(make_event(1), "a.jpg")
        manager.handle(make_event(2), "b.jpg")
        assert manager.flush(WAIT_LIMIT) is True
        assert [call[0] for call in notifier.calls] == [2]

    def test_raising_wait_does_not_kill_worker(self, make_manager: Any) -> None:
        calls: list[float] = []

        def exploding(delay: float) -> None:
            calls.append(delay)
            raise RuntimeError("wait failed")

        notifier = FakeNotifier([False])
        manager = make_manager([notifier], wait=exploding)
        manager.handle(make_event(1), "a.jpg")
        assert manager.flush(WAIT_LIMIT) is True
        assert manager._worker.is_alive()
        notifier.results = [True]
        notifier.calls.clear()
        manager.handle(make_event(2), "b.jpg")
        assert manager.flush(WAIT_LIMIT) is True
        assert [call[0] for call in notifier.calls] == [2]


class TestConfig:
    def test_from_config_reads_delays(self, make_manager: Any) -> None:
        manager = AlertManager.from_config(
            {"alerts": {"retry_delays": [2, 4, 6]}}, [], wait=Recorder()
        )
        try:
            assert manager.retry_delays == (2.0, 4.0, 6.0)
        finally:
            manager.shutdown()

    def test_defaults_when_missing(self) -> None:
        assert retry_delays_from_config(None) == (1.0, 3.0)
        assert retry_delays_from_config({}) == (1.0, 3.0)
        assert retry_delays_from_config({"alerts": {}}) == (1.0, 3.0)

    def test_project_config_matches_required_delays(self) -> None:
        import yaml

        path = Path(__file__).resolve().parents[1] / "config.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert retry_delays_from_config(data) == (1.0, 3.0)

    @pytest.mark.parametrize(
        "value", ["1,3", 5, [-1], [True], ["a"], [float("inf")], [float("nan")]]
    )
    def test_invalid_delays(self, value: Any) -> None:
        with pytest.raises(ValueError):
            retry_delays_from_config({"alerts": {"retry_delays": value}})

    def test_invalid_alerts_section(self) -> None:
        with pytest.raises(ValueError):
            retry_delays_from_config({"alerts": [1]})

    def test_constructor_rejects_invalid_delays(self) -> None:
        with pytest.raises(ValueError):
            AlertManager([], retry_delays=[-1])


class TestWithRealNotifiers:
    def test_sms_mock_and_photo_only_channel(
        self, make_manager: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from upright.alerts.sms import SmsNotifier

        sms = SmsNotifier(env_file=None)
        photo_channel = FakeNotifier(requires_photo=True)
        manager = make_manager([photo_channel, sms])
        assert manager.handle(make_event(), None) is True
        assert manager.flush(WAIT_LIMIT) is True
        assert photo_channel.calls == []
