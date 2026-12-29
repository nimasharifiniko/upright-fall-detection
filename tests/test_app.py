from __future__ import annotations

import logging
import runpy
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from upright import app as app_module
from upright.alerts.base import Notifier
from upright.alerts.manager import AlertManager
from upright.alerts.sms import SmsConfigError
from upright.app import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_INTERRUPTED,
    EXIT_OK,
    ConfigError,
    UprightApp,
    build_notifiers,
    describe_source,
    load_config,
    main,
    parse_args,
    parse_source,
)
from upright.fall_detector import FallDetector, FallEvent
from upright.logging_setup import configure_logging
from upright.pose import Person
from upright.snapshot import SnapshotError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
WIDTH, HEIGHT, FPS = 640, 480, 30
STAND_FRAMES = 45
LYING_FRAMES = 75
TOTAL_FRAMES = STAND_FRAMES + LYING_FRAMES
CONFIRM_INDEX = STAND_FRAMES + 45
SECRET_URL = "rtsp://admin:S3cretPass@192.168.1.20:554/stream1?token=abc123"
ENV_NAMES = (
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "SMS_TO",
    "SMS_FROM",
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
)


def keypoints(shoulders: tuple[float, float], hips: tuple[float, float]) -> np.ndarray:
    array = np.zeros((17, 3), dtype=np.float32)
    shoulder_x, shoulder_y = shoulders
    hip_x, hip_y = hips
    array[5] = (shoulder_x - 10, shoulder_y - 5, 1.0)
    array[6] = (shoulder_x + 10, shoulder_y + 5, 1.0)
    array[11] = (hip_x - 10, hip_y - 5, 1.0)
    array[12] = (hip_x + 10, hip_y + 5, 1.0)
    return array


def standing(track_id: int, cx: float = 300.0) -> Person:
    return Person(
        track_id=track_id,
        bbox=(cx - 40, 100.0, cx + 40, 400.0),
        keypoints=keypoints((cx, 150.0), (cx, 260.0)),
    )


def lying(track_id: int, cx: float = 300.0) -> Person:
    return Person(
        track_id=track_id,
        bbox=(cx - 140, 350.0, cx + 50, 450.0),
        keypoints=keypoints((cx - 110, 390.0), (cx, 400.0)),
    )


class ScriptedTracker:
    def __init__(self, script: Callable[[int], list[Person]]) -> None:
        self.script = script
        self.calls = 0

    def process(self, frame: np.ndarray) -> list[Person]:
        index = self.calls
        self.calls += 1
        return self.script(index)


def one_fall(track_id: int = 7) -> ScriptedTracker:
    def script(index: int) -> list[Person]:
        if index < STAND_FRAMES:
            return [standing(track_id)]
        return [lying(track_id)]

    return ScriptedTracker(script)


def no_fall(track_id: int = 7) -> ScriptedTracker:
    return ScriptedTracker(lambda index: [standing(track_id)])


def two_people() -> ScriptedTracker:
    def script(index: int) -> list[Person]:
        first = standing(1, cx=120.0)
        if index < STAND_FRAMES:
            return [first, standing(2, cx=450.0)]
        return [first, lying(2, cx=450.0)]

    return ScriptedTracker(script)


class FakeManager:
    def __init__(self, journal: list[str] | None = None) -> None:
        self.journal = journal if journal is not None else []
        self.handled: list[tuple[FallEvent, Path | str | None, int]] = []
        self.flush_calls: list[float | None] = []
        self.shutdown_calls: list[float] = []
        self.tracker: ScriptedTracker | None = None
        self.flush_result: Any = True
        self.flush_error: BaseException | None = None
        self.shutdown_result: Any = True

    def handle(self, event: FallEvent, photo_path: Path | str | None = None) -> bool:
        calls = self.tracker.calls if self.tracker is not None else -1
        self.handled.append((event, photo_path, calls))
        return True

    def flush(self, timeout: float | None = None) -> bool:
        self.journal.append("flush")
        self.flush_calls.append(timeout)
        if self.flush_error is not None:
            raise self.flush_error
        return self.flush_result

    def shutdown(self, wait: bool = True, timeout: float = 10.0) -> bool:
        self.journal.append("shutdown")
        self.shutdown_calls.append(timeout)
        return self.shutdown_result


class FakeSource:
    def __init__(
        self,
        frames: int,
        *,
        is_file: bool = False,
        start: float = 0.0,
        end: str = "eof",
        journal: list[str] | None = None,
        release_error: Exception | None = None,
    ) -> None:
        self.total = frames
        self.is_file = is_file
        self.start = start
        self.end = end
        self.journal = journal if journal is not None else []
        self.release_error = release_error
        self.index = 0
        self.released = 0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self.index >= self.total:
            if self.end == "interrupt":
                raise KeyboardInterrupt
            return False, None, 0.0
        frame = np.full((HEIGHT, WIDTH, 3), 80, dtype=np.uint8)
        timestamp = self.start + self.index / FPS
        self.index += 1
        return True, frame, timestamp

    def release(self) -> None:
        self.released += 1
        self.journal.append("release")
        if self.release_error is not None:
            raise self.release_error


class GuiSpy:
    def __init__(self) -> None:
        self.shown: list[np.ndarray] = []
        self.keys: list[int] = []
        self.destroyed = 0
        self.other_calls: list[str] = []

    def imshow(self, name: str, frame: np.ndarray) -> None:
        self.shown.append(frame.copy())

    def wait_key(self, delay: int = 0) -> int:
        return self.keys.pop(0) if self.keys else -1

    def destroy_all(self) -> None:
        self.destroyed += 1

    def other(self, label: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            self.other_calls.append(label)
            return 1

        return call


@pytest.fixture
def gui(monkeypatch: pytest.MonkeyPatch) -> GuiSpy:
    spy = GuiSpy()
    monkeypatch.setattr(cv2, "imshow", spy.imshow)
    monkeypatch.setattr(cv2, "waitKey", spy.wait_key)
    monkeypatch.setattr(cv2, "destroyAllWindows", spy.destroy_all)
    for name in ("namedWindow", "destroyWindow", "getWindowProperty", "setWindowTitle"):
        monkeypatch.setattr(cv2, name, spy.other(name))
    return spy


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_NAMES:
        monkeypatch.setenv(name, "")


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "clip with spaces.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT)
    )
    if not writer.isOpened():
        writer.release()
        pytest.skip("cv2.VideoWriter (MJPG) is not available on this system")
    for _ in range(TOTAL_FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), 80, dtype=np.uint8))
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("cv2.VideoWriter did not produce a readable video file")
    return path


@pytest.fixture
def snapshots(tmp_path: Path) -> Path:
    return tmp_path / "snapshots"


def make_detector() -> FallDetector:
    return FallDetector(load_config(CONFIG_PATH))


def make_app(
    snapshots: Path,
    tracker: ScriptedTracker,
    manager: Any,
    source: Any,
    **kwargs: Any,
) -> UprightApp:
    if isinstance(manager, FakeManager):
        manager.tracker = tracker
    kwargs.setdefault("display", False)
    kwargs.setdefault("sleep", lambda delay: None)
    factory: Callable[[Any], Any]
    if isinstance(source, FakeSource):

        def factory(spec: Any) -> Any:
            return source

    else:
        factory = kwargs.pop("source_factory", None) or app_module.FrameSource
    return UprightApp(
        source if not isinstance(source, FakeSource) else 0,
        tracker,
        make_detector(),
        manager,
        source_factory=factory,
        snapshot_dir=snapshots,
        **kwargs,
    )


def red_mask(frame: np.ndarray) -> np.ndarray:
    blue, green, red = frame[..., 0], frame[..., 1], frame[..., 2]
    return (red > 200) & (green < 80) & (blue < 80)


def jpg_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.jpg")) if folder.exists() else []


class FakeNotifier(Notifier):
    def __init__(self, requires_photo: bool = False) -> None:
        self.requires_photo = requires_photo
        self.calls: list[tuple[int, Path | str | None]] = []

    def send(self, event: FallEvent, photo_path: Path | str | None) -> bool:
        self.calls.append((event.track_id, photo_path))
        return True


@pytest.fixture
def real_manager() -> Iterator[Callable[..., AlertManager]]:
    created: list[AlertManager] = []

    def factory(notifiers: list[Notifier]) -> AlertManager:
        manager = AlertManager(notifiers, wait=lambda delay: None)
        created.append(manager)
        return manager

    yield factory
    for manager in created:
        manager.shutdown(timeout=1.0)


def worker_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "upright-alerts"]


class TestCommandLine:
    def test_defaults(self) -> None:
        options = parse_args([])
        assert options.source == 0
        assert options.config == PROJECT_ROOT / "config.yaml"
        assert options.display is True

    def test_webcam_index_is_converted(self) -> None:
        assert parse_args(["--source", "0"]).source == 0
        assert parse_args(["--source", "2"]).source == 2
        assert isinstance(parse_args(["--source", "1"]).source, int)

    def test_path_with_spaces(self) -> None:
        path = "data/test_videos/Test CCTV.mp4"
        assert parse_args(["--source", path]).source == path

    def test_rtsp_url_stays_a_string(self) -> None:
        assert parse_args(["--source", SECRET_URL]).source == SECRET_URL

    def test_no_display_flag(self) -> None:
        assert parse_args(["--no-display"]).display is False

    def test_config_path(self) -> None:
        options = parse_args(["--config", "other.yaml"])
        assert options.config == Path("other.yaml")

    def test_parse_source_edge_cases(self) -> None:
        assert parse_source(" 3 ") == 3
        assert parse_source("3.mp4") == "3.mp4"
        assert parse_source("clip 1.mp4") == "clip 1.mp4"

    def test_unknown_option_exits_with_2(self) -> None:
        with pytest.raises(SystemExit) as caught:
            parse_args(["--unknown"])
        assert caught.value.code == 2

    def test_module_entry_point_uses_main_exit_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app_module, "main", lambda: 7)
        monkeypatch.setattr(sys, "argv", ["upright"])
        with pytest.raises(SystemExit) as caught:
            runpy.run_module("upright", run_name="__main__")
        assert caught.value.code == 7

    def test_help_exits_zero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["upright", "--help"])
        with pytest.raises(SystemExit) as caught:
            runpy.run_module("upright", run_name="__main__")
        assert caught.value.code == 0
        assert "--no-display" in capsys.readouterr().out


class TestSourceDescription:
    def test_rtsp_credentials_are_removed(self) -> None:
        text = describe_source(SECRET_URL)
        assert text == "rtsp://192.168.1.20:554/..."
        for secret in ("admin", "S3cretPass", "abc123", "token"):
            assert secret not in text

    def test_rtsp_without_credentials(self) -> None:
        assert describe_source("rtsp://camera.local") == "rtsp://camera.local"

    def test_malformed_rtsp_is_generic(self) -> None:
        assert describe_source("rtsp://user:pw@host:notaport/x") == "RTSP stream"

    def test_webcam_and_file(self) -> None:
        assert describe_source(0) == "webcam 0"
        assert describe_source("C:/private/folder/Test CCTV.mp4") == "Test CCTV.mp4"


class TestConfigLoading:
    def test_project_config_loads(self) -> None:
        config = load_config(CONFIG_PATH)
        assert "fall_detection" in config
        assert "pose" in config
        assert config["alerts"]["sms"]["provider"] == "mock"
        assert config["alerts"]["retry_delays"] == [1, 3]

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError):
            load_config(tmp_path / "missing.yaml")

    def test_not_a_mapping(self, tmp_path: Path) -> None:
        path = tmp_path / "c.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(path)

    def test_invalid_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "c.yaml"
        path.write_text("a: [unclosed\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(path)

    def test_empty_file(self, tmp_path: Path) -> None:
        path = tmp_path / "c.yaml"
        path.write_text("", encoding="utf-8")
        assert load_config(path) == {}


class TestNotifierSelection:
    def test_telegram_skipped_without_credentials(self) -> None:
        notifiers = build_notifiers(load_config(CONFIG_PATH))
        assert [type(n).__name__ for n in notifiers] == ["SmsNotifier"]

    def test_telegram_added_with_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:fake")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
        monkeypatch.setattr(app_module, "TelegramNotifier", FakeNotifier)
        notifiers = build_notifiers(load_config(CONFIG_PATH))
        assert [type(n).__name__ for n in notifiers] == [
            "FakeNotifier",
            "SmsNotifier",
        ]

    def test_telegram_needs_both_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:fake")
        monkeypatch.setattr(app_module, "TelegramNotifier", FakeNotifier)
        assert len(build_notifiers(load_config(CONFIG_PATH))) == 1

    def test_sms_provider_comes_from_config(self) -> None:
        config = {"alerts": {"sms": {"provider": "twilio"}}}
        with pytest.raises(SmsConfigError):
            build_notifiers(config)

    def test_credentials_are_not_logged(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:TOPSECRET")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "999888")
        monkeypatch.setattr(app_module, "TelegramNotifier", FakeNotifier)
        with caplog.at_level(logging.DEBUG):
            build_notifiers(load_config(CONFIG_PATH))
        assert "TOPSECRET" not in caplog.text
        assert "999888" not in caplog.text


class TestOneConfirmedFall:
    def test_single_event_snapshot_and_alert(
        self, video: Path, snapshots: Path, gui: GuiSpy
    ) -> None:
        tracker = one_fall(track_id=7)
        manager = FakeManager()
        app = make_app(snapshots, tracker, manager, video, display=True)
        assert app.run() == EXIT_OK

        assert len(manager.handled) == 1
        event, photo, _ = manager.handled[0]
        assert event.track_id == 7

        files = jpg_files(snapshots)
        assert len(files) == 1
        assert Path(photo) == files[0]
        assert "_7_t" in files[0].name

        image = cv2.imread(str(files[0]))
        assert image is not None
        assert image.shape == (HEIGHT, WIDTH, 3)
        assert red_mask(image).sum() > 300

    def test_red_box_stays_on_every_frame_after_confirmation(
        self, video: Path, snapshots: Path, gui: GuiSpy
    ) -> None:
        tracker = one_fall()
        manager = FakeManager()
        app = make_app(snapshots, tracker, manager, video, display=True)
        app.run()

        assert len(gui.shown) == TOTAL_FRAMES
        _, _, calls_at_handle = manager.handled[0]
        confirm_index = calls_at_handle - 1
        assert confirm_index == CONFIRM_INDEX
        counts = [int(red_mask(frame).sum()) for frame in gui.shown]
        assert all(count == 0 for count in counts[:confirm_index])
        assert all(count > 300 for count in counts[confirm_index:])

    def test_one_snapshot_for_many_confirmed_frames(
        self, video: Path, snapshots: Path
    ) -> None:
        manager = FakeManager()
        app = make_app(snapshots, one_fall(), manager, video)
        app.run()
        assert app.frames == TOTAL_FRAMES
        assert len(manager.handled) == 1
        assert len(jpg_files(snapshots)) == 1

    def test_snapshot_contains_the_overlay_not_the_raw_frame(
        self, video: Path, snapshots: Path
    ) -> None:
        manager = FakeManager()
        make_app(snapshots, one_fall(), manager, video).run()
        image = cv2.imread(str(jpg_files(snapshots)[0]))
        ys, xs = np.nonzero(red_mask(image))
        assert xs.min() >= 150 and xs.max() <= 360
        assert ys.min() >= 300

    def test_event_keeps_fall_detector_values(
        self, video: Path, snapshots: Path
    ) -> None:
        manager = FakeManager()
        make_app(snapshots, one_fall(), manager, video).run()
        event = manager.handled[0][0]
        assert event.torso_angle_deg is not None and event.torso_angle_deg > 80
        assert event.bbox_aspect is not None and event.bbox_aspect > 1.1

    def test_real_alert_manager_receives_event_and_photo(
        self, video: Path, snapshots: Path, real_manager: Any
    ) -> None:
        photo_channel = FakeNotifier(requires_photo=True)
        text_channel = FakeNotifier()
        manager = real_manager([photo_channel, text_channel])
        app = make_app(snapshots, one_fall(), manager, video)
        assert app.run() == EXIT_OK
        assert len(photo_channel.calls) == 1
        assert len(text_channel.calls) == 1
        track_id, photo = photo_channel.calls[0]
        assert track_id == 7
        assert Path(photo) == jpg_files(snapshots)[0]


class TestNoFall:
    def test_upright_person_produces_nothing(
        self, video: Path, snapshots: Path, gui: GuiSpy
    ) -> None:
        manager = FakeManager()
        app = make_app(snapshots, no_fall(), manager, video, display=True)
        assert app.run() == EXIT_OK
        assert manager.handled == []
        assert jpg_files(snapshots) == []
        assert not snapshots.exists()
        assert all(not red_mask(frame).any() for frame in gui.shown)

    def test_empty_frames_are_fine(self, video: Path, snapshots: Path) -> None:
        manager = FakeManager()
        tracker = ScriptedTracker(lambda index: [])
        app = make_app(snapshots, tracker, manager, video)
        assert app.run() == EXIT_OK
        assert app.frames == TOTAL_FRAMES
        assert manager.handled == []


class TestMultiplePeople:
    def test_only_the_fallen_person_is_reported(
        self, video: Path, snapshots: Path, gui: GuiSpy
    ) -> None:
        manager = FakeManager()
        app = make_app(snapshots, two_people(), manager, video, display=True)
        assert app.run() == EXIT_OK

        assert [item[0].track_id for item in manager.handled] == [2]
        files = jpg_files(snapshots)
        assert len(files) == 1
        assert "_2_t" in files[0].name

        final = gui.shown[-1]
        ys, xs = np.nonzero(red_mask(final))
        assert xs.min() >= 300
        assert not red_mask(final[:, :200]).any()

    def test_states_are_independent(self, video: Path, snapshots: Path) -> None:
        detector = make_detector()
        manager = FakeManager()
        tracker = two_people()
        app = UprightApp(
            video,
            tracker,
            detector,
            manager,
            snapshot_dir=snapshots,
            display=False,
        )
        app.run()
        assert detector.get_state(1).value == "NORMAL"
        assert detector.get_state(2).value == "FALL_CONFIRMED"

    def test_two_people_falling_get_two_alerts(
        self, video: Path, snapshots: Path
    ) -> None:
        def script(index: int) -> list[Person]:
            if index < STAND_FRAMES:
                return [standing(1, 120.0), standing(2, 450.0)]
            return [lying(1, 150.0), lying(2, 450.0)]

        manager = FakeManager()
        make_app(snapshots, ScriptedTracker(script), manager, video).run()
        assert sorted(item[0].track_id for item in manager.handled) == [1, 2]
        assert len(jpg_files(snapshots)) == 2


class TestSnapshotFailure:
    def test_failed_snapshot_still_alerts_without_photo(
        self,
        video: Path,
        snapshots: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def broken(*args: Any, **kwargs: Any) -> Path:
            raise SnapshotError("C:/Users/secret-name/snapshots is not writable")

        monkeypatch.setattr(app_module, "save_snapshot", broken)
        manager = FakeManager()
        app = make_app(snapshots, one_fall(), manager, video)
        with caplog.at_level(logging.DEBUG):
            assert app.run() == EXIT_OK
        assert len(manager.handled) == 1
        assert manager.handled[0][1] is None
        assert app.frames == TOTAL_FRAMES
        assert "SnapshotError" in caplog.text
        assert "secret-name" not in caplog.text

    def test_sms_still_delivered_and_telegram_skipped(
        self,
        video: Path,
        snapshots: Path,
        monkeypatch: pytest.MonkeyPatch,
        real_manager: Any,
    ) -> None:
        def broken(*args: Any, **kwargs: Any) -> Path:
            raise OSError("disk full")

        monkeypatch.setattr(app_module, "save_snapshot", broken)
        photo_channel = FakeNotifier(requires_photo=True)
        sms_channel = FakeNotifier()
        manager = real_manager([photo_channel, sms_channel])
        assert make_app(snapshots, one_fall(), manager, video).run() == EXIT_OK
        assert photo_channel.calls == []
        assert sms_channel.calls == [(7, None)]

    def test_overlay_failure_does_not_stop_the_alert(
        self, video: Path, snapshots: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*args: Any, **kwargs: Any) -> Any:
            raise ValueError("box lies outside the frame.")

        monkeypatch.setattr(app_module, "draw_fall", broken)
        manager = FakeManager()
        assert make_app(snapshots, one_fall(), manager, video).run() == EXIT_OK
        assert len(manager.handled) == 1

    def test_handle_failure_does_not_crash(
        self,
        video: Path,
        snapshots: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        manager = FakeManager()

        def broken(*args: Any, **kwargs: Any) -> bool:
            raise RuntimeError("https://api.telegram.org/botSECRET/x")

        manager.handle = broken
        app = make_app(snapshots, one_fall(), manager, video)
        with caplog.at_level(logging.DEBUG):
            assert app.run() == EXIT_OK
        assert "RuntimeError" in caplog.text
        assert "SECRET" not in caplog.text

    def test_rejected_alert_is_logged(
        self, video: Path, snapshots: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        manager = FakeManager()
        manager.handle = lambda event, photo_path=None: False
        app = make_app(snapshots, one_fall(), manager, video)
        with caplog.at_level(logging.INFO):
            assert app.run() == EXIT_OK
        assert "was rejected" in caplog.text


class TestNoDisplay:
    def test_no_gui_function_is_called(
        self, video: Path, snapshots: Path, gui: GuiSpy
    ) -> None:
        manager = FakeManager()
        app = make_app(snapshots, one_fall(), manager, video, display=False)
        assert app.run() == EXIT_OK
        assert gui.shown == []
        assert gui.destroyed == 0
        assert gui.other_calls == []
        assert len(manager.handled) == 1

    def test_main_with_no_display_flag(
        self,
        video: Path,
        snapshots: Path,
        gui: GuiSpy,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(app_module, "configure_logging", lambda: None)
        monkeypatch.setattr(app_module, "DEFAULT_SNAPSHOT_DIR", snapshots)
        monkeypatch.setattr(app_module, "PoseTracker", lambda config_path: one_fall())
        with caplog.at_level(logging.INFO):
            code = main(
                [
                    "--source",
                    str(video),
                    "--config",
                    str(CONFIG_PATH),
                    "--no-display",
                ]
            )
        assert code == EXIT_OK
        assert gui.shown == []
        assert gui.destroyed == 0
        assert gui.other_calls == []
        assert len(jpg_files(snapshots)) == 1
        assert "SMS (mock) for person 7" in caplog.text
        assert "Fall confirmed for person 7" in caplog.text
        assert worker_threads() == []

    def test_display_is_used_when_enabled(
        self, video: Path, snapshots: Path, gui: GuiSpy
    ) -> None:
        app = make_app(snapshots, no_fall(), FakeManager(), video, display=True)
        assert app.run() == EXIT_OK
        assert len(gui.shown) == TOTAL_FRAMES
        assert gui.destroyed == 1

    def test_display_error_disables_the_window(
        self,
        video: Path,
        snapshots: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def broken(*args: Any, **kwargs: Any) -> None:
            raise cv2.error("no display available")

        monkeypatch.setattr(cv2, "imshow", broken)
        manager = FakeManager()
        app = make_app(snapshots, one_fall(), manager, video, display=True)
        with caplog.at_level(logging.INFO):
            assert app.run() == EXIT_OK
        assert len(manager.handled) == 1
        assert "Display is unavailable" in caplog.text


class TestReconnect:
    def build(
        self,
        snapshots: Path,
        manager: Any,
        failing_attempts: int = 1,
    ) -> tuple[UprightApp, list[FakeSource], list[float], list[int]]:
        sources: list[FakeSource] = []
        sleeps: list[float] = []
        attempts: list[int] = []

        def script(index: int) -> list[Person]:
            if index < STAND_FRAMES:
                return [standing(1)]
            if index < 95:
                return [lying(1)]
            if index < 95 + STAND_FRAMES:
                return [standing(2)]
            return [lying(2)]

        def factory(spec: Any) -> FakeSource:
            attempts.append(1)
            if len(attempts) == 1:
                source = FakeSource(95)
            elif len(attempts) <= 1 + failing_attempts:
                raise ConnectionError(f"cannot reach {SECRET_URL}")
            else:
                source = FakeSource(100, start=100.0, end="interrupt")
            sources.append(source)
            return source

        app = UprightApp(
            SECRET_URL,
            ScriptedTracker(script),
            make_detector(),
            manager,
            source_factory=factory,
            snapshot_dir=snapshots,
            display=False,
            sleep=sleeps.append,
        )
        return app, sources, sleeps, attempts

    def test_reconnects_after_disconnect(
        self, snapshots: Path, real_manager: Any
    ) -> None:
        notifier = FakeNotifier()
        manager = real_manager([notifier])
        app, sources, sleeps, attempts = self.build(snapshots, manager)
        assert app.run() == EXIT_INTERRUPTED
        assert sources[0].released == 1
        assert len(attempts) == 3
        assert sleeps == [5.0, 5.0]
        assert [call[0] for call in notifier.calls] == [1, 2]

    def test_alert_worker_survives_reconnection(
        self, snapshots: Path, real_manager: Any
    ) -> None:
        notifier = FakeNotifier()
        manager = real_manager([notifier])
        app, sources, sleeps, attempts = self.build(snapshots, manager)
        app.run()
        assert 2 in [call[0] for call in notifier.calls]
        assert sources[-1].released == 1
        assert worker_threads() == []

    def test_first_reconnect_attempt_succeeds(
        self, snapshots: Path, real_manager: Any
    ) -> None:
        manager = FakeManager()
        app, sources, sleeps, attempts = self.build(
            snapshots, manager, failing_attempts=0
        )
        app.run()
        assert sleeps == [5.0]
        assert len(attempts) == 2

    def test_default_delay_is_five_seconds(self) -> None:
        assert app_module.RECONNECT_DELAY_SECONDS == 5.0

    def test_logs_are_redacted(
        self, snapshots: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        app, *_ = self.build(snapshots, FakeManager())
        with caplog.at_level(logging.DEBUG):
            app.run()
        for secret in ("S3cretPass", "admin", "abc123", "cannot reach"):
            assert secret not in caplog.text
        assert "Source disconnected: rtsp://192.168.1.20:554/..." in caplog.text
        assert "Reconnect attempt 1 failed (ConnectionError)" in caplog.text
        assert "Reconnected to rtsp://192.168.1.20:554/... after 2 attempt(s)" in (
            caplog.text
        )

    def test_end_of_video_file_is_not_a_disconnect(self, snapshots: Path) -> None:
        sleeps: list[float] = []
        calls: list[int] = []
        source = FakeSource(10, is_file=True)

        def factory(spec: Any) -> FakeSource:
            calls.append(1)
            return source

        app = UprightApp(
            "clip.mp4",
            no_fall(),
            make_detector(),
            FakeManager(),
            source_factory=factory,
            snapshot_dir=snapshots,
            display=False,
            sleep=sleeps.append,
        )
        assert app.run() == EXIT_OK
        assert calls == [1]
        assert sleeps == []
        assert source.released == 1

    def test_short_read_glitches_do_not_reconnect(self, snapshots: Path) -> None:
        sleeps: list[float] = []
        reads = iter(
            [(False, None, 0.0), (False, None, 0.0)]
            + [(True, np.zeros((HEIGHT, WIDTH, 3), np.uint8), 1.0)]
            + [(False, None, 0.0)] * 3
        )

        class Glitchy(FakeSource):
            def read(self) -> tuple[bool, np.ndarray | None, float]:
                try:
                    return next(reads)
                except StopIteration:
                    raise KeyboardInterrupt from None

        calls: list[int] = []

        def factory(spec: Any) -> Glitchy:
            calls.append(1)
            return Glitchy(0)

        app = UprightApp(
            0,
            no_fall(),
            make_detector(),
            FakeManager(),
            source_factory=factory,
            snapshot_dir=snapshots,
            display=False,
            sleep=sleeps.append,
        )
        assert app.run() == EXIT_INTERRUPTED
        assert app.frames == 1
        assert len(calls) == 2
        assert sleeps == [5.0]


class TestShutdown:
    def run_variant(
        self, snapshots: Path, variant: str, gui: GuiSpy
    ) -> tuple[int, FakeSource, FakeManager, list[str]]:
        journal: list[str] = []
        manager = FakeManager(journal)
        tracker = no_fall()
        display = variant != "eof"
        if variant == "q":
            gui.keys = [-1, -1, ord("q")]
            source = FakeSource(50, is_file=True, journal=journal)
        elif variant == "interrupt":
            source = FakeSource(5, end="interrupt", journal=journal)
        else:
            source = FakeSource(5, is_file=True, journal=journal)
        app = make_app(snapshots, tracker, manager, source, display=display)
        code = app.run()
        return code, source, manager, journal

    def test_normal_end_of_file(self, snapshots: Path, gui: GuiSpy) -> None:
        code, source, manager, journal = self.run_variant(snapshots, "eof", gui)
        assert code == EXIT_OK
        assert journal == ["release", "flush", "shutdown"]
        assert source.released == 1
        assert gui.destroyed == 0

    def test_quit_key(self, snapshots: Path, gui: GuiSpy) -> None:
        code, source, manager, journal = self.run_variant(snapshots, "q", gui)
        assert code == EXIT_OK
        assert source.index == 3
        assert journal == ["release", "flush", "shutdown"]
        assert gui.destroyed == 1
        assert len(manager.flush_calls) == 1
        assert len(manager.shutdown_calls) == 1

    def test_uppercase_q_also_quits(self, snapshots: Path, gui: GuiSpy) -> None:
        gui.keys = [ord("Q")]
        source = FakeSource(50, is_file=True)
        app = make_app(snapshots, no_fall(), FakeManager(), source, display=True)
        assert app.run() == EXIT_OK
        assert source.index == 1

    def test_keyboard_interrupt(self, snapshots: Path, gui: GuiSpy) -> None:
        code, source, manager, journal = self.run_variant(snapshots, "interrupt", gui)
        assert code == EXIT_INTERRUPTED
        assert journal == ["release", "flush", "shutdown"]
        assert gui.destroyed == 1
        assert source.released == 1

    def test_keyboard_interrupt_inside_the_tracker(
        self, snapshots: Path, gui: GuiSpy
    ) -> None:
        def script(index: int) -> list[Person]:
            if index == 2:
                raise KeyboardInterrupt
            return []

        journal: list[str] = []
        manager = FakeManager(journal)
        source = FakeSource(50, journal=journal)
        app = make_app(snapshots, ScriptedTracker(script), manager, source)
        assert app.run() == EXIT_INTERRUPTED
        assert journal == ["release", "flush", "shutdown"]

    def test_timeouts_are_passed_to_the_manager(self, snapshots: Path) -> None:
        manager = FakeManager()
        source = FakeSource(2, is_file=True)
        app = make_app(
            snapshots,
            no_fall(),
            manager,
            source,
            flush_timeout=3.0,
            shutdown_timeout=2.0,
        )
        app.run()
        assert manager.flush_calls == [3.0]
        assert manager.shutdown_calls == [2.0]

    def test_unexpected_error_still_cleans_up(
        self, snapshots: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        def script(index: int) -> list[Person]:
            raise RuntimeError("https://api.telegram.org/botSECRET")

        journal: list[str] = []
        manager = FakeManager(journal)
        source = FakeSource(5, journal=journal)
        app = make_app(snapshots, ScriptedTracker(script), manager, source)
        with caplog.at_level(logging.DEBUG):
            assert app.run() == EXIT_ERROR
        assert journal == ["release", "flush", "shutdown"]
        assert "RuntimeError" in caplog.text
        assert "SECRET" not in caplog.text

    def test_source_that_cannot_be_opened(
        self, snapshots: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        manager = FakeManager()

        def factory(spec: Any) -> Any:
            raise RuntimeError(f"failed for {SECRET_URL}")

        app = UprightApp(
            SECRET_URL,
            no_fall(),
            make_detector(),
            manager,
            source_factory=factory,
            snapshot_dir=snapshots,
            display=False,
        )
        with caplog.at_level(logging.DEBUG):
            assert app.run() == EXIT_ERROR
        assert len(manager.flush_calls) == 1
        assert len(manager.shutdown_calls) == 1
        assert "Source could not be opened" in caplog.text
        for secret in ("S3cretPass", "admin", "abc123"):
            assert secret not in caplog.text

    def test_release_failure_does_not_block_other_cleanup(
        self, snapshots: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        journal: list[str] = []
        manager = FakeManager(journal)
        source = FakeSource(
            3, is_file=True, journal=journal, release_error=OSError("device lost")
        )
        app = make_app(snapshots, no_fall(), manager, source)
        with caplog.at_level(logging.WARNING):
            assert app.run() == EXIT_OK
        assert journal == ["release", "flush", "shutdown"]
        assert "Source release failed (OSError)" in caplog.text

    def test_flush_failure_does_not_skip_shutdown(
        self, snapshots: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        manager = FakeManager()
        manager.flush_error = RuntimeError("queue broken")
        app = make_app(snapshots, no_fall(), manager, FakeSource(2, is_file=True))
        with caplog.at_level(logging.WARNING):
            assert app.run() == EXIT_OK
        assert len(manager.shutdown_calls) == 1
        assert "Flushing alerts failed (RuntimeError)" in caplog.text

    def test_interrupted_flush_still_shuts_down(self, snapshots: Path) -> None:
        manager = FakeManager()
        manager.flush_error = KeyboardInterrupt()
        app = make_app(snapshots, no_fall(), manager, FakeSource(2, is_file=True))
        assert app.run() == EXIT_OK
        assert len(manager.shutdown_calls) == 1

    def test_incomplete_flush_and_shutdown_are_logged(
        self, snapshots: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        manager = FakeManager()
        manager.flush_result = False
        manager.shutdown_result = False
        app = make_app(snapshots, no_fall(), manager, FakeSource(2, is_file=True))
        with caplog.at_level(logging.WARNING):
            assert app.run() == EXIT_OK
        assert "still pending" in caplog.text
        assert "did not stop in time" in caplog.text

    def test_cleanup_runs_only_once(self, snapshots: Path) -> None:
        manager = FakeManager()
        source = FakeSource(2, is_file=True)
        app = make_app(snapshots, no_fall(), manager, source)
        app.run()
        app._cleanup()
        assert source.released == 1
        assert len(manager.flush_calls) == 1
        assert len(manager.shutdown_calls) == 1

    def test_pending_alerts_are_delivered_before_exit(
        self, video: Path, snapshots: Path, real_manager: Any
    ) -> None:
        notifier = FakeNotifier()
        manager = real_manager([notifier])
        app = make_app(snapshots, one_fall(), manager, video)
        assert app.run() == EXIT_OK
        assert len(notifier.calls) == 1
        assert worker_threads() == []

    def test_slow_channel_does_not_block_frames(
        self, video: Path, snapshots: Path, real_manager: Any
    ) -> None:
        gate = threading.Event()

        class Slow(FakeNotifier):
            def send(self, event: FallEvent, photo_path: Any) -> bool:
                gate.wait(5.0)
                return super().send(event, photo_path)

        slow = Slow()
        manager = real_manager([slow])
        app = make_app(
            snapshots,
            one_fall(),
            manager,
            video,
            flush_timeout=0.05,
            shutdown_timeout=0.05,
        )
        timer = threading.Timer(1.5, gate.set)
        timer.start()
        try:
            assert app.run() == EXIT_OK
            assert app.frames == TOTAL_FRAMES
        finally:
            gate.set()
            timer.cancel()
        manager.shutdown(timeout=2.0)
        assert worker_threads() == []


class TestMain:
    def test_missing_config_returns_config_exit_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app_module, "configure_logging", lambda: None)
        assert main(["--config", str(tmp_path / "none.yaml")]) == EXIT_CONFIG

    def test_invalid_provider_returns_config_exit_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app_module, "configure_logging", lambda: None)
        path = tmp_path / "c.yaml"
        path.write_text(
            CONFIG_PATH.read_text(encoding="utf-8").replace(
                "provider: mock", "provider: nope"
            ),
            encoding="utf-8",
        )
        assert main(["--config", str(path)]) == EXIT_CONFIG

    def test_tracker_failure_returns_error_and_starts_no_worker(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(app_module, "configure_logging", lambda: None)

        def broken(config_path: Any) -> Any:
            raise RuntimeError("weights at C:/secret/model.pt")

        monkeypatch.setattr(app_module, "PoseTracker", broken)
        with caplog.at_level(logging.DEBUG):
            assert main(["--config", str(CONFIG_PATH), "--no-display"]) == EXIT_ERROR
        assert "RuntimeError" in caplog.text
        assert "secret" not in caplog.text
        assert worker_threads() == []

    def test_missing_package_is_reported_by_name(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(app_module, "configure_logging", lambda: None)

        def missing(config_path: Any) -> Any:
            raise ModuleNotFoundError(
                "No module named 'ultralytics'", name="ultralytics"
            )

        monkeypatch.setattr(app_module, "PoseTracker", missing)
        with caplog.at_level(logging.ERROR):
            assert main(["--config", str(CONFIG_PATH)]) == EXIT_ERROR
        assert "ultralytics" in caplog.text

    def test_unopenable_source_returns_error(
        self,
        tmp_path: Path,
        snapshots: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(app_module, "configure_logging", lambda: None)
        monkeypatch.setattr(app_module, "DEFAULT_SNAPSHOT_DIR", snapshots)
        monkeypatch.setattr(app_module, "PoseTracker", lambda config_path: no_fall())
        missing = tmp_path / "missing.avi"
        code = main(["--source", str(missing), "--no-display"])
        assert code == EXIT_ERROR
        assert worker_threads() == []

    def test_interrupt_while_building(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(app_module, "configure_logging", lambda: None)

        def interrupted(config_path: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(app_module, "PoseTracker", interrupted)
        assert main(["--config", str(CONFIG_PATH)]) == EXIT_INTERRUPTED


class TestLoggingSetup:
    @pytest.fixture(autouse=True)
    def restore_root_logger(self) -> Iterator[None]:
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        yield
        for handler in list(root.handlers):
            if handler not in handlers:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(level)

    def test_writes_to_the_log_file(self, tmp_path: Path) -> None:
        log_file = tmp_path / "logs" / "upright.log"
        configure_logging(log_file, console=False)
        logging.getLogger("upright.test").info("hello log")
        for handler in logging.getLogger().handlers:
            handler.flush()
        assert "hello log" in log_file.read_text(encoding="utf-8")

    def test_calling_twice_does_not_duplicate_handlers(self, tmp_path: Path) -> None:
        log_file = tmp_path / "upright.log"
        configure_logging(log_file, console=False)
        configure_logging(log_file, console=False)
        marked = [
            h
            for h in logging.getLogger().handlers
            if getattr(h, "_upright_handler", False)
        ]
        assert len(marked) == 1

    def test_default_location_is_logs_upright_log(self) -> None:
        from upright.logging_setup import LOG_FILE

        assert LOG_FILE == PROJECT_ROOT / "logs" / "upright.log"
