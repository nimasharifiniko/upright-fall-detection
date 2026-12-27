from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import requests

from upright.alerts import telegram
from upright.alerts.base import Notifier
from upright.alerts.telegram import TelegramNotifier, build_caption
from upright.fall_detector import FallEvent

TOKEN = "123456:FAKE-token_abc123"
CHAT_ID = "-1001234567890"
POST = "upright.alerts.telegram.requests.post"
FIXED_NOW = datetime(
    2026, 12, 27, 9, 30, 0, tzinfo=timezone(timedelta(hours=3, minutes=30))
)


def make_event(track_id: int = 15, timestamp: float = 12.4) -> FallEvent:
    return FallEvent(
        track_id=track_id,
        timestamp=timestamp,
        torso_angle_deg=85.0,
        bbox_aspect=1.8,
        hip_center_y=380.0,
        torso_length=60.0,
        suspect_since=timestamp - 1.5,
    )


def response(payload: Any = None, status: int = 200) -> MagicMock:
    mock = MagicMock()
    mock.status_code = status
    mock.json.return_value = {"ok": True} if payload is None else payload
    return mock


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (telegram.TOKEN_VARIABLE, telegram.CHAT_ID_VARIABLE):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(telegram.TOKEN_VARIABLE, TOKEN)
    monkeypatch.setenv(telegram.CHAT_ID_VARIABLE, CHAT_ID)


@pytest.fixture
def notifier(credentials: None) -> TelegramNotifier:
    return TelegramNotifier(env_file=None)


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "fall_20261227093000_15_t12400ms.jpg"
    image = np.full((16, 16, 3), 127, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def fixed_now(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telegram, "_now", lambda: FIXED_NOW)


def test_successful_send_uses_send_photo_with_photo_data_and_timeout(
    notifier: TelegramNotifier, photo: Path, fixed_now: None
) -> None:
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> MagicMock:
        handle = kwargs["files"]["photo"]
        seen["bytes"] = handle.read()
        seen["mode"] = handle.mode
        return response()

    with patch(POST, side_effect=fake_post) as post:
        assert notifier.send(make_event(), photo) is True

    post.assert_called_once()
    (url,) = post.call_args.args
    kwargs = post.call_args.kwargs
    assert url == f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    assert set(kwargs["files"]) == {"photo"}
    assert kwargs["data"]["chat_id"] == CHAT_ID
    assert kwargs["data"]["caption"] == (
        "#FallDetected | Person 15 | 27-12-2026 09:30:00"
    )
    assert kwargs["timeout"] == 10
    assert kwargs["timeout"] is not True
    assert seen["bytes"] == photo.read_bytes()
    assert seen["mode"] == "rb"


def test_photo_path_can_be_a_string(notifier: TelegramNotifier, photo: Path) -> None:
    with patch(POST, return_value=response()):
        assert notifier.send(make_event(), str(photo)) is True


@pytest.mark.parametrize(
    "payload",
    [
        {"ok": False, "error_code": 400, "description": "Bad Request"},
        {"ok": "true"},
        {"ok": 1},
        {"ok": None},
        {},
        [],
        None,
        "ok",
        True,
    ],
)
def test_response_must_have_ok_exactly_true(
    notifier: TelegramNotifier, photo: Path, payload: Any
) -> None:
    mock = MagicMock()
    mock.status_code = 200
    mock.json.return_value = payload
    with patch(POST, return_value=mock):
        assert notifier.send(make_event(), photo) is False


def test_http_error_with_telegram_error_body_returns_false(
    notifier: TelegramNotifier, photo: Path
) -> None:
    body = {"ok": False, "error_code": 401, "description": "Unauthorized"}
    with patch(POST, return_value=response(body, status=401)):
        assert notifier.send(make_event(), photo) is False


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.Timeout("timed out"),
        requests.exceptions.ConnectTimeout("connect timed out"),
        requests.exceptions.ReadTimeout("read timed out"),
        requests.exceptions.ConnectionError("no route to host"),
        requests.exceptions.SSLError("bad certificate"),
        requests.exceptions.HTTPError("500 Server Error"),
        requests.exceptions.InvalidURL("bad url"),
        requests.exceptions.RequestException("generic"),
        OSError("network is unreachable"),
        RuntimeError("unexpected"),
    ],
)
def test_request_exceptions_return_false_and_do_not_escape(
    notifier: TelegramNotifier, photo: Path, error: Exception
) -> None:
    with patch(POST, side_effect=error):
        assert notifier.send(make_event(), photo) is False


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Expecting value"),
        requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0),
    ],
)
def test_malformed_json_returns_false(
    notifier: TelegramNotifier, photo: Path, error: Exception
) -> None:
    mock = MagicMock()
    mock.status_code = 502
    mock.json.side_effect = error
    with patch(POST, return_value=mock):
        assert notifier.send(make_event(), photo) is False


@pytest.mark.parametrize(
    ("token", "chat_id"),
    [(None, CHAT_ID), (TOKEN, None), (None, None), ("", CHAT_ID), (TOKEN, "   ")],
)
def test_missing_credentials_make_no_request(
    monkeypatch: pytest.MonkeyPatch,
    photo: Path,
    token: str | None,
    chat_id: str | None,
) -> None:
    if token is not None:
        monkeypatch.setenv(telegram.TOKEN_VARIABLE, token)
    if chat_id is not None:
        monkeypatch.setenv(telegram.CHAT_ID_VARIABLE, chat_id)

    with patch(POST) as post:
        assert TelegramNotifier(env_file=None).send(make_event(), photo) is False
    post.assert_not_called()


def test_missing_credentials_log_a_safe_warning(
    caplog: pytest.LogCaptureFixture, photo: Path
) -> None:
    caplog.set_level(logging.DEBUG)
    with patch(POST):
        TelegramNotifier(env_file=None).send(make_event(), photo)
    assert any("not configured" in r.getMessage() for r in caplog.records)
    assert any(r.levelno == logging.WARNING for r in caplog.records)


@pytest.mark.parametrize("kind", ["missing", "directory", "none", "number", "empty"])
def test_missing_or_invalid_photo_returns_false(
    notifier: TelegramNotifier, tmp_path: Path, kind: str
) -> None:
    candidates: dict[str, Any] = {
        "missing": tmp_path / "nothing.jpg",
        "directory": tmp_path,
        "none": None,
        "number": 123,
        "empty": "",
    }
    with patch(POST) as post:
        assert notifier.send(make_event(), candidates[kind]) is False
    post.assert_not_called()


def test_caption_has_hashtag_track_id_and_readable_wall_clock_time(
    fixed_now: None,
) -> None:
    caption = build_caption(make_event(track_id=15))
    assert "#FallDetected" in caption
    assert "Person 15" in caption
    assert "27-12-2026 09:30:00" in caption
    assert len(caption) < 1024


@pytest.mark.parametrize("stream_time", [0.0, 12.4, 987654.321, 1.0e10])
def test_caption_ignores_video_relative_and_monotonic_timestamps(
    fixed_now: None, stream_time: float
) -> None:
    caption = build_caption(make_event(timestamp=stream_time))
    assert caption == "#FallDetected | Person 15 | 27-12-2026 09:30:00"
    assert "1970" not in caption


def test_real_clock_is_timezone_aware_and_current() -> None:
    before = datetime.now().astimezone()
    now = telegram._now()
    assert now.tzinfo is not None
    assert now.utcoffset() is not None
    assert before <= now <= datetime.now().astimezone()
    assert datetime.now().strftime("%d-%m-%Y") in build_caption(make_event())


def test_token_never_appears_in_logs_when_the_request_fails(
    notifier: TelegramNotifier, photo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    error = requests.exceptions.ConnectionError(
        f"HTTPSConnectionPool(host='api.telegram.org'): Max retries exceeded "
        f"with url: /bot{TOKEN}/sendPhoto"
    )

    with patch(POST, side_effect=error):
        assert notifier.send(make_event(), photo) is False

    logged = caplog.text + " ".join(r.getMessage() for r in caplog.records)
    assert TOKEN not in logged
    assert "FAKE-token" not in logged
    assert url not in logged
    assert "/bot" not in logged
    assert all(r.exc_info is None and r.exc_text is None for r in caplog.records)
    assert "ConnectionError" in logged
    assert "person 15" in logged


def test_response_body_and_token_are_not_logged_on_rejection(
    notifier: TelegramNotifier, photo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    mock = response({"ok": False, "description": f"secret body {TOKEN} {CHAT_ID}"}, 400)
    mock.text = f"raw body {TOKEN}"

    with patch(POST, return_value=mock):
        assert notifier.send(make_event(), photo) is False

    assert TOKEN not in caplog.text
    assert "secret body" not in caplog.text
    assert "raw body" not in caplog.text
    assert CHAT_ID not in caplog.text
    assert "400" in caplog.text


def test_success_logging_does_not_contain_secrets(
    notifier: TelegramNotifier, photo: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    with patch(POST, return_value=response()):
        assert notifier.send(make_event(), photo) is True
    assert TOKEN not in caplog.text
    assert CHAT_ID not in caplog.text


def test_token_is_not_exposed_by_repr_or_str(notifier: TelegramNotifier) -> None:
    assert TOKEN not in repr(notifier)
    assert TOKEN not in str(notifier)


def test_urllib3_debug_logging_cannot_leak_the_url() -> None:
    level = logging.getLogger("urllib3.connectionpool").getEffectiveLevel()
    assert level >= logging.WARNING


def test_photo_handle_is_closed_after_a_successful_request(
    notifier: TelegramNotifier, photo: Path
) -> None:
    handles: list[Any] = []

    def fake_post(url: str, **kwargs: Any) -> MagicMock:
        handles.append(kwargs["files"]["photo"])
        assert handles[0].closed is False
        return response()

    with patch(POST, side_effect=fake_post):
        assert notifier.send(make_event(), photo) is True
    assert len(handles) == 1
    assert handles[0].closed is True


@pytest.mark.parametrize(
    "error", [requests.exceptions.Timeout("slow"), RuntimeError("boom")]
)
def test_photo_handle_is_closed_when_the_request_fails(
    notifier: TelegramNotifier, photo: Path, error: Exception
) -> None:
    handles: list[Any] = []

    def fake_post(url: str, **kwargs: Any) -> MagicMock:
        handles.append(kwargs["files"]["photo"])
        raise error

    with patch(POST, side_effect=fake_post):
        assert notifier.send(make_event(), photo) is False
    assert handles[0].closed is True


def test_photo_that_cannot_be_opened_returns_false(
    notifier: TelegramNotifier, photo: Path
) -> None:
    with (
        patch(POST) as post,
        patch.object(Path, "open", side_effect=PermissionError("denied")),
    ):
        assert notifier.send(make_event(), photo) is False
    post.assert_not_called()


def test_credentials_are_loaded_from_the_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, photo: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"{telegram.TOKEN_VARIABLE}={TOKEN}\n{telegram.CHAT_ID_VARIABLE}={CHAT_ID}\n",
        encoding="utf-8",
    )
    with patch(POST, return_value=response()) as post:
        assert TelegramNotifier(env_file=env_file).send(make_event(), photo) is True
    assert post.call_args.args[0] == f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    assert post.call_args.kwargs["data"]["chat_id"] == CHAT_ID


def test_real_environment_variables_win_over_the_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, photo: Path
) -> None:
    monkeypatch.setenv(telegram.TOKEN_VARIABLE, TOKEN)
    monkeypatch.setenv(telegram.CHAT_ID_VARIABLE, CHAT_ID)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"{telegram.TOKEN_VARIABLE}=999:OTHER\n{telegram.CHAT_ID_VARIABLE}=1\n",
        encoding="utf-8",
    )
    with patch(POST, return_value=response()) as post:
        TelegramNotifier(env_file=env_file).send(make_event(), photo)
    assert post.call_args.args[0] == f"https://api.telegram.org/bot{TOKEN}/sendPhoto"


def test_missing_env_file_is_not_an_error(tmp_path: Path) -> None:
    notifier = TelegramNotifier(env_file=tmp_path / "absent.env")
    with patch(POST) as post:
        assert notifier.send(make_event(), tmp_path) is False
    post.assert_not_called()


def test_default_env_file_is_the_project_root_env() -> None:
    root = Path(__file__).resolve().parents[1]
    assert telegram.ENV_FILE == root / ".env"


def test_notifier_is_an_abstract_interface() -> None:
    with pytest.raises(TypeError):
        Notifier()

    class Recording(Notifier):
        def send(self, event: FallEvent, photo_path: Path | str | None) -> bool:
            return photo_path is not None

    assert Recording().send(make_event(), "photo.jpg") is True
    assert issubclass(TelegramNotifier, Notifier)


def test_notifier_with_no_arguments_in_clean_environment_has_no_credentials(
    photo: Path,
) -> None:
    with patch(POST) as post, patch.object(telegram, "load_dotenv") as load:
        TelegramNotifier(env_file=None).send(make_event(), photo)
    load.assert_not_called()
    post.assert_not_called()
