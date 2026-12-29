from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests
import yaml

from upright.alerts import sms
from upright.alerts.base import Notifier
from upright.alerts.sms import (
    SmsConfig,
    SmsConfigError,
    SmsNotifier,
    build_message,
    split_message,
    validate_phone_number,
)
from upright.fall_detector import FallEvent

NUMBER = "+989121234567"
SENDER = "+15005550006"
SID = "ACfake0123456789"
AUTH_TOKEN = "fake-auth-token-value"
POST = "upright.alerts.sms.requests.post"
FIXED_NOW = datetime(
    2026, 12, 27, 9, 30, 0, tzinfo=timezone(timedelta(hours=3, minutes=30))
)
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
VARIABLES = (
    sms.RECIPIENT_VARIABLE,
    sms.SENDER_VARIABLE,
    sms.TWILIO_SID_VARIABLE,
    sms.TWILIO_TOKEN_VARIABLE,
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


def gsm_config(**overrides: Any) -> dict[str, Any]:
    gsm = {"port": "COM7", "baudrate": 9600, "response_timeout": 0.05}
    gsm.update(overrides)
    return {"alerts": {"sms": {"provider": "gsm", "gsm": gsm}}}


def twilio_config() -> dict[str, Any]:
    return {"alerts": {"sms": {"provider": "twilio"}}}


def twilio_response(payload: Any = None, status: int = 201) -> MagicMock:
    mock = MagicMock()
    mock.status_code = status
    if payload is None:
        payload = {"sid": "SMfake", "status": "queued", "error_code": None}
    mock.json.return_value = payload
    return mock


class FakeSerial:
    def __init__(
        self,
        replies: dict[bytes, bytes] | None = None,
        fail_write: bool = False,
        fail_close: bool = False,
        **kwargs: Any,
    ) -> None:
        self.kwargs = kwargs
        self.replies = replies if replies is not None else dict(SUCCESS_REPLIES)
        self.fail_write = fail_write
        self.fail_close = fail_close
        self.writes: list[bytes] = []
        self.closed = False
        self._buffer = b""

    @property
    def in_waiting(self) -> int:
        return len(self._buffer)

    def write(self, data: bytes) -> int:
        if self.fail_write:
            raise OSError("write failed")
        self.writes.append(data)
        self._buffer += self.replies.get(data, b"")
        return len(data)

    def read(self, size: int = 1) -> bytes:
        chunk, self._buffer = self._buffer[:size], self._buffer[size:]
        return chunk

    def close(self) -> None:
        self.closed = True
        if self.fail_close:
            raise OSError("close failed")


SUCCESS_REPLIES = {
    b"AT\r": b"\r\nOK\r\n",
    b"AT+CMGF=1\r": b"\r\nOK\r\n",
    f'AT+CMGS="{NUMBER}"\r'.encode(): b"\r\n> ",
    b"\x1a": b"\r\n+CMGS: 12\r\n\r\nOK\r\n",
}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in VARIABLES:
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)


@pytest.fixture
def recipient(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(sms.RECIPIENT_VARIABLE, NUMBER)


@pytest.fixture
def twilio_credentials(monkeypatch: pytest.MonkeyPatch, recipient: None) -> None:
    monkeypatch.setenv(sms.SENDER_VARIABLE, SENDER)
    monkeypatch.setenv(sms.TWILIO_SID_VARIABLE, SID)
    monkeypatch.setenv(sms.TWILIO_TOKEN_VARIABLE, AUTH_TOKEN)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sms, "_now", lambda: FIXED_NOW)


def make_gsm(
    fake: FakeSerial | None = None, **overrides: Any
) -> tuple[SmsNotifier, list]:
    created: list[FakeSerial] = []

    def factory(**kwargs: Any) -> FakeSerial:
        instance = fake or FakeSerial()
        instance.kwargs = kwargs
        created.append(instance)
        return instance

    notifier = SmsNotifier(
        gsm_config(**overrides), env_file=None, serial_factory=factory
    )
    return notifier, created


class TestMessage:
    def test_format_uses_wall_clock_and_person(self) -> None:
        message = build_message(make_event(track_id=15, timestamp=12.4))
        assert message == "#FallDetected | Person 15 | 27-12-2026 09:30:00"

    def test_ignores_event_timestamp(self) -> None:
        first = build_message(make_event(timestamp=1.0))
        second = build_message(make_event(timestamp=99999.0))
        assert first == second

    def test_under_single_sms_limit(self) -> None:
        assert len(build_message(make_event(track_id=10**9))) < 160

    def test_clock_is_timezone_aware(self) -> None:
        assert datetime.now().astimezone().tzinfo is not None


class TestSegmentation:
    def test_short_text_is_one_segment(self) -> None:
        text = build_message(make_event())
        assert split_message(text) == [text]

    def test_empty_text_has_no_segments(self) -> None:
        assert split_message("") == []

    @pytest.mark.parametrize("length", [1, 59, 160, 161, 320, 500])
    def test_preserves_every_character(self, length: int) -> None:
        text = ("word " * 200)[:length]
        segments = split_message(text)
        assert "".join(segments) == text
        assert all(len(item) <= 160 for item in segments)

    def test_is_deterministic(self) -> None:
        text = "alpha beta gamma " * 30
        assert split_message(text) == split_message(text)

    def test_long_text_without_spaces(self) -> None:
        text = "x" * 400
        segments = split_message(text)
        assert "".join(segments) == text
        assert [len(item) for item in segments] == [160, 160, 80]

    def test_extended_characters_count_double(self) -> None:
        text = "|" * 100
        segments = split_message(text)
        assert "".join(segments) == text
        assert all(sum(2 for _ in item) <= 160 for item in segments)
        assert len(segments) == 2

    def test_cuts_after_space_when_possible(self) -> None:
        text = "a" * 150 + " " + "b" * 50
        segments = split_message(text)
        assert segments[0].endswith(" ")
        assert "".join(segments) == text

    def test_rejects_tiny_limit(self) -> None:
        with pytest.raises(ValueError):
            split_message("abc", limit=1)


class TestPhoneValidation:
    @pytest.mark.parametrize("number", ["+989121234567", "+14155552671", "+12"])
    def test_valid(self, number: str) -> None:
        assert validate_phone_number(number) == number

    @pytest.mark.parametrize(
        "number",
        [
            "",
            "09121234567",
            "989121234567",
            "+0912345678",
            "+98 912 123 4567",
            "+98912-123-4567",
            "+1234567890123456",
            "+",
            "+9891234abc",
            "++98912",
        ],
    )
    def test_invalid(self, number: str) -> None:
        with pytest.raises(SmsConfigError):
            validate_phone_number(number)

    def test_error_does_not_echo_number(self) -> None:
        with pytest.raises(SmsConfigError) as caught:
            validate_phone_number("09121234567")
        assert "09121234567" not in str(caught.value)

    @pytest.mark.parametrize("provider", ["gsm", "twilio"])
    def test_real_providers_require_valid_recipient(self, provider: str) -> None:
        config = gsm_config() if provider == "gsm" else twilio_config()
        with pytest.raises(SmsConfigError):
            SmsNotifier(config, env_file=None)

    @pytest.mark.parametrize("provider", ["gsm", "twilio"])
    def test_real_providers_reject_local_format(
        self, provider: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(sms.RECIPIENT_VARIABLE, "09121234567")
        config = gsm_config() if provider == "gsm" else twilio_config()
        with pytest.raises(SmsConfigError):
            SmsNotifier(config, env_file=None)

    def test_mock_does_not_need_recipient(self) -> None:
        assert SmsNotifier(env_file=None).send(make_event()) is True


class TestConfig:
    def test_default_provider_is_mock(self) -> None:
        assert SmsConfig.from_mapping(None).provider == "mock"
        assert SmsConfig.from_mapping({}).provider == "mock"

    def test_project_config_defaults(self) -> None:
        config = SmsConfig.from_yaml(CONFIG_PATH)
        assert config.provider == "mock"
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        assert raw["alerts"]["sms"]["gsm"]["port"] == "COM3"
        assert raw["alerts"]["sms"]["gsm"]["baudrate"] == 115200
        assert raw["alerts"]["sms"]["gsm"]["response_timeout"] == 30
        assert raw["alerts"]["retry_delays"] == [1, 3]

    def test_port_and_baudrate_from_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text(
            "alerts:\n  sms:\n    provider: gsm\n    gsm:\n"
            "      port: COM9\n      baudrate: 57600\n      response_timeout: 12\n",
            encoding="utf-8",
        )
        config = SmsConfig.from_yaml(path)
        assert (config.port, config.baudrate, config.response_timeout) == (
            "COM9",
            57600,
            12.0,
        )

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(SmsConfigError):
            SmsConfig.from_yaml(tmp_path / "missing.yaml")

    @pytest.mark.parametrize("provider", ["sms77", 5, ["gsm"]])
    def test_unknown_provider(self, provider: Any) -> None:
        with pytest.raises(SmsConfigError):
            SmsConfig.from_mapping({"alerts": {"sms": {"provider": provider}}})

    @pytest.mark.parametrize(
        "overrides",
        [
            {"port": ""},
            {"port": None},
            {"port": 3},
            {"baudrate": 0},
            {"baudrate": "fast"},
            {"baudrate": True},
            {"response_timeout": 0},
            {"response_timeout": 31},
            {"response_timeout": -1},
            {"response_timeout": "x"},
            {"response_timeout": float("nan")},
        ],
    )
    def test_invalid_gsm_values(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(SmsConfigError):
            SmsConfig.from_mapping(gsm_config(**overrides))

    def test_non_mapping_sections(self) -> None:
        for config in ({"alerts": 1}, {"alerts": {"sms": 1}}):
            with pytest.raises(SmsConfigError):
                SmsConfig.from_mapping(config)

    def test_non_gsm_provider_skips_gsm_validation(self) -> None:
        config = {"alerts": {"sms": {"provider": "twilio", "gsm": {"port": ""}}}}
        assert SmsConfig.from_mapping(config).provider == "twilio"

    def test_notifier_uses_port_and_baudrate(self, recipient: None) -> None:
        notifier, created = make_gsm(port="COM11", baudrate=57600)
        assert notifier.send(make_event()) is True
        kwargs = created[0].kwargs
        assert kwargs["port"] == "COM11"
        assert kwargs["baudrate"] == 57600


class TestMock:
    def test_is_a_notifier_without_photo_requirement(self) -> None:
        notifier = SmsNotifier(env_file=None)
        assert isinstance(notifier, Notifier)
        assert notifier.requires_photo is False

    def test_returns_true_and_logs(self, caplog: pytest.LogCaptureFixture) -> None:
        notifier = SmsNotifier(env_file=None)
        with caplog.at_level(logging.INFO, logger=sms.__name__):
            assert notifier.send(make_event(), photo_path=None) is True
        assert "#FallDetected | Person 15 | 27-12-2026 09:30:00" in caplog.text

    def test_makes_no_network_or_serial_calls(self) -> None:
        notifier = SmsNotifier(env_file=None)
        with (
            patch(POST) as post,
            patch("upright.alerts.sms.serial.Serial") as port,
        ):
            assert notifier.send(make_event()) is True
        post.assert_not_called()
        port.assert_not_called()

    def test_accepts_photo_path_and_ignores_it(self) -> None:
        assert SmsNotifier(env_file=None).send(make_event(), "x.jpg") is True


class TestGsm:
    def test_success_sequence(self, recipient: None) -> None:
        fake = FakeSerial()
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is True
        message = b"#FallDetected | Person 15 | 27-12-2026 09:30:00"
        assert fake.writes == [
            b"AT\r",
            b"AT+CMGF=1\r",
            f'AT+CMGS="{NUMBER}"\r'.encode(),
            message,
            b"\x1a",
        ]
        assert fake.closed is True

    def test_uses_serial_settings(self, recipient: None) -> None:
        notifier, created = make_gsm()
        notifier.send(make_event())
        assert created[0].kwargs["port"] == "COM7"
        assert created[0].kwargs["baudrate"] == 9600
        assert created[0].kwargs["timeout"] > 0

    def test_default_factory_is_serial_serial(
        self, recipient: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeSerial()
        factory = MagicMock(return_value=fake)
        monkeypatch.setattr(sms.serial, "Serial", factory)
        notifier = SmsNotifier(gsm_config(), env_file=None)
        assert notifier.send(make_event()) is True
        assert factory.call_args.kwargs["port"] == "COM7"

    @pytest.mark.parametrize(
        "failing",
        [b"AT\r", b"AT+CMGF=1\r", f'AT+CMGS="{NUMBER}"\r'.encode(), b"\x1a"],
    )
    def test_error_reply_returns_false(self, recipient: None, failing: bytes) -> None:
        replies = dict(SUCCESS_REPLIES)
        replies[failing] = b"\r\nERROR\r\n"
        fake = FakeSerial(replies)
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is False
        assert fake.closed is True

    def test_cms_error_returns_false(self, recipient: None) -> None:
        replies = dict(SUCCESS_REPLIES)
        replies[b"\x1a"] = b"\r\n+CMS ERROR: 500\r\n"
        fake = FakeSerial(replies)
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is False
        assert fake.closed is True

    @pytest.mark.parametrize(
        "silent",
        [b"AT\r", b"AT+CMGF=1\r", f'AT+CMGS="{NUMBER}"\r'.encode(), b"\x1a"],
    )
    def test_timeout_returns_false(self, recipient: None, silent: bytes) -> None:
        replies = dict(SUCCESS_REPLIES)
        replies[silent] = b""
        fake = FakeSerial(replies)
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is False
        assert fake.closed is True

    def test_missing_ok_after_cmgs_is_a_failure(self, recipient: None) -> None:
        replies = dict(SUCCESS_REPLIES)
        replies[b"\x1a"] = b"\r\n+CMGS: 3\r\n"
        fake = FakeSerial(replies)
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is False

    def test_ok_without_cmgs_is_a_failure(self, recipient: None) -> None:
        replies = dict(SUCCESS_REPLIES)
        replies[b"\x1a"] = b"\r\nOK\r\n"
        fake = FakeSerial(replies)
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is False

    def test_open_failure_returns_false(
        self, recipient: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        def factory(**kwargs: Any) -> Any:
            raise OSError("could not open COM7")

        notifier = SmsNotifier(gsm_config(), env_file=None, serial_factory=factory)
        with caplog.at_level(logging.DEBUG, logger=sms.__name__):
            assert notifier.send(make_event()) is False
        assert "could not open COM7" not in caplog.text
        assert "OSError" in caplog.text

    def test_serial_exception_returns_false_and_closes(self, recipient: None) -> None:
        fake = FakeSerial(fail_write=True)
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is False
        assert fake.closed is True

    def test_close_failure_does_not_change_result(self, recipient: None) -> None:
        fake = FakeSerial(fail_close=True)
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is True
        assert fake.closed is True

    def test_non_ascii_message_returns_false_and_closes(
        self, recipient: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sms, "build_message", lambda event: "افتادن")
        fake = FakeSerial()
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is False
        assert fake.closed is True

    def test_long_message_sent_as_segments(
        self, recipient: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sms, "build_message", lambda event: "x" * 200)
        fake = FakeSerial()
        notifier, _ = make_gsm(fake)
        assert notifier.send(make_event()) is True
        assert fake.writes.count(b"\x1a") == 2
        body = [w for w in fake.writes if w.startswith(b"x")]
        assert b"".join(body) == b"x" * 200

    def test_each_send_opens_and_closes_its_own_port(self, recipient: None) -> None:
        notifier, created = make_gsm()
        notifier.send(make_event())
        notifier.send(make_event())
        assert len(created) == 2
        assert all(item.closed for item in created)


class TestTwilio:
    def test_request_shape(self, twilio_credentials: None) -> None:
        notifier = SmsNotifier(twilio_config(), env_file=None)
        with patch(POST, return_value=twilio_response()) as post:
            assert notifier.send(make_event()) is True
        post.assert_called_once()
        args, kwargs = post.call_args
        assert args[0] == (
            f"https://api.twilio.com/2010-04-01/Accounts/{SID}/Messages.json"
        )
        assert kwargs["auth"] == (SID, AUTH_TOKEN)
        assert kwargs["timeout"] == 10
        assert kwargs["data"] == {
            "To": NUMBER,
            "From": SENDER,
            "Body": "#FallDetected | Person 15 | 27-12-2026 09:30:00",
        }

    @pytest.mark.parametrize("status", [200, 201])
    def test_success_statuses(self, twilio_credentials: None, status: int) -> None:
        notifier = SmsNotifier(twilio_config(), env_file=None)
        with patch(POST, return_value=twilio_response(status=status)):
            assert notifier.send(make_event()) is True

    @pytest.mark.parametrize("status", [400, 401, 429, 500])
    def test_http_failures(self, twilio_credentials: None, status: int) -> None:
        notifier = SmsNotifier(twilio_config(), env_file=None)
        with patch(POST, return_value=twilio_response(status=status)):
            assert notifier.send(make_event()) is False

    @pytest.mark.parametrize(
        "payload",
        [
            [],
            "text",
            {},
            {"sid": ""},
            {"status": "queued"},
            {"sid": "SM1", "error_code": 21211},
            {"sid": "SM1", "status": "failed"},
            {"sid": "SM1", "status": "undelivered"},
            {"sid": "SM1", "status": "canceled"},
        ],
    )
    def test_bad_json_payloads(self, twilio_credentials: None, payload: Any) -> None:
        notifier = SmsNotifier(twilio_config(), env_file=None)
        with patch(POST, return_value=twilio_response(payload)):
            assert notifier.send(make_event()) is False

    def test_invalid_json_body(self, twilio_credentials: None) -> None:
        notifier = SmsNotifier(twilio_config(), env_file=None)
        reply = twilio_response()
        reply.json.side_effect = ValueError("not json")
        with patch(POST, return_value=reply):
            assert notifier.send(make_event()) is False

    @pytest.mark.parametrize(
        "error",
        [requests.Timeout("t"), requests.ConnectionError("c"), RuntimeError("r")],
    )
    def test_network_errors_return_false(
        self, twilio_credentials: None, error: Exception
    ) -> None:
        notifier = SmsNotifier(twilio_config(), env_file=None)
        with patch(POST, side_effect=error):
            assert notifier.send(make_event()) is False

    @pytest.mark.parametrize(
        "missing",
        [sms.SENDER_VARIABLE, sms.TWILIO_SID_VARIABLE, sms.TWILIO_TOKEN_VARIABLE],
    )
    def test_missing_credentials_return_false_without_request(
        self, twilio_credentials: None, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        monkeypatch.delenv(missing)
        notifier = SmsNotifier(twilio_config(), env_file=None)
        with patch(POST) as post:
            assert notifier.send(make_event()) is False
        post.assert_not_called()


class TestNoSecretsLeak:
    def test_logs_never_contain_credentials(
        self, twilio_credentials: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        notifier = SmsNotifier(twilio_config(), env_file=None)
        errors = [
            requests.ConnectionError(f"https://{SID}:{AUTH_TOKEN}@api.twilio.com"),
            requests.Timeout(AUTH_TOKEN),
        ]
        with caplog.at_level(logging.DEBUG):
            for error in errors:
                with patch(POST, side_effect=error):
                    assert notifier.send(make_event()) is False
            with patch(POST, return_value=twilio_response(status=401)):
                assert notifier.send(make_event()) is False
            with patch(POST, return_value=twilio_response()):
                assert notifier.send(make_event()) is True
        for secret in (AUTH_TOKEN, SID):
            assert secret not in caplog.text

    def test_missing_credentials_log_has_no_values(
        self,
        twilio_credentials: None,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.delenv(sms.SENDER_VARIABLE)
        notifier = SmsNotifier(twilio_config(), env_file=None)
        with caplog.at_level(logging.DEBUG):
            assert notifier.send(make_event()) is False
        for secret in (AUTH_TOKEN, SID, NUMBER):
            assert secret not in caplog.text

    def test_gsm_logs_do_not_contain_recipient(
        self, recipient: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        replies = dict(SUCCESS_REPLIES)
        replies[b"\x1a"] = b"\r\n+CMS ERROR: 500\r\n"
        notifier, _ = make_gsm(FakeSerial(replies))
        with caplog.at_level(logging.DEBUG):
            assert notifier.send(make_event()) is False
        assert NUMBER not in caplog.text

    def test_exception_messages_never_contain_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(sms.RECIPIENT_VARIABLE, "0912" + "1" * 7)
        monkeypatch.setenv(sms.TWILIO_TOKEN_VARIABLE, AUTH_TOKEN)
        monkeypatch.setenv(sms.TWILIO_SID_VARIABLE, SID)
        with pytest.raises(SmsConfigError) as caught:
            SmsNotifier(twilio_config(), env_file=None)
        text = str(caught.value)
        assert AUTH_TOKEN not in text
        assert SID not in text
        assert "0912" not in text

    def test_urllib3_logger_is_not_verbose(self) -> None:
        assert logging.getLogger("urllib3.connectionpool").level >= logging.WARNING
