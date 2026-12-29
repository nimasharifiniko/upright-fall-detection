from __future__ import annotations

import logging
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
import serial
import yaml
from dotenv import load_dotenv

from upright.alerts.base import Notifier
from upright.fall_detector import FallEvent

logger = logging.getLogger(__name__)
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)

ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
RECIPIENT_VARIABLE = "SMS_TO"
SENDER_VARIABLE = "SMS_FROM"
TWILIO_SID_VARIABLE = "TWILIO_ACCOUNT_SID"
TWILIO_TOKEN_VARIABLE = "TWILIO_AUTH_TOKEN"

PROVIDERS = ("mock", "gsm", "twilio")
DEFAULT_PROVIDER = "mock"
DEFAULT_BAUDRATE = 115200
DEFAULT_RESPONSE_TIMEOUT = 30.0
MAX_RESPONSE_TIMEOUT = 30.0
COMMAND_TIMEOUT = 5.0
SERIAL_READ_TIMEOUT = 0.1
SERIAL_WRITE_TIMEOUT = 5.0
CTRL_Z = b"\x1a"
ERROR_MARKERS = ("ERROR",)

SEGMENT_LIMIT = 160
GSM_EXTENDED_CHARACTERS = frozenset("{}[]\\~^|€")

PHONE_PATTERN = re.compile(r"\+[1-9]\d{1,14}")
TWILIO_URL = "https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
TWILIO_TIMEOUT_SECONDS = 10
TWILIO_FAILED_STATUSES = frozenset({"failed", "undelivered", "canceled"})
MESSAGE_TIME_FORMAT = "%d-%m-%Y %H:%M:%S"


class SmsConfigError(ValueError):
    pass


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True)
class SmsConfig:
    provider: str = DEFAULT_PROVIDER
    port: str | None = None
    baudrate: int = DEFAULT_BAUDRATE
    response_timeout: float = DEFAULT_RESPONSE_TIMEOUT

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any] | None) -> SmsConfig:
        alerts = (config or {}).get("alerts") or {}
        if not isinstance(alerts, Mapping):
            raise SmsConfigError("'alerts' in the config must be a mapping.")
        sms = alerts.get("sms") or {}
        if not isinstance(sms, Mapping):
            raise SmsConfigError("'alerts.sms' in the config must be a mapping.")

        provider = cls._provider(sms.get("provider"))
        if provider != "gsm":
            return cls(provider=provider)

        gsm = sms.get("gsm") or {}
        if not isinstance(gsm, Mapping):
            raise SmsConfigError("'alerts.sms.gsm' in the config must be a mapping.")
        port = gsm.get("port")
        if not isinstance(port, str) or not port.strip():
            raise SmsConfigError(
                "'alerts.sms.gsm.port' is required for the gsm provider."
            )

        baudrate = gsm.get("baudrate", DEFAULT_BAUDRATE)
        if isinstance(baudrate, bool) or not isinstance(baudrate, int) or baudrate <= 0:
            raise SmsConfigError(
                "'alerts.sms.gsm.baudrate' must be a positive integer."
            )

        timeout = _number(gsm.get("response_timeout", DEFAULT_RESPONSE_TIMEOUT))
        if timeout is None or not 0 < timeout <= MAX_RESPONSE_TIMEOUT:
            raise SmsConfigError(
                "'alerts.sms.gsm.response_timeout' must be greater than 0 "
                f"and at most {MAX_RESPONSE_TIMEOUT:g} seconds."
            )
        return cls(provider, port.strip(), baudrate, timeout)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SmsConfig:
        file_path = Path(path)
        if not file_path.is_file():
            raise SmsConfigError(f"Config file not found: {file_path}")
        with file_path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)
        return cls.from_mapping(data if isinstance(data, Mapping) else None)

    @staticmethod
    def _provider(value: object) -> str:
        if value is None:
            return DEFAULT_PROVIDER
        if not isinstance(value, str):
            raise SmsConfigError("'alerts.sms.provider' must be a string.")
        provider = value.strip().lower() or DEFAULT_PROVIDER
        if provider not in PROVIDERS:
            raise SmsConfigError(
                f"'alerts.sms.provider' must be one of: {', '.join(PROVIDERS)}."
            )
        return provider


def _now() -> datetime:
    return datetime.now().astimezone()


def build_message(event: FallEvent) -> str:
    stamp = _now().strftime(MESSAGE_TIME_FORMAT)
    return f"#FallDetected | Person {event.track_id} | {stamp}"


def validate_phone_number(number: str) -> str:
    if not PHONE_PATTERN.fullmatch(number):
        raise SmsConfigError(
            f"{RECIPIENT_VARIABLE} must be in international E.164 format, "
            "for example +98912XXXXXXXX."
        )
    return number


def _septets(character: str) -> int:
    return 2 if character in GSM_EXTENDED_CHARACTERS else 1


def split_message(text: str, limit: int = SEGMENT_LIMIT) -> list[str]:
    if limit < 2:
        raise ValueError("limit must be at least 2.")
    segments: list[str] = []
    start = 0
    while start < len(text):
        used = 0
        end = start
        last_space = -1
        while end < len(text) and used + _septets(text[end]) <= limit:
            used += _septets(text[end])
            if text[end] == " ":
                last_space = end
            end += 1
        if end < len(text) and last_space > start:
            end = last_space + 1
        segments.append(text[start:end])
        start = end
    return segments


def _wait_for(connection: Any, tokens: tuple[str, ...], timeout: float) -> bool:
    buffer = ""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = connection.read(connection.in_waiting or 1)
        if not chunk:
            continue
        buffer += chunk.decode("ascii", errors="replace")
        if any(marker in buffer for marker in ERROR_MARKERS):
            return False
        position = 0
        for token in tokens:
            found = buffer.find(token, position)
            if found < 0:
                break
            position = found + len(token)
        else:
            return True
    return False


def _exchange(
    connection: Any, data: bytes, tokens: tuple[str, ...], timeout: float
) -> bool:
    connection.write(data)
    return _wait_for(connection, tokens, timeout)


def _twilio_accepted(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    sid = payload.get("sid")
    if not isinstance(sid, str) or not sid:
        return False
    if payload.get("error_code") is not None:
        return False
    return payload.get("status") not in TWILIO_FAILED_STATUSES


class SmsNotifier(Notifier):
    requires_photo = False

    def __init__(
        self,
        config: SmsConfig | Mapping[str, Any] | None = None,
        env_file: Path | None = ENV_FILE,
        serial_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = (
            config if isinstance(config, SmsConfig) else SmsConfig.from_mapping(config)
        )
        if env_file is not None and env_file.is_file():
            load_dotenv(env_file)
        self._recipient = os.environ.get(RECIPIENT_VARIABLE, "").strip()
        self._sender = os.environ.get(SENDER_VARIABLE, "").strip()
        self._twilio_sid = os.environ.get(TWILIO_SID_VARIABLE, "").strip()
        self._twilio_token = os.environ.get(TWILIO_TOKEN_VARIABLE, "").strip()
        self._serial_factory = serial_factory
        if self.config.provider in ("gsm", "twilio"):
            validate_phone_number(self._recipient)

    def send(self, event: FallEvent, photo_path: Path | str | None = None) -> bool:
        message = build_message(event)
        if self.config.provider == "gsm":
            return self._send_gsm(message, event.track_id)
        if self.config.provider == "twilio":
            return self._send_twilio(message, event.track_id)
        logger.info("SMS (mock) for person %s: %s", event.track_id, message)
        return True

    def _send_gsm(self, message: str, person: int) -> bool:
        try:
            connection = self._open_serial()
        except Exception as error:
            logger.warning(
                "GSM modem could not be opened for person %s (%s).",
                person,
                type(error).__name__,
            )
            return False
        try:
            sent = self._gsm_session(connection, split_message(message))
        except Exception as error:
            logger.warning(
                "GSM SMS for person %s failed (%s).", person, type(error).__name__
            )
            sent = False
        finally:
            self._close(connection)
        if sent:
            logger.info("SMS sent through the GSM modem for person %s.", person)
        else:
            logger.warning(
                "The GSM modem did not confirm the SMS for person %s.", person
            )
        return sent

    def _open_serial(self) -> Any:
        factory = self._serial_factory or serial.Serial
        return factory(
            port=self.config.port,
            baudrate=self.config.baudrate,
            timeout=SERIAL_READ_TIMEOUT,
            write_timeout=SERIAL_WRITE_TIMEOUT,
        )

    def _gsm_session(self, connection: Any, segments: list[str]) -> bool:
        command_timeout = min(COMMAND_TIMEOUT, self.config.response_timeout)
        if not _exchange(connection, b"AT\r", ("OK",), command_timeout):
            return False
        if not _exchange(connection, b"AT+CMGF=1\r", ("OK",), command_timeout):
            return False
        for segment in segments:
            command = f'AT+CMGS="{self._recipient}"\r'.encode("ascii")
            if not _exchange(connection, command, (">",), command_timeout):
                return False
            connection.write(segment.encode("ascii"))
            confirmed = _exchange(
                connection, CTRL_Z, ("+CMGS:", "OK"), self.config.response_timeout
            )
            if not confirmed:
                return False
        return bool(segments)

    @staticmethod
    def _close(connection: Any) -> None:
        try:
            connection.close()
        except Exception as error:
            logger.warning("GSM port could not be closed (%s).", type(error).__name__)

    def _send_twilio(self, message: str, person: int) -> bool:
        required = (self._twilio_sid, self._twilio_token, self._sender)
        if not all(required):
            logger.warning(
                "Twilio is not fully configured; SMS for person %s was not sent.",
                person,
            )
            return False
        try:
            response = requests.post(
                TWILIO_URL.format(sid=self._twilio_sid),
                auth=(self._twilio_sid, self._twilio_token),
                data={"To": self._recipient, "From": self._sender, "Body": message},
                timeout=TWILIO_TIMEOUT_SECONDS,
            )
            payload = response.json()
        except Exception as error:
            logger.warning(
                "Twilio SMS for person %s failed (%s).", person, type(error).__name__
            )
            return False

        status = getattr(response, "status_code", None)
        if status in (200, 201) and _twilio_accepted(payload):
            logger.info("SMS sent through Twilio for person %s.", person)
            return True
        logger.warning(
            "Twilio did not accept the SMS for person %s (HTTP status %s).",
            person,
            status,
        )
        return False
