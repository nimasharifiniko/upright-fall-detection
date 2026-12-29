from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

from upright.alerts.base import Notifier
from upright.fall_detector import FallEvent

logger = logging.getLogger(__name__)
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)

ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
TOKEN_VARIABLE = "TELEGRAM_BOT_TOKEN"
CHAT_ID_VARIABLE = "TELEGRAM_CHAT_ID"
SEND_PHOTO_URL = "https://api.telegram.org/bot{token}/sendPhoto"
TIMEOUT_SECONDS = 10
CAPTION_TIME_FORMAT = "%d-%m-%Y %H:%M:%S"


def _now() -> datetime:
    return datetime.now().astimezone()


def build_caption(event: FallEvent) -> str:
    stamp = _now().strftime(CAPTION_TIME_FORMAT)
    return f"#FallDetected | Person {event.track_id} | {stamp}"


def _as_file(photo_path: Path | str | None) -> Path | None:
    if photo_path is None:
        return None
    try:
        path = Path(photo_path)
    except TypeError:
        return None
    return path if path.is_file() else None


class TelegramNotifier(Notifier):
    requires_photo = True

    def __init__(self, env_file: Path | None = ENV_FILE) -> None:
        if env_file is not None and env_file.is_file():
            load_dotenv(env_file)
        self._token = os.environ.get(TOKEN_VARIABLE, "").strip()
        self._chat_id = os.environ.get(CHAT_ID_VARIABLE, "").strip()

    def send(self, event: FallEvent, photo_path: Path | str | None) -> bool:
        person = event.track_id
        if not self._token or not self._chat_id:
            logger.warning(
                "Telegram credentials are not configured; "
                "alert for person %s was not sent.",
                person,
            )
            return False

        photo = _as_file(photo_path)
        if photo is None:
            logger.warning(
                "Photo for person %s is missing or invalid; alert was not sent.",
                person,
            )
            return False

        data = {"chat_id": self._chat_id, "caption": build_caption(event)}
        try:
            with photo.open("rb") as handle:
                response = requests.post(
                    SEND_PHOTO_URL.format(token=self._token),
                    data=data,
                    files={"photo": handle},
                    timeout=TIMEOUT_SECONDS,
                )
            payload = response.json()
        except Exception as error:
            logger.warning(
                "Telegram alert for person %s failed (%s).",
                person,
                type(error).__name__,
            )
            return False

        if isinstance(payload, dict) and payload.get("ok") is True:
            logger.info("Telegram alert sent for person %s.", person)
            return True
        logger.warning(
            "Telegram did not accept the alert for person %s (HTTP status %s).",
            person,
            getattr(response, "status_code", None),
        )
        return False
