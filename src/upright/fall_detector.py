"""Per-person fall state machine for UpRight."""

from __future__ import annotations

import enum
import math
import statistics
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any

import yaml

BASELINE_SIZE = 30
MOTION_WINDOW_S = 1.0
MIN_RATE_SPAN_S = 0.2
TRANSITION_HISTORY_SIZE = 20
_EPS = 1e-9

CONFIG_SECTION = "fall_detection"


class FallConfigError(ValueError):
    """Raised when the fall_detection configuration is missing or invalid."""


@dataclass(frozen=True)
class FallConfig:
    """Thresholds and durations from the fall_detection config section."""

    upright_angle_threshold: float
    horizontal_angle_threshold: float
    horizontal_aspect_ratio_threshold: float
    hip_drop_threshold: float
    angle_jump_threshold: float
    confirmation_duration: float
    recovery_duration: float
    alert_cooldown: float
    track_timeout: float

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> FallConfig:
        """Build from the full config mapping or the fall_detection section."""
        if not isinstance(config, Mapping):
            raise FallConfigError(
                "Fall-detection config must be a mapping (dictionary)."
            )
        section = config.get(CONFIG_SECTION, config)
        if not isinstance(section, Mapping):
            raise FallConfigError(
                f"'{CONFIG_SECTION}' in the config must be a mapping."
            )

        names = [f for f in cls.__dataclass_fields__]
        missing = [name for name in names if name not in section]
        if missing:
            raise FallConfigError(
                f"Missing setting(s) in '{CONFIG_SECTION}': {', '.join(missing)}."
            )

        values: dict[str, float] = {}
        for name in names:
            number = _finite(section[name])
            if number is None:
                raise FallConfigError(
                    f"'{CONFIG_SECTION}.{name}' must be a finite number, "
                    f"got {section[name]!r}."
                )
            values[name] = number
        config_obj = cls(**values)
        config_obj._validate()
        return config_obj

    @classmethod
    def from_yaml(cls, path: str | Path) -> FallConfig:
        """Load ``config.yaml`` (or another YAML file) and build the config from it."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FallConfigError(f"Config file not found: {file_path}")
        with file_path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)
        return cls.from_mapping(data if data is not None else {})

    def _validate(self) -> None:
        positive = [
            "upright_angle_threshold",
            "horizontal_angle_threshold",
            "horizontal_aspect_ratio_threshold",
            "hip_drop_threshold",
            "angle_jump_threshold",
            "confirmation_duration",
            "recovery_duration",
            "track_timeout",
        ]
        for name in positive:
            if getattr(self, name) <= 0:
                raise FallConfigError(
                    f"'{CONFIG_SECTION}.{name}' must be greater than 0."
                )
        if self.alert_cooldown < 0:
            raise FallConfigError(
                f"'{CONFIG_SECTION}.alert_cooldown' must be 0 or greater."
            )
        if self.horizontal_angle_threshold > 90:
            raise FallConfigError(
                f"'{CONFIG_SECTION}.horizontal_angle_threshold' must be at most 90."
            )
        if self.upright_angle_threshold > self.horizontal_angle_threshold:
            raise FallConfigError(
                f"'{CONFIG_SECTION}.upright_angle_threshold' must not exceed "
                "horizontal_angle_threshold."
            )


class FallState(enum.Enum):
    """State of one tracked person."""

    NORMAL = "NORMAL"
    SUSPECT = "SUSPECT"
    FALL_CONFIRMED = "FALL_CONFIRMED"


@dataclass(frozen=True)
class FallMeasurement:
    """What the detector needs to know about one person in one frame."""

    timestamp: float
    torso_angle_deg: float | None = None
    bbox_aspect: float | None = None
    hip_center_y: float | None = None
    torso_length: float | None = None


@dataclass(frozen=True)
class FallEvent:
    """A confirmed fall. The measurement fields come from the confirming frame."""

    track_id: int
    timestamp: float
    torso_angle_deg: float | None
    bbox_aspect: float | None
    hip_center_y: float | None
    torso_length: float | None
    suspect_since: float


@dataclass(frozen=True)
class StateTransition:
    """One entry of a track's short state history."""

    timestamp: float
    old_state: FallState
    new_state: FallState


@dataclass(frozen=True)
class Baseline:
    """Median standing values of one person (from up to ``BASELINE_SIZE`` frames)."""

    torso_angle_deg: float
    hip_center_y: float
    torso_length: float
    samples: int


class _Posture(enum.Enum):
    UPRIGHT = enum.auto()
    HORIZONTAL = enum.auto()
    OTHER = enum.auto()
    UNKNOWN = enum.auto()


@dataclass
class _Track:
    """All internal data of one tracking ID. Deleting this object forgets the person."""

    last_seen: float
    last_valid: float
    state: FallState = FallState.NORMAL
    state_entered_at: float = 0.0
    recovery_started_at: float | None = None
    last_event_at: float | None = None
    transitions: deque[StateTransition] = field(
        default_factory=lambda: deque(maxlen=TRANSITION_HISTORY_SIZE)
    )
    angle_history: deque[tuple[float, float]] = field(default_factory=deque)
    hip_history: deque[tuple[float, float]] = field(default_factory=deque)
    baseline: deque[tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=BASELINE_SIZE)
    )


def _finite(value: object) -> float | None:
    """Return ``value`` as a float if it is a finite real number, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


class FallDetector:
    """Runs one fall state machine per tracking ID."""

    def __init__(self, config: FallConfig | Mapping[str, Any]) -> None:
        self.config = (
            config
            if isinstance(config, FallConfig)
            else FallConfig.from_mapping(config)
        )
        self._tracks: dict[int, _Track] = {}

    def get_state(self, track_id: int) -> FallState | None:
        """Current state of a track, or None if the track is unknown."""
        track = self._tracks.get(track_id)
        return track.state if track is not None else None

    def get_history(self, track_id: int) -> tuple[StateTransition, ...]:
        """Recent state transitions of a track (oldest first); empty if unknown."""
        track = self._tracks.get(track_id)
        return tuple(track.transitions) if track is not None else ()

    def get_baseline(self, track_id: int) -> Baseline | None:
        """Median standing values of a track, or None if there are none."""
        track = self._tracks.get(track_id)
        if track is None or not track.baseline:
            return None
        angles, hips, lengths = zip(*track.baseline, strict=True)
        return Baseline(
            torso_angle_deg=statistics.median(angles),
            hip_center_y=statistics.median(hips),
            torso_length=statistics.median(lengths),
            samples=len(track.baseline),
        )

    def get_last_event_time(self, track_id: int) -> float | None:
        """Timestamp of the last emitted event of a track."""
        track = self._tracks.get(track_id)
        return track.last_event_at if track is not None else None

    @property
    def tracked_ids(self) -> tuple[int, ...]:
        """IDs that currently have stored state."""
        return tuple(self._tracks)

    def update(self, track_id: int, measurement: FallMeasurement) -> FallEvent | None:
        """Process one measurement; return a FallEvent only on a confirmed fall."""
        ts = _finite(measurement.timestamp)
        if ts is None:
            return None
        self.prune(ts)

        track = self._tracks.get(track_id)
        if track is not None and ts < track.last_seen:
            return None
        if track is None:
            track = _Track(last_seen=ts, last_valid=ts, state_entered_at=ts)
            self._tracks[track_id] = track
        track.last_seen = ts

        angle = _finite(measurement.torso_angle_deg)
        aspect = _finite(measurement.bbox_aspect)
        hip = _finite(measurement.hip_center_y)
        torso = _finite(measurement.torso_length)
        posture = self._classify(angle, aspect)

        if (
            posture is not _Posture.UNKNOWN
            and ts - track.last_valid > self.config.track_timeout
        ):
            self._reset_continuity(track, ts)
        self._record_history(track, ts, angle, hip)
        if posture is _Posture.UNKNOWN:
            return None
        track.last_valid = ts

        event = self._advance(
            track_id, track, posture, ts, measurement_values=(angle, aspect, hip, torso)
        )
        self._update_baseline(track, posture, angle, hip, torso)
        return event

    def prune(self, now: float) -> tuple[int, ...]:
        """Forget every track with no measurement for longer than ``track_timeout``."""
        current = _finite(now)
        if current is None:
            return ()
        timeout = self.config.track_timeout
        stale = [
            tid
            for tid, t in self._tracks.items()
            if current - t.last_seen > timeout + _EPS
        ]
        for tid in stale:
            del self._tracks[tid]
        return tuple(stale)

    def _classify(self, angle: float | None, aspect: float | None) -> _Posture:
        cfg = self.config
        if angle is None:
            return _Posture.UNKNOWN
        if angle < cfg.upright_angle_threshold:
            return _Posture.UPRIGHT
        if angle < cfg.horizontal_angle_threshold:
            return _Posture.OTHER
        if aspect is None:
            return _Posture.UNKNOWN
        if aspect >= cfg.horizontal_aspect_ratio_threshold:
            return _Posture.HORIZONTAL
        return _Posture.OTHER

    @staticmethod
    def _record_history(
        track: _Track, ts: float, angle: float | None, hip: float | None
    ) -> None:
        for history, value in ((track.angle_history, angle), (track.hip_history, hip)):
            if value is not None:
                history.append((ts, value))
            while history and history[0][0] < ts - MOTION_WINDOW_S - _EPS:
                history.popleft()

    @staticmethod
    def _rate(history: deque[tuple[float, float]], ts: float) -> float | None:
        """Change per second over the motion window."""
        if not history or history[-1][0] != ts:
            return None
        oldest_t, oldest_value = history[0]
        span = ts - oldest_t
        if span < MIN_RATE_SPAN_S - _EPS:
            return None
        return (history[-1][1] - oldest_value) / span

    def _sudden_movement(self, track: _Track, ts: float) -> bool:
        cfg = self.config
        angle_rate = self._rate(track.angle_history, ts)
        if angle_rate is not None and abs(angle_rate) >= cfg.angle_jump_threshold:
            return True

        hip_rate = self._rate(track.hip_history, ts)
        if hip_rate is not None and track.baseline:
            torso_length = statistics.median(sample[2] for sample in track.baseline)
            if torso_length > 0 and hip_rate / torso_length >= cfg.hip_drop_threshold:
                return True
        return False

    def _advance(
        self,
        track_id: int,
        track: _Track,
        posture: _Posture,
        ts: float,
        measurement_values: tuple[
            float | None, float | None, float | None, float | None
        ],
    ) -> FallEvent | None:
        cfg = self.config

        if track.state is FallState.NORMAL:
            if posture is _Posture.HORIZONTAL and self._sudden_movement(track, ts):
                self._set_state(track, FallState.SUSPECT, ts)
            return None

        if track.state is FallState.SUSPECT:
            if posture is not _Posture.HORIZONTAL:
                self._set_state(track, FallState.NORMAL, ts)
                return None
            if ts - track.state_entered_at >= cfg.confirmation_duration - _EPS:
                suspect_since = track.state_entered_at
                self._set_state(track, FallState.FALL_CONFIRMED, ts)
                return self._make_event(
                    track_id, track, ts, suspect_since, measurement_values
                )
            return None

        if posture is not _Posture.UPRIGHT:
            track.recovery_started_at = None
            return None
        if track.recovery_started_at is None:
            track.recovery_started_at = ts
        if ts - track.recovery_started_at >= cfg.recovery_duration - _EPS:
            self._set_state(track, FallState.NORMAL, ts)
        return None

    def _make_event(
        self,
        track_id: int,
        track: _Track,
        ts: float,
        suspect_since: float,
        values: tuple[float | None, float | None, float | None, float | None],
    ) -> FallEvent | None:
        """Emit an event unless the cooldown suppresses it."""
        last = track.last_event_at
        if last is not None and ts - last < self.config.alert_cooldown - _EPS:
            return None
        track.last_event_at = ts
        angle, aspect, hip, torso = values
        return FallEvent(
            track_id=track_id,
            timestamp=ts,
            torso_angle_deg=angle,
            bbox_aspect=aspect,
            hip_center_y=hip,
            torso_length=torso,
            suspect_since=suspect_since,
        )

    @staticmethod
    def _set_state(track: _Track, new_state: FallState, ts: float) -> None:
        track.transitions.append(StateTransition(ts, track.state, new_state))
        track.state = new_state
        track.state_entered_at = ts
        track.recovery_started_at = None

    def _reset_continuity(self, track: _Track, ts: float) -> None:
        """Back to NORMAL after a long gap; the cooldown time and baseline are kept."""
        if track.state is not FallState.NORMAL:
            self._set_state(track, FallState.NORMAL, ts)
        track.recovery_started_at = None

    @staticmethod
    def _update_baseline(
        track: _Track,
        posture: _Posture,
        angle: float | None,
        hip: float | None,
        torso: float | None,
    ) -> None:
        """Remember standing values (only NORMAL + UPRIGHT + all three values valid)."""
        if track.state is not FallState.NORMAL or posture is not _Posture.UPRIGHT:
            return
        if angle is None or hip is None or torso is None:
            return
        track.baseline.append((angle, hip, torso))
