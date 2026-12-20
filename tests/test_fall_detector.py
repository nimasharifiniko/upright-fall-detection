"""Unit tests for upright.fall_detector."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from upright.fall_detector import (
    BASELINE_SIZE,
    FallConfig,
    FallConfigError,
    FallDetector,
    FallEvent,
    FallMeasurement,
    FallState,
)

DT = 0.1

CFG: dict[str, float] = {
    "upright_angle_threshold": 35,
    "horizontal_angle_threshold": 60,
    "horizontal_aspect_ratio_threshold": 1.1,
    "hip_drop_threshold": 0.6,
    "angle_jump_threshold": 40,
    "confirmation_duration": 1.5,
    "recovery_duration": 3.0,
    "alert_cooldown": 60,
    "track_timeout": 5,
}

Frame = tuple[float | None, float | None, float | None, float | None]
STAND: Frame = (10.0, 0.45, 300.0, 100.0)
LIE: Frame = (85.0, 1.8, 380.0, 60.0)


def make_detector(**overrides: float) -> FallDetector:
    return FallDetector({**CFG, **overrides})


def stand(seconds: float) -> list[Frame]:
    return [STAND] * round(seconds / DT)


def lie(seconds: float) -> list[Frame]:
    return [LIE] * round(seconds / DT)


def fall() -> list[Frame]:
    """Torso goes from 10 to 85 degrees within 0.5 s."""
    frames: list[Frame] = []
    for f in (0.2, 0.4, 0.6, 0.8, 1.0):
        frames.append((10 + 75 * f, 0.45 + 1.35 * f, 300 + 80 * f, 100 - 40 * f))
    return frames


def sit() -> list[Frame]:
    """Fast sit-down: hips drop 100 px in 0.4 s but the torso stays upright."""
    frames: list[Frame] = []
    for f in (0.25, 0.5, 0.75, 1.0):
        frames.append((10 + 8 * f, 0.45 + 0.1 * f, 300 + 100 * f, 100 - 10 * f))
    return frames


class Runner:
    """Feeds frames of ONE track to a detector at 10 Hz and collects emitted events."""

    def __init__(
        self, detector: FallDetector, track_id: int = 1, start: float = 0.0
    ) -> None:
        self.detector = detector
        self.track_id = track_id
        self.start = start
        self.n = 0
        self.events: list[FallEvent] = []

    @property
    def t(self) -> float:
        return round(self.start + self.n * DT, 6)

    def run(self, frames: list[Frame]) -> Runner:
        for angle, aspect, hip, torso in frames:
            event = self.detector.update(
                self.track_id, FallMeasurement(self.t, angle, aspect, hip, torso)
            )
            self.n += 1
            if event is not None:
                self.events.append(event)
        return self

    def stand_until(self, t: float) -> Runner:
        return self.run(stand(max(0.0, t - self.t)))

    @property
    def state(self) -> FallState | None:
        return self.detector.get_state(self.track_id)

    def states(self) -> list[FallState]:
        """Sequence of states entered (from the transition history)."""
        return [tr.new_state for tr in self.detector.get_history(self.track_id)]


def test_confirmed_fall_returns_exactly_one_event() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall() + lie(2.5))

    assert len(runner.events) == 1
    event = runner.events[0]
    assert event.track_id == 1
    assert event.torso_angle_deg == 85.0
    assert event.bbox_aspect == 1.8
    assert event.hip_center_y == 380.0
    assert event.torso_length == 60.0
    assert event.suspect_since == pytest.approx(2.3)
    assert event.timestamp == pytest.approx(3.8)
    assert runner.states() == [FallState.SUSPECT, FallState.FALL_CONFIRMED]
    assert runner.state is FallState.FALL_CONFIRMED


def test_recovery_before_confirmation_gives_no_event() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall() + lie(1.0) + stand(3.0))

    assert runner.events == []
    assert runner.states() == [FallState.SUSPECT, FallState.NORMAL]
    assert runner.state is FallState.NORMAL


def test_fast_sitting_is_not_a_fall() -> None:
    runner = Runner(make_detector())
    runner.run(stand(2.0))
    runner.run(sit())
    runner.run([sit()[-1]] * 30)

    assert runner.events == []
    assert runner.state is FallState.NORMAL
    assert runner.detector.get_history(1) == ()


def test_multiple_people_are_independent() -> None:
    detector = make_detector()
    frames_1 = stand(2.0) + fall() + lie(3.0)
    frames_2 = stand(len(frames_1) * DT)
    events: list[FallEvent] = []
    for i, (f1, f2) in enumerate(zip(frames_1, frames_2, strict=True)):
        t = round(i * DT, 6)
        for tid, (angle, aspect, hip, torso) in ((1, f1), (2, f2)):
            event = detector.update(tid, FallMeasurement(t, angle, aspect, hip, torso))
            if event is not None:
                events.append(event)

    assert [e.track_id for e in events] == [1]
    assert detector.get_state(1) is FallState.FALL_CONFIRMED
    assert detector.get_state(2) is FallState.NORMAL
    assert detector.get_history(2) == ()


def test_cooldown_suppresses_second_fall_and_allows_third() -> None:
    runner = Runner(make_detector())
    runner.run(stand(2.0) + fall() + lie(2.5))
    assert len(runner.events) == 1
    first = runner.events[0].timestamp

    runner.run(stand(3.5))
    assert runner.state is FallState.NORMAL
    runner.stand_until(first + 28.0).run(fall() + lie(2.5))
    second_confirm = runner.detector.get_history(1)[-1].timestamp
    assert 28.0 < second_confirm - first < 60.0
    assert len(runner.events) == 1
    assert runner.state is FallState.FALL_CONFIRMED
    assert runner.detector.get_last_event_time(1) == first

    runner.run(stand(3.5))
    runner.stand_until(first + 88.0).run(fall() + lie(2.5))
    assert len(runner.events) == 2
    assert runner.events[1].timestamp - first == pytest.approx(89.8, abs=0.3)
    assert runner.detector.get_last_event_time(1) == runner.events[1].timestamp


def test_suppressed_event_does_not_restart_the_cooldown() -> None:
    runner = Runner(make_detector())
    runner.run(stand(2.0) + fall() + lie(2.5))
    first = runner.events[0].timestamp
    runner.run(stand(3.5)).stand_until(first + 28.0).run(fall() + lie(2.5))
    assert len(runner.events) == 1

    runner.run(stand(3.5)).stand_until(first + 63.0).run(fall() + lie(2.5))
    assert len(runner.events) == 2
    assert 60.0 <= runner.events[1].timestamp - first < 70.0


def test_track_timeout_removes_all_state() -> None:
    detector = make_detector()
    runner = Runner(detector).run(stand(2.0) + fall() + lie(2.5))
    assert detector.get_state(1) is FallState.FALL_CONFIRMED
    assert detector.get_baseline(1) is not None
    last_seen = runner.t - DT

    removed = detector.prune(last_seen + 6.0)

    assert removed == (1,)
    assert detector.get_state(1) is None
    assert detector.get_baseline(1) is None
    assert detector.get_history(1) == ()
    assert detector.get_last_event_time(1) is None
    assert detector.tracked_ids == ()


def test_no_duplicate_events_while_fall_confirmed() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall() + lie(60.0))
    assert len(runner.events) == 1
    assert runner.state is FallState.FALL_CONFIRMED


def test_cooldown_is_isolated_per_track() -> None:
    detector = make_detector()
    first = Runner(detector, track_id=1).run(stand(2.0) + fall() + lie(2.5))
    second = Runner(detector, track_id=2).run(stand(5.0) + fall() + lie(2.5))

    assert len(first.events) == 1
    assert len(second.events) == 1
    assert detector.get_last_event_time(1) != detector.get_last_event_time(2)


def test_exact_state_transitions_and_recovery_to_normal() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall() + lie(2.5) + stand(3.5))
    history = runner.detector.get_history(1)

    assert [(h.old_state, h.new_state) for h in history] == [
        (FallState.NORMAL, FallState.SUSPECT),
        (FallState.SUSPECT, FallState.FALL_CONFIRMED),
        (FallState.FALL_CONFIRMED, FallState.NORMAL),
    ]
    assert history[0].timestamp == pytest.approx(2.3)
    assert history[1].timestamp == pytest.approx(3.8)
    assert history[2].timestamp == pytest.approx(8.0)


def test_recovery_timer_is_cancelled_if_person_goes_down_again() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall() + lie(2.5))
    runner.run(stand(2.0))
    assert runner.state is FallState.FALL_CONFIRMED
    runner.run(lie(0.5))
    runner.run(stand(2.5))
    assert runner.state is FallState.FALL_CONFIRMED
    runner.run(stand(1.0))
    assert runner.state is FallState.NORMAL
    assert len(runner.events) == 1


def test_sitting_up_halfway_does_not_count_as_recovery() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall() + lie(2.5))
    runner.run([(45.0, 0.9, 340.0, 80.0)] * 80)
    assert runner.state is FallState.FALL_CONFIRMED


def test_events_use_the_confirming_frame_and_are_immutable() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall() + lie(2.5))
    with pytest.raises(dataclasses.FrozenInstanceError):
        runner.events[0].track_id = 5


def test_angle_cue_alone_is_enough() -> None:
    flat = [(a, asp, 300.0, 100.0) for a, asp, _h, _t in fall()]
    lying = [(85.0, 1.8, 300.0, 100.0)] * 25
    runner = Runner(make_detector()).run(stand(2.0) + flat + lying)
    assert len(runner.events) == 1


def hip_only_frames() -> list[Frame]:
    """Angle moves slowly while the hips drop quickly."""
    frames: list[Frame] = []
    for i in range(46):
        t = i * DT
        angle = min(80.0, 10.0 + max(0.0, t - 1.0) * 30.0)
        hip = 300.0 + (min(t, 3.0) - 2.0) * 80.0 if t > 2.0 else 300.0
        aspect = 1.5 if angle >= 60 else 0.45
        frames.append((angle, aspect, hip, 100.0))
    return frames


def test_hip_drop_cue_alone_is_enough() -> None:
    runner = Runner(make_detector()).run(hip_only_frames())
    assert len(runner.events) == 1
    assert runner.detector.get_history(1)[0].timestamp == pytest.approx(2.8)


def test_slow_lying_down_is_not_a_fall() -> None:
    ramp: list[Frame] = []
    for i in range(60):
        f = (i + 1) / 60
        ramp.append((10 + 75 * f, 0.45 + 1.35 * f, 300 + 80 * f, 100 - 40 * f))
    runner = Runner(make_detector()).run(stand(2.0) + ramp + lie(5.0))
    assert runner.events == []
    assert runner.state is FallState.NORMAL


def test_person_first_seen_already_lying_is_not_a_fall() -> None:
    runner = Runner(make_detector()).run(lie(10.0))
    assert runner.events == []
    assert runner.state is FallState.NORMAL


def test_fast_movement_with_tall_box_is_not_a_fall() -> None:
    bending = [
        (10 + 75 * f, 0.5, 300 + 40 * f, 100.0) for f in (0.2, 0.4, 0.6, 0.8, 1.0)
    ]
    runner = Runner(make_detector()).run(
        stand(2.0) + bending + [(85.0, 0.5, 340.0, 100.0)] * 30
    )
    assert runner.events == []
    assert runner.state is FallState.NORMAL


def test_single_frame_glitch_never_confirms() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + [LIE] + stand(3.0))
    assert runner.events == []
    assert runner.state is FallState.NORMAL
    assert runner.states() == [FallState.SUSPECT, FallState.NORMAL]


def test_baseline_is_median_of_latest_30_upright_samples() -> None:
    runner = Runner(make_detector())
    frames: list[Frame] = [(i / 2, 0.45, 300.0 + i, 100.0 + i) for i in range(40)]
    runner.run(frames)
    baseline = runner.detector.get_baseline(1)

    assert baseline is not None
    assert baseline.samples == BASELINE_SIZE == 30
    assert baseline.torso_angle_deg == pytest.approx(12.25)
    assert baseline.hip_center_y == pytest.approx(324.5)
    assert baseline.torso_length == pytest.approx(124.5)


def test_baseline_with_few_samples_uses_what_exists() -> None:
    runner = Runner(make_detector()).run(
        [(10.0, 0.45, 300.0, 100.0), (20.0, 0.45, 310.0, 110.0)]
    )
    baseline = runner.detector.get_baseline(1)
    assert baseline is not None
    assert baseline.samples == 2
    assert baseline.torso_length == pytest.approx(105.0)
    assert make_detector().get_baseline(99) is None


def test_baseline_ignores_invalid_and_non_upright_frames() -> None:
    runner = Runner(make_detector())
    runner.run(stand(1.0))
    runner.run(
        [
            (None, 0.45, 300.0, 100.0),
            (10.0, 0.45, None, 100.0),
            (10.0, 0.45, 300.0, None),
        ]
    )
    runner.run([(50.0, 0.9, 340.0, 80.0)] * 5)
    baseline = runner.detector.get_baseline(1)
    assert baseline is not None
    assert baseline.samples == 10


def test_baseline_is_frozen_while_suspect_or_fall_confirmed() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall())
    assert runner.state is FallState.SUSPECT
    frozen = runner.detector.get_baseline(1)

    runner.run(lie(2.0))
    runner.run(stand(2.0))
    assert runner.state is FallState.FALL_CONFIRMED
    assert runner.detector.get_baseline(1) == frozen


def test_baseline_resumes_after_recovery() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall() + lie(2.5) + stand(3.5))
    before = runner.detector.get_baseline(1)
    assert runner.state is FallState.NORMAL
    runner.run([(10.0, 0.45, 300.0, 140.0)] * 40)
    after = runner.detector.get_baseline(1)
    assert before is not None and after is not None
    assert after.torso_length > before.torso_length


@pytest.mark.parametrize(
    "bad",
    [
        FallMeasurement(0.0),
        FallMeasurement(0.0, float("nan"), 1.8, 380.0, 60.0),
        FallMeasurement(0.0, 85.0, float("nan"), 380.0, 60.0),
        FallMeasurement(0.0, float("inf"), 1.8, 380.0, 60.0),
        FallMeasurement(0.0, 85.0, float("-inf"), 380.0, 60.0),
        FallMeasurement(0.0, "85", 1.8, 380.0, 60.0),
        FallMeasurement(0.0, True, 1.8, 380.0, 60.0),
        FallMeasurement(0.0, None, 1.8, 380.0, 60.0),
        FallMeasurement(0.0, 85.0, None, 380.0, 60.0),
    ],
)
def test_missing_or_invalid_measurements_never_produce_events(
    bad: FallMeasurement,
) -> None:
    detector = make_detector()
    Runner(detector).run(stand(2.0))
    for i in range(100):
        event = detector.update(
            1, dataclasses.replace(bad, timestamp=round(2.0 + i * DT, 6))
        )
        assert event is None
    assert detector.get_state(1) is FallState.NORMAL


def test_unknown_frames_do_not_confirm_a_suspect_fall() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall())
    assert runner.state is FallState.SUSPECT
    runner.run([(None, None, None, None)] * 30)
    assert runner.events == []
    assert runner.state is FallState.SUSPECT


def test_long_blind_period_resets_a_suspect_track() -> None:
    runner = Runner(make_detector()).run(stand(2.0) + fall())
    runner.run([(None, None, None, None)] * 60)
    runner.run(lie(3.0))
    assert runner.events == []
    assert runner.state is FallState.NORMAL


def test_one_missing_frame_does_not_break_a_confirming_fall() -> None:
    frames = stand(2.0) + fall() + lie(0.5) + [(None, None, None, None)] + lie(2.0)
    runner = Runner(make_detector()).run(frames)
    assert len(runner.events) == 1


def test_out_of_order_frames_are_ignored() -> None:
    detector = make_detector()
    runner = Runner(detector).run(stand(2.0) + fall() + lie(0.5))
    assert runner.state is FallState.SUSPECT
    history_before = detector.get_history(1)

    for old_t in (0.5, 1.0, 2.0):
        assert detector.update(1, FallMeasurement(old_t, *STAND)) is None
    assert detector.get_state(1) is FallState.SUSPECT
    assert detector.get_history(1) == history_before

    runner.run(lie(2.0))
    assert len(runner.events) == 1


def test_equal_timestamp_is_accepted_without_duplicate_events() -> None:
    detector = make_detector()
    runner = Runner(detector).run(stand(2.0) + fall() + lie(2.5))
    last_t = round(runner.t - DT, 6)
    assert len(runner.events) == 1
    assert detector.update(1, FallMeasurement(last_t, *LIE)) is None
    assert detector.get_state(1) is FallState.FALL_CONFIRMED


@pytest.mark.parametrize(
    "bad_ts", [float("nan"), float("inf"), float("-inf"), None, "5"]
)
def test_invalid_timestamp_is_ignored(bad_ts: Any) -> None:
    detector = make_detector()
    assert detector.update(1, FallMeasurement(bad_ts, *STAND)) is None
    assert detector.tracked_ids == ()


def test_timestamps_may_start_at_any_value() -> None:
    runner = Runner(make_detector(), start=1_000_000.0).run(
        stand(2.0) + fall() + lie(2.5)
    )
    assert len(runner.events) == 1


def test_prune_uses_strictly_greater_than_timeout() -> None:
    detector = make_detector()
    detector.update(1, FallMeasurement(10.0, *STAND))
    assert detector.prune(15.0) == ()
    assert detector.prune(15.1) == (1,)


def test_inactive_tracks_are_pruned_during_updates() -> None:
    detector = make_detector()
    Runner(detector, track_id=1).run(stand(1.0))
    Runner(detector, track_id=2, start=1.0).run(stand(1.0))
    assert set(detector.tracked_ids) == {1, 2}

    detector.update(2, FallMeasurement(7.5, *STAND))
    assert detector.tracked_ids == (2,)
    assert detector.get_state(1) is None


def test_pruning_also_forgets_the_cooldown() -> None:
    detector = make_detector()
    first = Runner(detector).run(stand(2.0) + fall() + lie(2.5))
    assert len(first.events) == 1
    detector.prune(first.t + 10.0)

    second = Runner(detector, start=first.t + 10.0).run(stand(2.0) + fall() + lie(2.5))
    assert len(second.events) == 1


def test_many_short_lived_tracks_do_not_accumulate() -> None:
    detector = make_detector()
    for track_id in range(500):
        detector.update(track_id, FallMeasurement(track_id * 1.0, *STAND))
    assert len(detector.tracked_ids) <= 6


def test_state_history_is_bounded() -> None:
    runner = Runner(make_detector())
    for _ in range(40):
        runner.run(stand(1.2) + [LIE])
    assert len(runner.detector.get_history(1)) == 20


def test_confirmation_duration_comes_from_config() -> None:
    short = Runner(make_detector(confirmation_duration=1.0)).run(
        stand(2.0) + fall() + lie(1.2)
    )
    assert len(short.events) == 1

    long_ = Runner(make_detector(confirmation_duration=4.0)).run(
        stand(2.0) + fall() + lie(3.0)
    )
    assert long_.events == [] and long_.state is FallState.SUSPECT
    long_.run(lie(2.0))
    assert len(long_.events) == 1


def test_horizontal_angle_threshold_comes_from_config() -> None:
    runner = Runner(make_detector(horizontal_angle_threshold=88)).run(
        stand(2.0) + fall() + lie(5.0)
    )
    assert runner.events == []

    easy = Runner(make_detector(horizontal_angle_threshold=40)).run(
        stand(2.0) + fall() + lie(5.0)
    )
    assert len(easy.events) == 1


def test_aspect_threshold_comes_from_config() -> None:
    runner = Runner(make_detector(horizontal_aspect_ratio_threshold=2.5)).run(
        stand(2.0) + fall() + lie(5.0)
    )
    assert runner.events == []


def test_cue_thresholds_come_from_config() -> None:
    frames = stand(2.0) + fall() + lie(2.5)
    assert Runner(make_detector()).run(frames).events
    no_cues = make_detector(angle_jump_threshold=1000, hip_drop_threshold=1000)
    assert Runner(no_cues).run(frames).events == []
    assert Runner(make_detector(angle_jump_threshold=1000)).run(frames).events


def test_recovery_duration_comes_from_config() -> None:
    runner = Runner(make_detector(recovery_duration=10.0)).run(
        stand(2.0) + fall() + lie(2.5)
    )
    runner.run(stand(8.0))
    assert runner.state is FallState.FALL_CONFIRMED
    runner.run(stand(3.0))
    assert runner.state is FallState.NORMAL


def test_alert_cooldown_comes_from_config() -> None:
    runner = Runner(make_detector(alert_cooldown=0))
    runner.run(stand(2.0) + fall() + lie(2.5) + stand(3.5))
    runner.run(stand(2.0) + fall() + lie(2.5))
    assert len(runner.events) == 2


def test_track_timeout_comes_from_config() -> None:
    detector = make_detector(track_timeout=2.0)
    detector.update(1, FallMeasurement(0.0, *STAND))
    assert detector.prune(2.0) == ()
    assert detector.prune(2.5) == (1,)


def test_upright_threshold_comes_from_config() -> None:
    strict = Runner(make_detector(upright_angle_threshold=5)).run(stand(1.0))
    assert strict.detector.get_baseline(1) is None
    assert Runner(make_detector()).run(stand(1.0)).detector.get_baseline(1) is not None


def test_project_config_yaml_loads() -> None:
    path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = FallConfig.from_yaml(path)
    assert config.confirmation_duration > 0
    FallDetector(config)


def test_config_accepts_full_config_or_section_or_object() -> None:
    expected = FallConfig.from_mapping(CFG)
    assert (
        FallConfig.from_mapping({"fall_detection": CFG, "pose": {"imgsz": 640}})
        == expected
    )
    assert FallDetector(expected).config is expected
    assert expected.alert_cooldown == 60 and expected.track_timeout == 5


@pytest.mark.parametrize("missing", list(CFG))
def test_missing_setting_raises_clear_error(missing: str) -> None:
    broken = {k: v for k, v in CFG.items() if k != missing}
    with pytest.raises(FallConfigError, match=missing):
        FallDetector(broken)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("confirmation_duration", 0),
        ("confirmation_duration", -1),
        ("alert_cooldown", -5),
        ("hip_drop_threshold", "fast"),
        ("angle_jump_threshold", float("nan")),
        ("track_timeout", None),
        ("horizontal_angle_threshold", 120),
        ("upright_angle_threshold", 70),
        ("horizontal_aspect_ratio_threshold", True),
    ],
)
def test_invalid_setting_raises_clear_error(key: str, value: Any) -> None:
    with pytest.raises(FallConfigError):
        FallDetector({**CFG, key: value})


def test_invalid_config_containers() -> None:
    with pytest.raises(FallConfigError):
        FallConfig.from_mapping({"fall_detection": "oops"})
    with pytest.raises(FallConfigError):
        FallConfig.from_mapping([1, 2])
    with pytest.raises(FallConfigError):
        FallConfig.from_mapping({})


def test_from_yaml_errors_and_success(tmp_path: Path) -> None:
    with pytest.raises(FallConfigError, match="not found"):
        FallConfig.from_yaml(tmp_path / "missing.yaml")

    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(FallConfigError):
        FallConfig.from_yaml(empty)

    good = tmp_path / "good.yaml"
    lines = "\n".join(f"  {k}: {v}" for k, v in CFG.items())
    good.write_text(f"fall_detection:\n{lines}\n", encoding="utf-8")
    assert FallConfig.from_yaml(good) == FallConfig.from_mapping(CFG)


def test_prune_with_invalid_now_removes_nothing() -> None:
    detector = make_detector()
    detector.update(1, FallMeasurement(0.0, *STAND))
    assert detector.prune(float("nan")) == ()
    assert detector.tracked_ids == (1,)


def test_fall_is_detected_by_angle_cue_when_hip_and_torso_are_missing() -> None:
    no_hip = [(a, asp, None, None) for a, asp, _h, _t in fall()]
    lying: list[Frame] = [(85.0, 1.8, None, None)] * 25
    standing: list[Frame] = [(10.0, 0.45, None, None)] * 20
    runner = Runner(make_detector()).run(standing + no_hip + lying)
    assert len(runner.events) == 1
    assert runner.events[0].hip_center_y is None
    assert runner.detector.get_baseline(1) is None


def test_hip_cue_needs_a_standing_baseline() -> None:
    detector = make_detector()
    frames = [(a, asp, h, None) for a, asp, h, _t in hip_only_frames()]
    runner = Runner(detector).run(frames)
    assert runner.events == []


def test_lying_person_without_hip_data_is_not_a_fall() -> None:
    runner = Runner(make_detector()).run([(85.0, 1.8, None, None)] * 30)
    assert runner.events == []
    assert runner.state is FallState.NORMAL
