"""Measure how many frames per second UpRight can process (read + pose + tracking).

Examples (from the project root, venv active):
    python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 640
    python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 480
    python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" \
        --imgsz 480 --frame-stride 2

How the numbers are measured
----------------------------
* Model loading (and the one-time weights download) happens BEFORE the clock starts.
* Warm-up: the first ``--warmup`` frames (default 3) are read and run through the
  tracker, but they are NOT included in any reported number. The first inferences
  are slower (lazy initialisation), so counting them would understate the speed.
  Warm-up frames are still fed to the same PoseTracker, so tracking continues
  seamlessly into the measured part.
* Timed part: uses ``time.perf_counter()`` around the whole loop: reading every
  frame (also the skipped ones, because they must still be decoded) + pose
  inference + tracking for the frames that are processed.
* ``--frame-stride N``: processes every N-th frame and only reads/skips the others.
* Reported "Average processed FPS" = processed frames / elapsed seconds.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_WARMUP_FRAMES = 3


@dataclass(frozen=True)
class BenchmarkResult:
    """Numbers from one benchmark run (warm-up frames are excluded from all of them)."""

    total_frames_read: int
    frames_processed: int
    frame_stride: int
    imgsz: int
    warmup_frames: int
    elapsed_s: float
    source_fps: float

    @property
    def processed_fps(self) -> float:
        """Frames run through the pose model per wall-clock second."""
        return self.frames_processed / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def read_fps(self) -> float:
        """Video frames consumed per wall-clock second (includes skipped frames)."""
        return self.total_frames_read / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def realtime_factor(self) -> float:
        """``read_fps / source_fps``: 1.0 or more means the video plays in real time."""
        return self.read_fps / self.source_fps if self.source_fps > 0 else 0.0


def run_benchmark(
    source: Any,
    tracker: Any,
    frame_stride: int = 1,
    warmup_frames: int = DEFAULT_WARMUP_FRAMES,
) -> BenchmarkResult:
    """Run the benchmark with an already-opened ``FrameSource`` and ``PoseTracker``.

    Raises:
        ValueError: If ``frame_stride < 1`` or ``warmup_frames < 0``.
        RuntimeError: If the video ends during warm-up or has no frames to measure.
    """
    if frame_stride < 1:
        raise ValueError("frame_stride must be 1 or greater.")
    if warmup_frames < 0:
        raise ValueError("warmup_frames must be 0 or greater.")

    # Warm-up (not timed, not counted).
    for _ in range(warmup_frames):
        success, frame, _timestamp = source.read()
        if not success:
            raise RuntimeError(
                f"The video has fewer than {warmup_frames} frames, so the warm-up "
                "could not finish. Use a longer video or --warmup 0."
            )
        tracker.process(frame)

    # Timed part.
    total_read = 0
    processed = 0
    start = time.perf_counter()
    while True:
        success, frame, _timestamp = source.read()
        if not success:
            break
        if total_read % frame_stride == 0:
            tracker.process(frame)
            processed += 1
        total_read += 1
    elapsed = time.perf_counter() - start

    if total_read == 0:
        raise RuntimeError(
            "No frames left to measure after the warm-up. Use a longer video."
        )

    return BenchmarkResult(
        total_frames_read=total_read,
        frames_processed=processed,
        frame_stride=frame_stride,
        imgsz=int(getattr(tracker, "imgsz", 0)),
        warmup_frames=warmup_frames,
        elapsed_s=elapsed,
        source_fps=float(getattr(source, "fps", 0.0)),
    )


def format_report(result: BenchmarkResult) -> str:
    """Human-readable report plus a Markdown table row to paste into the README."""
    lines = [
        "",
        "=== UpRight FPS benchmark ===",
        f"Image size (imgsz)       : {result.imgsz}",
        f"Frame stride             : {result.frame_stride}",
        f"Warm-up frames (excluded): {result.warmup_frames}",
        f"Total frames read        : {result.total_frames_read}",
        f"Frames processed         : {result.frames_processed}",
        f"Total elapsed time       : {result.elapsed_s:.2f} s",
        f"Average processed FPS    : {result.processed_fps:.2f}",
        f"Video frames read per sec: {result.read_fps:.2f}",
        f"Video's own FPS          : {result.source_fps:.2f}",
        f"Real-time factor         : {result.realtime_factor:.2f}x "
        "(1.00x or more = keeps up)",
        "",
        "README row (add your laptop to the specs table):",
        "| imgsz | stride | frames read | frames processed | elapsed (s) "
        "| processed FPS |",
        (
            f"| {result.imgsz} | {result.frame_stride} "
            f"| {result.total_frames_read} | {result.frames_processed} "
            f"| {result.elapsed_s:.2f} | {result.processed_fps:.2f} |"
        ),
    ]
    return "\n".join(lines)


def _whole_number(text: str, minimum: int) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number.") from error
    if value < minimum:
        raise argparse.ArgumentTypeError(f"must be {minimum} or greater.")
    return value


def _positive_int(text: str) -> int:
    return _whole_number(text, 1)


def _non_negative_int(text: str) -> int:
    return _whole_number(text, 0)


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Benchmark UpRight pose + tracking FPS."
    )
    parser.add_argument("video", help="path to a video file")
    parser.add_argument(
        "--imgsz",
        type=_positive_int,
        default=None,
        help="pose image size (default: the value in config.yaml)",
    )
    parser.add_argument(
        "--frame-stride",
        type=_positive_int,
        default=1,
        help="process every N-th frame (default: 1 = every frame)",
    )
    parser.add_argument(
        "--warmup",
        type=_non_negative_int,
        default=DEFAULT_WARMUP_FRAMES,
        help=(
            f"frames processed before timing starts (default: {DEFAULT_WARMUP_FRAMES})"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)

    # Make `import upright` work even if the package is not pip-installed.
    src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from upright.camera import FrameSource, VideoSourceError
    from upright.pose import PoseTracker

    try:
        source = FrameSource(args.video)
    except (VideoSourceError, ValueError) as error:
        print(f"Error: {error}")
        return 1

    try:
        if not source.is_file:
            print("Error: the benchmark needs a video file, not a camera or stream.")
            return 1

        try:
            tracker = PoseTracker()  # model load / download: NOT timed
        except Exception as error:  # noqa: BLE001 - show any load problem clearly
            print(f"Error: could not load the pose model: {error}")
            return 1
        if args.imgsz is not None:
            tracker.imgsz = args.imgsz

        print(f"Benchmarking {args.video!r} ... (this can take a while)")
        try:
            result = run_benchmark(source, tracker, args.frame_stride, args.warmup)
        except RuntimeError as error:
            print(f"Error: {error}")
            return 1
        print(format_report(result))
        return 0
    finally:
        source.release()


if __name__ == "__main__":
    raise SystemExit(main())
