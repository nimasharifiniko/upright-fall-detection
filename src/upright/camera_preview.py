"""Simple camera preview with automatic frame resizing."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import cv2

from upright.camera import FrameSource, VideoSourceError

WINDOW_NAME = "UpRight camera preview (press q to quit)"

# Maximum preview dimensions in pixels.
MAX_PREVIEW_WIDTH = 960
MAX_PREVIEW_HEIGHT = 600


def parse_source(text: str) -> int | str:
    """Convert numeric arguments to webcam indices."""
    text = text.strip()
    return int(text) if text.isdigit() else text


def resize_for_preview(frame):
    """Resize a frame to fit the preview window without distortion."""
    height, width = frame.shape[:2]

    scale = min(
        MAX_PREVIEW_WIDTH / width,
        MAX_PREVIEW_HEIGHT / height,
        1.0,
    )

    if scale < 1.0:
        new_width = round(width * scale)
        new_height = round(height * scale)
        frame = cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA,
        )

    return frame


def main(argv: Sequence[str] | None = None) -> int:
    """Run the preview. Returns a process exit code."""
    parser = argparse.ArgumentParser(description="UpRight camera preview")
    parser.add_argument(
        "source",
        nargs="?",
        default="0",
        help="webcam index, video file path or RTSP URL (default: 0)",
    )
    args = parser.parse_args(argv)

    try:
        source = FrameSource(parse_source(args.source))
    except (VideoSourceError, ValueError) as error:
        print(f"Error: {error}")
        return 1

    delay_ms = max(1, round(1000 / source.fps)) if source.is_file else 1

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, MAX_PREVIEW_WIDTH, MAX_PREVIEW_HEIGHT)

        while True:
            success, frame, _timestamp = source.read()

            if not success or frame is None:
                print("No more frames (end of file or camera disconnected).")
                break

            preview_frame = resize_for_preview(frame)
            cv2.imshow(WINDOW_NAME, preview_frame)

            if cv2.waitKey(delay_ms) & 0xFF == ord("q"):
                break

    finally:
        source.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
