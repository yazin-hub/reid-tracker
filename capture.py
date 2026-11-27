"""capture.py - Module 1: the video loop.

WHAT IT DOES
    Opens a video source (webcam or video file), shows each frame in a window
    with a live FPS counter, and quits when you press 'q'.
    Optional record mode (--record) also saves the frames to clips/ as .mp4,
    so we can build a set of reproducible test clips.

INPUTS
    config.yaml  -> `source`: 0 for the webcam, or a path such as clips/test1.mp4
    --source     -> optional command-line override of config.yaml's source
    --record     -> optional flag: save this session to clips/<name>.mp4
    --name       -> optional clip name for --record (letters, numbers, - and _);
                    default is clip_<timestamp>. Never overwrites an existing clip.

OUTPUTS
    A window titled "capture". With --record, one .mp4 file in clips/.

WHAT TO CHECK IF IT BREAKS
    - "Could not open source": webcam index wrong (try 1), another app is using
      the camera, or on macOS the terminal has no Camera permission
      (System Settings -> Privacy & Security -> Camera). For files, check the path.
    - Window opens but is black / frozen: the first frames can be empty; if it
      persists, print frame.shape to confirm frames are really arriving.
    - Video file plays far too fast or slow: the file's FPS metadata may be 0 or wrong.
    - Recorded file is empty (0 bytes): the codec failed; check the writer opened.
    - FPS looks low: this loop does no model work yet, so it is limited by the
      camera (usually ~30 FPS) or by the display.
"""

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

Source = int | str  # webcam index or video file path

CONFIG_PATH = Path("config.yaml")
CLIPS_DIR = Path("clips")
WINDOW_NAME = "capture"
QUIT_KEY = ord("q")
FALLBACK_FPS = 30.0      # used when a webcam does not report its FPS
FPS_SMOOTHING = 0.9      # closer to 1.0 = smoother but slower to react


def load_source(override: str | None) -> Source:
    """Return the video source: an int (webcam index) or a str (file path).

    YAML gives us 0 as an int already, but a command-line argument is always a
    string, so "0" must be turned back into an int. OpenCV treats int and str
    differently: an int means "camera number", a str means "file path".
    """
    if override is not None:
        raw = override
    else:
        with CONFIG_PATH.open() as f:
            raw = yaml.safe_load(f)["source"]

    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return raw


def open_capture(source: Source) -> cv2.VideoCapture:
    """Open the source and fail early with a clear message if it cannot be read."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open source {source!r}. "
            "Webcam: check camera permission and that no other app uses it. "
            "File: check the path."
        )
    return cap


def clip_path(name: str | None) -> Path:
    """Return where the clip will be saved: clips/<name>.mp4.

    Without a name we use a timestamp. The name is checked so it cannot contain
    slashes or dots (which could write outside clips/), and an existing clip is
    never overwritten.
    """
    if name is None:
        name = "clip_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(
            f"Bad clip name {name!r}: use only letters, numbers, - and _."
        )
    path = CLIPS_DIR / f"{name}.mp4"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Pick another --name.")
    return path


def open_writer(
    cap: cv2.VideoCapture, frame_size: tuple[int, int], path: Path
) -> cv2.VideoWriter:
    """Create a VideoWriter that saves to the given path inside clips/."""
    CLIPS_DIR.mkdir(exist_ok=True)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = FALLBACK_FPS

    # 'mp4v' is the codec that OpenCV can write to .mp4 on every platform.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer


def update_fps(previous_fps: float, last_time: float) -> tuple[float, float]:
    """Return (new_smoothed_fps, now). Smoothing stops the number flickering."""
    now = time.perf_counter()
    elapsed = now - last_time
    instant_fps = 1.0 / elapsed if elapsed > 0 else previous_fps
    if previous_fps == 0.0:
        return instant_fps, now
    smoothed = FPS_SMOOTHING * previous_fps + (1 - FPS_SMOOTHING) * instant_fps
    return smoothed, now


def draw_fps(frame: np.ndarray, fps: float) -> None:
    """Draw the FPS text onto the frame (this changes the frame in place)."""
    cv2.putText(
        frame, f"FPS: {fps:.1f}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2,
    )


def playback_delay_ms(cap: cv2.VideoCapture, is_file: bool) -> int:
    """How long to wait between frames.

    A webcam delivers frames at its own pace, so we only wait 1 ms for key presses.
    A file would play as fast as the CPU allows, so we wait one frame-time instead.
    """
    if not is_file:
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = FALLBACK_FPS
    return max(1, int(1000 / fps))


def run(source: Source, record: bool, name: str | None) -> None:
    # Check the clip name first, so a bad name fails before the camera opens.
    path = clip_path(name) if record else None
    cap = open_capture(source)
    is_file = isinstance(source, str)
    delay_ms = playback_delay_ms(cap, is_file)

    writer = None
    fps = 0.0
    last_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                # For a file this is the normal end of the video.
                # For a webcam it means the camera stopped giving frames.
                print("No more frames - stopping.")
                break

            # frame.shape is (height, width, 3): rows, columns, BGR channels.
            if record and writer is None:
                height, width = frame.shape[:2]
                writer = open_writer(cap, (width, height), path)
                print(f"Recording to {path}")

            # Save BEFORE drawing the FPS, so clips stay clean for later modules.
            if writer is not None:
                writer.write(frame)

            fps, last_time = update_fps(fps, last_time)
            display = frame.copy()
            draw_fps(display, fps)
            cv2.imshow(WINDOW_NAME, display)

            if cv2.waitKey(delay_ms) & 0xFF == QUIT_KEY:
                break
    finally:
        # Always release hardware and files, even if something crashed above.
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show and optionally record video.")
    parser.add_argument("--source", default=None,
                        help="webcam index or video path (default: config.yaml)")
    parser.add_argument("--record", action="store_true",
                        help="save this session to clips/")
    parser.add_argument("--name", default=None,
                        help="clip name for --record, e.g. leave_return "
                             "(default: clip_<timestamp>)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(load_source(args.source), args.record, args.name)
