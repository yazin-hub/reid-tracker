"""select_target.py - Module 4: choose the target by clicking.

WHAT IT DOES
    Runs the live loop from module 3. Click a face on the playing video, or press
    SPACE to freeze the frame first and then click. The box under your click turns
    GREEN (the target); other boxes keep their ID colors.

WHY FREEZE IS THE CAREFUL OPTION
    A live click is judged against the next frame's boxes, so a fast-moving face
    can slip out from under it. On a frozen frame the click and the boxes refer
    to the exact same pixels.

HOW A CLICK BECOMES A TARGET
    The mouse callback only stores (x, y). The main loop then calls pick_track(),
    which finds the box containing that point and returns its track ID.
    The window code stays on the main thread.

KEYS
    SPACE = freeze and pick   C = clear the target   Q = quit

INPUTS
    config.yaml and the same --source option as tracker.py.

OUTPUTS
    target_id: the chosen track ID, or None. It is only an ID for now. After the
    person leaves, the returning face gets a NEW ID and green is lost. Fixing that
    is the job of the embedder, gallery and verifier (modules 5-7).

WHAT TO CHECK IF IT BREAKS
    - Click does nothing: the click was outside every box. The terminal says so.
    - Green box on the wrong face: boxes overlap at the click. The box whose center
      is closest to the click wins. Zoom in with a larger face or click its center.
    - Click lands off the box on a resized window: do not resize the window; the
      click is read in frame pixels and must match the frame size.
    - Green disappears after the person leaves and returns: expected (see OUTPUTS).
"""

import argparse
import time
from dataclasses import dataclass

import cv2
import numpy as np

import capture  # module 1: video loop helpers
import proposer  # module 2: detector
import tracker  # module 3: tracks with IDs

GREEN = (0, 255, 0)  # BGR. Reserved for the target.
SPACE_KEY = ord(" ")
CLEAR_KEY = ord("c")
BANNER_COLOR = (0, 215, 255)
MISS_BANNER_FRAMES = 30  # about 1-2 seconds of "no face there" after a live miss


class ClickBox:
    """Holds the latest mouse click. The callback writes it, the main loop reads it."""

    def __init__(self) -> None:
        self._point: tuple[int, int] | None = None

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        # Only the left-button press counts; ignore moves and releases.
        if event == cv2.EVENT_LBUTTONDOWN:
            self._point = (x, y)

    def take(self) -> tuple[int, int] | None:
        """Return the click once, then forget it."""
        point, self._point = self._point, None
        return point


@dataclass(frozen=True)
class Selection:
    """Which track ID is the target. None = nobody chosen yet."""

    target_id: int | None = None


def pick_track(tracks: list[tracker.Track], x: float, y: float) -> int | None:
    """Return the ID of the box containing point (x, y), or None if no box does.

    If boxes overlap at the point, the one whose center is closest wins.
    """
    best_id: int | None = None
    best_dist = float("inf")
    for t in tracks:
        if not (t.x1 <= x <= t.x2 and t.y1 <= y <= t.y2):
            continue
        center_x = (t.x1 + t.x2) / 2
        center_y = (t.y1 + t.y2) / 2
        dist = (x - center_x) ** 2 + (y - center_y) ** 2
        if dist < best_dist:
            best_id, best_dist = t.track_id, dist
    return best_id


def draw_with_target(
    frame: np.ndarray, tracks: list[tracker.Track], target_id: int | None
) -> None:
    """Draw non-targets in their ID colors, then the target in green on top."""
    others = [t for t in tracks if t.track_id != target_id]
    tracker.draw_tracks(frame, others)
    for t in tracks:
        if t.track_id == target_id:
            cv2.rectangle(
                frame, (int(t.x1), int(t.y1)), (int(t.x2), int(t.y2)),
                GREEN, tracker.BOX_THICKNESS + 1,
            )
            cv2.putText(
                frame, f"TARGET (ID {t.track_id})", (int(t.x1), max(int(t.y1) - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2,
            )


def put_banner(frame: np.ndarray, text: str) -> None:
    cv2.putText(frame, text, (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BANNER_COLOR, 2)


def pick_on_frozen_frame(
    frozen: np.ndarray, tracks: list[tracker.Track], clicks: ClickBox
) -> int | None | str:
    """Show the frozen frame until a click or a key. Returns:
    an ID (picked), None (clicked empty space or pressed a key: stay un-picked),
    or "quit" (q pressed)."""
    base = frozen.copy()
    tracker.draw_tracks(base, tracks)
    banner = "FROZEN - click a face (any key = cancel)"
    clicks.take()  # drop any click made before freezing
    while True:
        # Rebuild the picture each pass so the banner can change after a miss.
        view = base.copy()
        put_banner(view, banner)
        cv2.imshow(capture.WINDOW_NAME, view)
        key = cv2.waitKey(30) & 0xFF
        if key == capture.QUIT_KEY:
            return "quit"
        if key != 0xFF:  # any other key cancels
            return None
        point = clicks.take()
        if point is not None:
            chosen = pick_track(tracks, *point)
            if chosen is None:
                print(f"click at {point} hit no box - try again")
                banner = "NO FACE THERE - click inside a box (any key = cancel)"
                continue
            print(f"target = ID {chosen}")
            return chosen


def run(source: capture.Source, config: dict) -> None:
    detector = proposer.build_proposer(config)
    track_engine = tracker.build_tracker(config)
    cap = capture.open_capture(source)
    delay_ms = capture.playback_delay_ms(cap, isinstance(source, str))
    clicks = ClickBox()
    cv2.namedWindow(capture.WINDOW_NAME)
    cv2.setMouseCallback(capture.WINDOW_NAME, clicks.on_mouse)
    selection = Selection()
    miss_frames_left = 0  # how many more frames to show the "no face there" banner
    fps = 0.0
    last_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No more frames - stopping." if isinstance(source, str)
                      else "Camera read failed - is another app using it?")
                break

            tracks = track_engine.update(detector.detect(frame), frame)
            fps, last_time = capture.update_fps(fps, last_time)
            display = frame.copy()
            draw_with_target(display, tracks, selection.target_id)
            capture.draw_fps(display, fps)
            # Live click: judge it against THIS frame's boxes (no freeze needed).
            point = clicks.take()
            if point is not None:
                chosen = pick_track(tracks, *point)
                if chosen is None:
                    print(f"live click at {point} hit no box")
                    miss_frames_left = MISS_BANNER_FRAMES
                else:
                    print(f"target = ID {chosen} (live click)")
                    selection = Selection(chosen)
            visible = any(t.track_id == selection.target_id for t in tracks)
            status = ("no target - click a face, or SPACE to freeze"
                      if selection.target_id is None
                      else f"target ID {selection.target_id}: "
                           f"{'visible' if visible else 'NOT visible'}")
            if miss_frames_left > 0:
                status = "NO FACE THERE - click inside a box"
                miss_frames_left -= 1
            put_banner(display, status)
            cv2.imshow(capture.WINDOW_NAME, display)

            key = cv2.waitKey(delay_ms) & 0xFF
            if key == capture.QUIT_KEY:
                break
            if key == CLEAR_KEY:
                selection = Selection()
            elif key == SPACE_KEY:
                result = pick_on_frozen_frame(frame, tracks, clicks)
                if result == "quit":
                    break
                if isinstance(result, int):
                    selection = Selection(result)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Click a face to make it the target.")
    parser.add_argument("--source", default=None,
                        help="webcam index or video path (default: config.yaml)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(capture.load_source(args.source), proposer.load_config())
