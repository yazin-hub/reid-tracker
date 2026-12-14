"""drone_window.py - D6.6: the live window: watch, pause, and click a drone to follow it.

WHAT IT DOES
    Shows each drawn frame, remembers a left click and hands it back in FULL-FRAME pixels
    (the window shows a shrunk picture, the drone boxes are in video pixels).
    space = pause / play, q or Esc = quit. A click works while playing AND while paused:
    paused, the click lets exactly one frame through (so the red box moves at once) and the
    video stays paused.

INPUTS   drawn frames (BGR arrays), mouse and keyboard.
OUTPUTS  take_click() -> (x, y) or None; show() -> False when the user quits.

WHAT TO CHECK IF IT BREAKS
    - Click selects nothing: only CONFIRMED drones (the drawn ones) can be clicked.
    - Click lands beside the drone: the window was resized by hand or the scale is wrong;
      the window must be WINDOW_AUTOSIZE so click pixels = picture pixels.
    - Keys ignored: the video window must have keyboard focus (click it once).
"""

import cv2
import numpy as np

WINDOW_NAME = "drone tracker  (click = follow, space = pause, q = quit)"
MAX_WIDTH, MAX_HEIGHT = 1280, 800  # fits a laptop screen, also for tall phone videos
ESC = 27
CLICK_STILL_PX = 10  # press and release further apart than this = a drag, not a click


def show_scale(width: int, height: int) -> float:
    """How much to shrink a frame so it fits the screen (never enlarged)."""
    return min(1.0, MAX_WIDTH / width, MAX_HEIGHT / height)


def to_frame_xy(xy: tuple[int, int], scale: float) -> tuple[float, float]:
    """A point in the shrunk window -> the same point in the full video frame."""
    return (xy[0] / scale, xy[1] / scale)


def _close(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return abs(a[0] - b[0]) <= CLICK_STILL_PX and abs(a[1] - b[1]) <= CLICK_STILL_PX


def key_action(key: int) -> str:
    """What a waitKey() result means: "quit", "pause" or "none"."""
    if key in (ord("q"), ESC):
        return "quit"
    return "pause" if key == ord(" ") else "none"


class ClickHolder:
    """Keeps the newest click until the video loop takes it.

    A click = left button pressed, then released within CLICK_STILL_PX of the same spot.
    Why not just "button down": macOS OpenCV repeats "button down" while the mouse moves,
    which made the target jump with no real click (seen 2026-12-14, same pixel 9 frames).
    """

    def __init__(self) -> None:
        self._click: tuple[int, int] | None = None
        self._pressed_at: tuple[int, int] | None = None
        self.events = 0  # every mouse event handled (debug: is the window keeping up?)

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        self.events += 1
        if event == cv2.EVENT_LBUTTONDOWN and self._pressed_at is None:
            self._pressed_at = (x, y)  # repeated "down" reports keep the first spot
        elif event == cv2.EVENT_LBUTTONUP:
            start, self._pressed_at = self._pressed_at, None
            if start is not None and _close(start, (x, y)):
                self._click = start

    def pending(self) -> bool:
        return self._click is not None

    def take(self) -> tuple[int, int] | None:
        click, self._click = self._click, None
        return click


class LiveWindow:
    """The OpenCV window. show() and take_click() are all the video loop needs."""

    def __init__(self) -> None:
        self.clicks = ClickHolder()
        self.paused = False
        self._scale = 1.0
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, self.clicks.on_mouse)

    def show(self, frame: np.ndarray) -> bool:
        """Show one frame; wait while paused. False = the user wants to quit."""
        self._scale = show_scale(frame.shape[1], frame.shape[0])
        small = cv2.resize(frame, None, fx=self._scale, fy=self._scale,
                           interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW_NAME, small)
        while True:
            action = key_action(cv2.waitKey(30 if self.paused else 1) & 0xFF)
            if action == "quit":
                return False
            if action == "pause":
                self.paused = not self.paused
            if not self.paused or self.clicks.pending():
                return True

    def take_click(self) -> tuple[float, float] | None:
        click = self.clicks.take()
        return None if click is None else to_frame_xy(click, self._scale)

    def close(self) -> None:
        cv2.destroyAllWindows()
