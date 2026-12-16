"""drone_window.py - D6.6: the live window: watch, pause, and click a drone to follow it.

WHAT IT DOES
    Two threads. The worker (drone_live.run) detects, tracks and draws each frame and
    puts the picture in a LiveLink. The MAIN thread (run_window) shows the newest picture
    and handles every mouse and key event all the time, so a click is never stuck behind
    the detector. Clicks are passed back in FULL-FRAME pixels (the window is shrunk).
    space = pause / play, q or Esc = quit. A click works while playing AND while paused:
    paused, the click lets exactly one frame through and the video stays paused.

INPUTS   drawn frames (BGR arrays), mouse and keyboard.
OUTPUTS  LiveLink: take_click() -> (x, y) or None; wait_for_go() -> False when the user quits.

WHAT TO CHECK IF IT BREAKS
    - Click selects nothing: only CONFIRMED drones (the drawn ones) can be clicked.
    - Click lands beside the drone: the window was resized by hand or the scale is wrong;
      the window must be WINDOW_AUTOSIZE so click pixels = picture pixels.
    - Keys ignored: the video window must have keyboard focus (click it once).
    - Window frozen / not responding: the worker crashed; its error is printed after the
      window closes. OpenCV windows must stay on the main thread on macOS.
"""

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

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


class LiveLink:
    """The mailbox between the worker thread (detect + track + draw) and the window.

    Why two threads: OpenCV on macOS handles about ONE mouse event per waitKey call. With
    one thread, waitKey ran once per frame (~17x a second) while the mouse sends ~100
    events a second, so clicks queued up for seconds (measured 2026-12-14: max 1 mouse
    event per playing frame). Now the window loops all the time and the detector runs
    in the worker. Every method takes the lock: the two threads never change it at once.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()  # a lock that can also wake a waiting thread
        self._picture: object | None = None
        self._click: tuple[float, float] | None = None
        self._info: object | None = None     # belongs to the newest published picture
        self._on_screen: object | None = None  # ... to the picture the window shows
        self._clicked: object | None = None    # ... to the picture that was clicked
        self.paused = False
        self.stopped = False
        self.status: dict | None = None  # numbers for a web page (the OpenCV window ignores it)
        self.output: Path | None = None  # where the run saves tracked.mp4 + CSVs (set early)

    # worker side ----------------------------------------------------------------------
    def publish(self, picture: object, info: object | None = None,
                status: dict | None = None) -> None:
        """info: whatever the worker needs back if this picture is clicked (its boxes).
        status: the page's numbers for this picture (drone_live.live_status)."""
        with self._changed:
            self._picture, self._info, self.status = picture, info, status

    def clicked_on(self) -> Any:
        """The info of the picture that was on screen for the last click."""
        with self._changed:
            return self._clicked

    def take_click(self) -> tuple[float, float] | None:
        with self._changed:
            click, self._click = self._click, None
            return click

    def wait_for_go(self) -> bool:
        """Block while paused (a click lets one frame through). False = the user quit."""
        with self._changed:
            self._changed.wait_for(lambda: self.stopped or not self.paused
                                   or self._click is not None)
            return not self.stopped

    # window side ----------------------------------------------------------------------
    def newest(self) -> object | None:
        with self._changed:
            picture, self._picture = self._picture, None
            if picture is not None:
                self._on_screen = self._info
            return picture

    def add_click(self, click: tuple[float, float]) -> None:
        with self._changed:
            self._click, self._clicked = click, self._on_screen
            self._changed.notify_all()

    def toggle_pause(self) -> None:
        with self._changed:
            self.paused = not self.paused
            self._changed.notify_all()

    def stop(self) -> None:
        with self._changed:
            self.stopped = True
            self._changed.notify_all()


class LiveWindow:
    """The OpenCV window: shows pictures shrunk to the screen, gives clicks in frame pixels."""

    def __init__(self) -> None:
        self.clicks = ClickHolder()
        self._scale = 1.0
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, self.clicks.on_mouse)

    def display(self, frame: np.ndarray) -> None:
        self._scale = show_scale(frame.shape[1], frame.shape[0])
        small = cv2.resize(frame, None, fx=self._scale, fy=self._scale,
                           interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW_NAME, small)

    def take_click(self) -> tuple[float, float] | None:
        click = self.clicks.take()
        return None if click is None else to_frame_xy(click, self._scale)

    def close(self) -> None:
        cv2.destroyAllWindows()


def run_window(link: LiveLink, worker_alive: Callable[[], bool]) -> int:
    """MAIN thread: show the newest picture and handle every key and mouse event,
    until the worker ends or the user quits. Returns how many mouse events were handled."""
    window = LiveWindow()
    try:
        while worker_alive():
            picture = link.newest()
            if picture is not None:
                window.display(picture)  # type: ignore[arg-type]
            action = key_action(cv2.waitKey(1) & 0xFF)
            click = window.take_click()
            if click is not None:
                link.add_click(click)
            if action == "pause":
                link.toggle_pause()
            if action == "quit":
                link.stop()
                break
    finally:
        window.close()
    return window.clicks.events
