"""web_drone.py - W2a: the drone tracker behind the web page.

WHAT IT DOES
    DroneSession runs ONE drone video loop at a time in a worker thread (same idea as
    drone_live.run_live, but the "window" is the browser). The browser:
      GET  /drone/clips   which test videos it may pick
      POST /drone/start   {"source": "multi-drones.mp4"} or {"source": "camera:0"}
      GET  /drone/stream  the drawn pictures as MJPEG (an <img> tag shows it live)
      POST /drone/click   {"x": 0.5, "y": 0.5} = where on the picture, as fractions
      POST /drone/pause   toggles pause;  POST /drone/stop;  GET /drone/state

WHY FRACTIONS FOR CLICKS
    The browser shows the picture at any size. 0..1 fractions times the real frame
    size give frame pixels, so a click lands on the same spot whatever the page size.

WHAT TO CHECK IF IT BREAKS
    - Picture never appears: GET /drone/state -> "error" holds the worker's crash.
    - 409 on click/pause: nothing is running (press Start first).
    - Click lands beside the drone: the <img> must not be cropped (object-fit: contain
      adds bars; the page must send fractions of the PICTURE, not of the box).
"""

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

import drone_window

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
CAMERAS = {"camera:0": 0}  # only the built-in webcam
JPEG_QUALITY = 80
STREAM_WAIT_S = 0.5   # how long the stream waits for a new picture before re-checking
STOP_WAIT_S = 10.0    # how long Stop waits for the worker to save its video + CSVs
BOUNDARY = "frame"

Source = int | Path


class Options(BaseModel):
    """The page's switches, fixed for one run (defaults = the mockup)."""

    model_config = ConfigDict(frozen=True, extra="forbid")  # unknown switch -> 422

    trail: bool = True
    crosshair: bool = False
    magnifier: bool = True
    show_ids: bool = False
    realtime: bool = False  # video files: skip pages to play at true speed (demo only)


Worker = Callable[[Source, drone_window.LiveLink, Options], Any]


class WebLink(drone_window.LiveLink):
    """LiveLink for a browser: the newest picture IS the one on screen.

    Every published picture is kept (not taken away), so several readers can stream it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.picture: np.ndarray | None = None
        self.count = 0  # how many pictures were published (the stream waits for a new one)

    def publish(self, picture: object, info: object | None = None) -> None:
        with self._changed:
            self.picture = picture  # type: ignore[assignment]
            self._on_screen = info  # a click is judged on this picture's boxes
            self.count += 1
            self._changed.notify_all()

    def wait_for_picture(self, after: int, seconds: float) -> tuple[np.ndarray | None, int]:
        with self._changed:
            self._changed.wait_for(lambda: self.count > after, timeout=seconds)
            return self.picture, self.count


class DroneSession:
    """One run at a time: start, click, pause, stop, and what the page shows as state."""

    def __init__(self, worker: Worker) -> None:
        self._worker = worker
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.link: WebLink | None = None
        self.source: str | None = None
        self.error: str | None = None
        self.options = Options()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def frame_size(self) -> tuple[int, int] | None:
        """(width, height) of the newest picture, or None before the first one."""
        picture = None if self.link is None else self.link.picture
        return None if picture is None else (picture.shape[1], picture.shape[0])

    def start(self, label: str, source: Source, options: Options | None = None) -> None:
        with self._lock:
            if self.is_running:
                raise RuntimeError("already running")
            link = WebLink()
            self.link, self.source, self.error = link, label, None
            self.options = options or Options()
            self._thread = threading.Thread(target=self._run,
                                            args=(source, link, self.options),
                                            name="web-drone-worker", daemon=True)
            self._thread.start()

    def _run(self, source: Source, link: WebLink, options: Options) -> None:
        # BaseException: drone_live raises SystemExit for "cannot open video"
        try:
            self._worker(source, link, options)
        except BaseException as error:  # noqa: BLE001 - shown on the page via /drone/state
            self.error = str(error) or type(error).__name__
        finally:
            with link._changed:
                link._changed.notify_all()  # wake the stream so it sees the end

    def stop(self) -> None:
        with self._lock:
            thread, link = self._thread, self.link
        if link is not None:
            link.stop()
        if thread is not None:
            thread.join(STOP_WAIT_S)

    def state(self) -> dict[str, Any]:
        link = self.link
        return {
            "running": self.is_running,
            "source": self.source,
            "paused": bool(link and link.paused),
            "error": self.error,
            "frame_size": self.frame_size,
            "options": self.options.model_dump(),
        }


class StartBody(BaseModel):
    source: str
    options: Options = Options()


class ClickBody(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


def list_clips(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in VIDEO_TYPES)


def resolve_source(name: str, clips_dir: Path) -> Source | None:
    """camera:0 or a clip name from the list (never a path: nothing outside the folder)."""
    if name in CAMERAS:
        return CAMERAS[name]
    return clips_dir / name if name in list_clips(clips_dir) else None


def mjpeg(link: WebLink, running: Callable[[], bool]) -> Iterator[bytes]:
    """Each new picture as one JPEG part; ends when the worker has ended."""
    seen = 0
    while True:
        picture, count = link.wait_for_picture(seen, STREAM_WAIT_S)
        if count > seen and picture is not None:
            seen = count
            ok, jpg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                yield (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                       f"Content-Length: {len(jpg)}\r\n\r\n").encode() + jpg.tobytes() + b"\r\n"
        elif not running():
            return


def make_router(session: DroneSession, clips_dir: Path) -> APIRouter:
    router = APIRouter(prefix="/drone")

    def running_link() -> WebLink:
        if not session.is_running or session.link is None:
            raise HTTPException(409, "nothing is running - press Start first")
        return session.link

    @router.get("/clips")
    def clips() -> dict[str, list[str]]:
        return {"clips": list_clips(clips_dir)}

    @router.post("/start")
    def start(body: StartBody) -> dict[str, str]:
        source = resolve_source(body.source, clips_dir)
        if source is None:
            raise HTTPException(404, f"unknown source {body.source!r}")
        try:
            session.start(body.source, source, body.options)
        except RuntimeError as error:
            raise HTTPException(409, "already running - press Stop first") from error
        return {"started": body.source}

    @router.post("/click")
    def click(body: ClickBody) -> dict[str, float]:
        link = running_link()
        size = session.frame_size
        if size is None:
            raise HTTPException(409, "no picture yet")
        x, y = body.x * size[0], body.y * size[1]
        link.add_click((x, y))
        return {"x": x, "y": y}

    @router.post("/pause")
    def pause() -> dict[str, bool]:
        link = running_link()
        link.toggle_pause()
        return {"paused": link.paused}

    @router.post("/stop")
    def stop() -> dict[str, bool]:
        session.stop()
        return {"stopped": True}

    @router.get("/state")
    def state() -> dict[str, Any]:
        return session.state()

    @router.get("/stream")
    def stream() -> StreamingResponse:
        link = session.link
        if link is None:
            raise HTTPException(409, "nothing has been started")
        return StreamingResponse(mjpeg(link, lambda: session.is_running),
                                 media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}")

    return router
