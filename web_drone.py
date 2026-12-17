"""web_drone.py - W2a: the drone tracker behind the web page.

WHAT IT DOES
    DroneSession runs ONE drone video loop at a time in a worker thread (same idea as
    drone_live.run_live, but the "window" is the browser). The browser:
      GET  /drone/clips   which test videos (and uploaded videos) it may pick
      POST /drone/start   {"source": "multi-drones.mp4"}, {"source": "camera:0"}
                          or {"source": "upload:<name>"} (a video dropped on the page)
      GET  /drone/stream  the drawn pictures as MJPEG (an <img> tag shows it live)
      POST /drone/click   {"x": 0.5, "y": 0.5} = where on the picture, as fractions
      POST /drone/pause   toggles pause;  POST /drone/stop;  GET /drone/state
      GET  /drone/files/<name>  a file of the LAST finished run (only RESULT_FILES)
      POST /drone/open-folder   show that run's folder in Finder
      GET  /drone/report/data   that run explained (web_report.py), for the report page

WHY FRACTIONS FOR CLICKS
    The browser shows the picture at any size. 0..1 fractions times the real frame
    size give frame pixels, so a click lands on the same spot whatever the page size.

WHAT TO CHECK IF IT BREAKS
    - Picture never appears: GET /drone/state -> "error" holds the worker's crash.
    - 409 on click/pause: nothing is running (press Start first).
    - Click lands beside the drone: the <img> must not be cropped (object-fit: contain
      adds bars; the page must send fractions of the PICTURE, not of the box).
"""

import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

import drone_window
import web_report

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
CAMERAS = {"camera:0": 0}  # only the built-in webcam
UPLOAD_PREFIX = "upload:"  # sources from the uploads folder (web_upload.py)
JPEG_QUALITY = 80
STREAM_WAIT_S = 0.5   # how long the stream waits for a new picture before re-checking
STOP_WAIT_S = 10.0    # how long Stop waits for the worker to save its video + CSVs
BOUNDARY = "frame"
SPEED_PICTURES = 30   # the page's speed = pictures that reached it, over the last 30
MAX_EVENTS = 50       # the live Events panel keeps the newest 50
# the only files the page may open, and only from the last run's folder
RESULT_FILES = ("tracked.mp4", "tracked-crosshair.mp4", "frames.csv", "boxes.csv", "clicks.csv")

Source = int | Path


class Options(BaseModel):
    """The page's switches, fixed for one run (defaults = the mockup)."""

    model_config = ConfigDict(frozen=True, extra="forbid")  # unknown switch -> 422

    trail: bool = True
    crosshair: bool = False
    magnifier: bool = True
    show_ids: bool = False
    realtime: bool = False  # video files: skip pages to play at true speed (demo only)
    model: Literal["final", "stage1", "base"] = "final"  # base = untrained COCO YOLO


Worker = Callable[[Source, drone_window.LiveLink, Options], Any]


class WebLink(drone_window.LiveLink):
    """LiveLink for a browser: the newest picture IS the one on screen.

    Every published picture is kept (not taken away), so several readers can stream it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.picture: np.ndarray | None = None
        self.count = 0  # how many pictures were published (the stream waits for a new one)
        self.events: list[dict[str, Any]] = []
        self._times: deque[float] = deque(maxlen=SPEED_PICTURES)
        self._feed: web_report.EventFeed | None = None

    def publish(self, picture: object, info: object | None = None,
                status: dict | None = None) -> None:
        with self._changed:
            self.picture = picture  # type: ignore[assignment]
            self._on_screen = info  # a click is judged on this picture's boxes
            self.status = status
            self.count += 1
            self._times.append(time.monotonic())
            if status is not None:
                self._add_events(status)
            self._changed.notify_all()

    def _add_events(self, status: dict) -> None:
        if self._feed is None:
            self._feed = web_report.EventFeed(float(status.get("video_fps", 30.0)))
        target = status.get("target_id")
        row = {"frame": str(status["page"]), "state": status["state"],
               "target_id": "" if target is None else str(target)}
        self.events = (self.events + self._feed.add(row))[-MAX_EVENTS:]

    def live(self) -> dict[str, Any] | None:
        """The newest status plus the real speed pictures reach the page at."""
        with self._changed:
            if self.status is None:
                return None
            return {**self.status, "loop_fps": round(loop_fps(list(self._times)), 1)}

    def wait_for_picture(self, after: int, seconds: float) -> tuple[np.ndarray | None, int]:
        with self._changed:
            self._changed.wait_for(lambda: self.count > after, timeout=seconds)
            return self.picture, self.count


def loop_fps(times: list[float]) -> float:
    """Pictures per second from their arrival times (0 = not enough to measure)."""
    if len(times) < 2 or times[-1] <= times[0]:
        return 0.0
    return (len(times) - 1) / (times[-1] - times[0])


class DroneSession:
    """One run at a time: start, click, pause, stop, and what the page shows as state."""

    def __init__(self, worker: Worker, link_type: type[WebLink] = WebLink) -> None:
        self._worker = worker
        self._link_type = link_type  # the face page keeps its own events (web_face.FaceLink)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.link: WebLink | None = None
        self.source: str | None = None
        self.error: str | None = None
        self.options = Options()
        self.last_folder: Path | None = None  # results folder of the last finished run
        self.last_video: str | None = None    # the video THIS run wrote (not an older one)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def stopping(self) -> bool:
        """Stop was pressed but the worker has not ended yet (e.g. still loading YOLO)."""
        link = self.link
        return self.is_running and link is not None and link.stopped

    @property
    def frame_size(self) -> tuple[int, int] | None:
        """(width, height) of the newest picture, or None before the first one."""
        picture = None if self.link is None else self.link.picture
        return None if picture is None else (picture.shape[1], picture.shape[0])

    def start(self, label: str, source: Source, options: Options | None = None) -> None:
        with self._lock:
            if self.is_running:
                raise RuntimeError("already running")
            link = self._link_type()
            self.link, self.source, self.error = link, label, None
            self.options = options or Options()
            self.last_folder = None  # the new run will write (over) its own files
            self._thread = threading.Thread(target=self._run,
                                            args=(source, link, self.options),
                                            name="web-worker", daemon=True)
            self._thread.start()

    def _run(self, source: Source, link: WebLink, options: Options) -> None:
        # BaseException: drone_live raises SystemExit for "cannot open video"
        try:
            result = self._worker(source, link, options)
            if isinstance(result, Path):
                self.last_folder, self.last_video = result.parent, result.name
        except BaseException as error:  # noqa: BLE001 - shown on the page via /drone/state
            self.error = str(error) or type(error).__name__
            if link.output is not None:  # crashed after saving: keep its files reachable
                self.last_folder, self.last_video = link.output.parent, link.output.name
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

    def result_file(self, name: str) -> Path | None:
        """A result file of the last run, or None (unknown name, missing, or still running)."""
        if self.last_folder is None or name not in RESULT_FILES:
            return None
        if name.endswith(".mp4") and name != self.last_video:
            return None  # e.g. tracked-crosshair.mp4 left over from an earlier run
        path = self.last_folder / name
        return path if path.is_file() else None

    def last_run(self) -> dict[str, Any] | None:
        if self.last_folder is None or self.is_running:
            return None
        files = [n for n in RESULT_FILES if self.result_file(n) is not None]
        return {"folder": str(self.last_folder), "files": files}

    def state(self) -> dict[str, Any]:
        link = self.link
        return {
            "running": self.is_running,
            "stopping": self.stopping,
            "source": self.source,
            "paused": bool(link and link.paused),
            "error": self.error,
            "frame_size": self.frame_size,
            "options": self.options.model_dump(),
            "last_run": self.last_run(),
            "live": None if link is None else link.live(),
            "events": [] if link is None else list(link.events),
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


def resolve_source(name: str, clips_dir: Path, uploads_dir: Path | None = None) -> Source | None:
    """camera:0, a clip name, or upload:<name> (only names from the lists, never a path)."""
    if name in CAMERAS:
        return CAMERAS[name]
    if name.startswith(UPLOAD_PREFIX):
        upload = name.removeprefix(UPLOAD_PREFIX)
        if uploads_dir is None or upload not in list_clips(uploads_dir):
            return None
        return uploads_dir / upload
    return clips_dir / name if name in list_clips(clips_dir) else None


def refuse_if_busy(busy: Callable[[], str | None] | None) -> None:
    """409 while the other tracker runs: one camera, and both are heavy."""
    reason = None if busy is None else busy()
    if reason:
        raise HTTPException(409, f"{reason} - press Stop there first")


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


def stream_response(link: WebLink, running: Callable[[], bool]) -> StreamingResponse:
    return StreamingResponse(mjpeg(link, running),
                             media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}")


def make_router(session: DroneSession, clips_dir: Path,
                opener: Callable[[Path], Any] | None = None,
                uploads_dir: Path | None = None,
                busy: Callable[[], str | None] | None = None) -> APIRouter:
    """opener: shows a folder to the user (Finder on a Mac); None = not available.
    uploads_dir: videos dropped on the page (web_upload.py); None = no uploads.
    busy: why Start must wait (e.g. the face tracker has the camera); None = free."""
    router = APIRouter(prefix="/drone")

    def running_link() -> WebLink:
        if not session.is_running or session.link is None:
            raise HTTPException(409, "nothing is running - press Start first")
        return session.link

    @router.get("/clips")
    def clips() -> dict[str, list[str]]:
        uploads = list_clips(uploads_dir) if uploads_dir is not None else []
        return {"clips": list_clips(clips_dir), "uploads": uploads}

    @router.post("/start")
    def start(body: StartBody) -> dict[str, str]:
        source = resolve_source(body.source, clips_dir, uploads_dir)
        if source is None:
            raise HTTPException(404, f"unknown source {body.source!r}")
        refuse_if_busy(busy)
        try:
            session.start(body.source, source, body.options)
        except RuntimeError as error:
            if session.stopping:
                raise HTTPException(409, "still stopping the last run - try again in a moment") from error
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
        return {"stopped": not session.is_running}  # False = still saving or loading

    @router.get("/state")
    def state() -> dict[str, Any]:
        return session.state()

    @router.get("/files/{name}")
    def result_file(name: str) -> FileResponse:
        path = session.result_file(name)
        if path is None:
            raise HTTPException(404, "no such file in the last run")
        return FileResponse(path)

    @router.get("/report/data")
    def report_data() -> dict[str, Any]:
        last = session.last_run()
        try:
            report = None if last is None or session.last_video is None else web_report.build(
                Path(last["folder"]), session.last_video)
        except web_report.ReportError as error:
            raise HTTPException(422, str(error)) from error
        if report is None:
            raise HTTPException(404, "no finished run with a frames.csv yet")
        return {**report, "source": session.source}

    @router.post("/open-folder")
    def open_folder() -> dict[str, str]:
        last = session.last_run()
        if last is None:
            raise HTTPException(409, "no finished run yet")
        if opener is None:
            raise HTTPException(501, "opening folders is not available here")
        try:
            opener(Path(last["folder"]))
        except (OSError, subprocess.CalledProcessError) as error:
            raise HTTPException(500, f"could not open the folder: {error}") from error
        return {"opened": last["folder"]}

    @router.get("/stream")
    def stream() -> StreamingResponse:
        link = session.link
        if link is None:
            raise HTTPException(409, "nothing has been started")
        return stream_response(link, lambda: session.is_running)

    return router
