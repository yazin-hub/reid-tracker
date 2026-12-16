"""web_face.py - the face tracker (pipeline.py) behind the face page: PREVIEW.

WHAT IT DOES
    The same session + mailbox as the drone page (web_drone.DroneSession, WebLink), with
    the face loop (pipeline.run with `link=`) as the worker. The browser:
      GET  /face/clips    the face clips it may pick (clips/, not in git) + camera:0
      POST /face/start    {"source": "leave_return.mp4"} or {"source": "camera:0"}
      GET  /face/stream   the drawn pictures as MJPEG
      POST /face/click    {"x": 0.5, "y": 0.5} = fractions of the picture -> that face
      POST /face/pause    toggles;  POST /face/stop;  GET /face/state

WHY "PREVIEW"
    Tested on real video: one person leaving and coming back (leave_return). NOT tested
    yet: two people, crossing, look-alikes (own clips still to film). The page says so.

WHAT TO CHECK IF IT BREAKS
    - 409 on Start: the drone tracker is running (one camera; stop it first).
    - Picture never appears: GET /face/state -> "error" (e.g. a model file is missing).
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

import web_drone

FaceWorker = web_drone.Worker


class FaceLink(web_drone.WebLink):
    """Keeps only the face loop's own events (LOST, SEARCHING, RE-LOCKED, SUSPECT ...)."""

    def _add_events(self, status: dict) -> None:
        if not status.get("event"):
            return
        event = {"seconds": status["seconds"], "event": status["event"],
                 "target_id": status.get("target_id")}
        self.events = (self.events + [event])[-web_drone.MAX_EVENTS:]


def make_session(worker: FaceWorker) -> web_drone.DroneSession:
    return web_drone.DroneSession(worker, link_type=FaceLink)


def make_router(session: web_drone.DroneSession, clips_dir: Path,
                busy: Callable[[], str | None] | None = None,
                shown: tuple[str, ...] | None = None) -> APIRouter:
    """clips_dir: face clips (only names from it, never a path). busy: see web_drone.
    shown: only these clip names are listed and may start (None = every clip)."""
    router = APIRouter(prefix="/face")

    def listed() -> list[str]:
        names = web_drone.list_clips(clips_dir)
        return names if shown is None else [n for n in names if n in shown]

    def running_link() -> web_drone.WebLink:
        if not session.is_running or session.link is None:
            raise HTTPException(409, "nothing is running - press Start first")
        return session.link

    @router.get("/clips")
    def clips() -> dict[str, list[str]]:
        return {"clips": listed()}

    @router.post("/start")
    def start(body: web_drone.StartBody) -> dict[str, str]:
        if body.source.startswith(web_drone.UPLOAD_PREFIX):
            raise HTTPException(404, f"unknown source {body.source!r}")
        source = web_drone.resolve_source(body.source, clips_dir)
        if source is None or (isinstance(source, Path) and body.source not in listed()):
            raise HTTPException(404, f"unknown source {body.source!r}")
        web_drone.refuse_if_busy(busy)
        try:
            session.start(body.source, source)
        except RuntimeError as error:
            raise HTTPException(409, "already running - press Stop first") from error
        return {"started": body.source}

    @router.post("/click")
    def click(body: web_drone.ClickBody) -> dict[str, float]:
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
        return {"stopped": not session.is_running}

    @router.get("/state")
    def state() -> dict[str, Any]:
        return session.state()

    @router.get("/stream")
    def stream() -> Any:
        link = session.link
        if link is None:
            raise HTTPException(409, "nothing has been started")
        return web_drone.stream_response(link, lambda: session.is_running)

    return router
