"""Web app: FastAPI pages for the drone tracker and the face tracker (preview).

Run:  .venv/bin/python web_app.py        then open http://127.0.0.1:8000
      (`uvicorn web_app:app` also works, but Ctrl+C then waits for open video streams)
Only for this Mac (127.0.0.1): it can open the camera and local videos.
"""
import argparse
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

import drone_live
import drone_window
import pipeline
import proposer
import web_clips
import web_drone
import web_face
import web_guard
import web_results
import web_upload

WEB_DIR = Path(__file__).parent / "web"
CLIPS_DIR = Path.home() / "Desktop/omokai/drone/own-test-clips"  # test videos, never in git
RESULTS_FILE = Path.home() / "Desktop/omokai/drone/final/web-results.json"  # results: never in git
UPLOADS_DIR = Path.home() / "Desktop/omokai/drone/uploads"  # dropped videos, outside the repo
HOST = "127.0.0.1"   # this Mac only (it can open the camera and local videos)
PORT = 8000
SHUTDOWN_S = 3       # Ctrl+C: open video streams get 3 s, then are closed so the run can save
DEMO_VIDEOS_DIR = Path.home() / "Desktop/omokai/drone-demo-fixes-one"  # before/after videos
DRONE_FINAL_DIR = Path.home() / "Desktop/omokai/drone/final"  # weights, never in git
# The model dropdown: "final" = the config's weights; the others show what training changed.
# Base = untrained COCO YOLO small, run class-agnostic (any box counts), like the baseline.
MODEL_WEIGHTS: dict[str, Path] = {
    "base": DRONE_FINAL_DIR / "0-baseline/weights/yolo26s.pt",
    "stage1": DRONE_FINAL_DIR / "1-stage1/weights/small-1280.pt",
}
FACE_CLIPS_DIR = Path(__file__).parent / "clips"  # face clips: git-ignored, never uploaded
FACE_DEMO_CLIPS = ("office.mp4", "two_people_mixkit.mp4")  # the only clips the face page shows


def run_drone(source: web_drone.Source, link: drone_window.LiveLink,
              options: web_drone.Options) -> Path:
    """The real worker: the whole drone system (drone_live.run) on one video or camera."""
    cfg = yaml.safe_load(drone_live.CONFIG_PATH.read_text())["track"]
    cfg = {**cfg, "magnifier": options.magnifier}
    switches: dict[str, bool | None] = {
        "show_ids": options.show_ids, "crosshair": options.crosshair,
        "show_trail": options.trail,
    }
    weights = MODEL_WEIGHTS.get(options.model)  # None = final (the config's weights)
    return drone_live.run(Path(str(source)), cfg, switches, None, weights=weights, link=link,
                          realtime=options.realtime)


def show_in_finder(folder: Path) -> None:
    """macOS `open`: shows the folder in Finder (a fixed command, no shell)."""
    subprocess.run(["open", str(folder)], check=True)  # a failure reaches the page


def run_face(source: web_drone.Source, link: drone_window.LiveLink,
             options: web_drone.Options) -> None:
    """The real face worker: pipeline.py (modules 1-8); the page clicks the target."""
    video = source if isinstance(source, int) else str(source)
    pipeline.run(video, proposer.load_config(), None, show=False, click=True, every=1,
                 link=link)


drone_session = web_drone.DroneSession(run_drone)
face_session = web_face.make_session(run_face)


def drone_busy() -> str | None:
    """For the face page: why it must wait (one camera; both trackers are heavy)."""
    return "the drone tracker is running" if drone_session.is_running else None


def face_busy() -> str | None:
    return "the face tracker is running" if face_session.is_running else None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    drone_session.stop()  # on server exit the worker saves its video + CSVs first
    face_session.stop()


app = FastAPI(title="Live Re-ID Tracker", lifespan=lifespan)
web_guard.install(app)  # only this Mac's own pages (Host + Origin checks)
app.include_router(web_drone.make_router(drone_session, CLIPS_DIR, opener=show_in_finder,
                                         uploads_dir=UPLOADS_DIR, busy=face_busy))
app.include_router(web_face.make_router(face_session, FACE_CLIPS_DIR, busy=drone_busy,
                                        shown=FACE_DEMO_CLIPS))
app.include_router(web_upload.make_router(UPLOADS_DIR))
app.include_router(web_clips.make_router(CLIPS_DIR, UPLOADS_DIR))
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")  # hud.css
app.include_router(web_results.make_router(RESULTS_FILE, DEMO_VIDEOS_DIR))


def page(name: str) -> str:
    return (WEB_DIR / name).read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return page("home.html")


@app.get("/drone", response_class=HTMLResponse)
def drone_page() -> str:
    return page("drone.html")


@app.get("/drone/report", response_class=HTMLResponse)
def drone_report_page() -> str:
    return page("report.html")


@app.get("/drone/results", response_class=HTMLResponse)
def drone_results_page() -> str:
    return page("results.html")


@app.get("/face", response_class=HTMLResponse)
def face_page() -> str:
    return page("face.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def main(argv: list[str] | None = None) -> None:
    """Start the server. Without the time limit, Ctrl+C waits for every open video stream
    (the stream lasts as long as the run), and a second Ctrl+C would lose the run's CSVs."""
    parser = argparse.ArgumentParser(description="Live tracker web app (this Mac only).")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    uvicorn.run(app, host=HOST, port=args.port, timeout_graceful_shutdown=SHUTDOWN_S)


if __name__ == "__main__":
    main()
