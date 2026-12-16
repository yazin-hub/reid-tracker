"""web_results.py - W4: the Results page (what the drone system achieved, measured).

WHAT IT DOES
    Reads ONE file of numbers and words, web-results.json (outside git: results never go to
    GitHub), checks its shape, and serves it to web/results.html:
      GET /drone/results/data           the file, plus "available" per before/after video
      GET /drone/results/video/<name>   one before/after video (only names in the file)

WHY A FILE AND NOT NUMBERS IN THE CODE
    The numbers come from experiments (NOTES-HISTORY.md). Editing the file updates the
    page without code changes, and the file is read again on every request.

WHAT TO CHECK IF IT BREAKS
    - Page says "no results file": the 404 text says the exact path it looked for.
    - A video says "not on this computer": its file is missing in the videos folder.
"""

import json
import re
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

VIDEO_NAME = r"^[A-Za-z0-9][A-Za-z0-9_.-]*\.mp4$"  # a plain file name, never a path
Share = Annotated[float, Field(ge=0.0, le=1.0)]


class ResultsError(Exception):
    """The results file is missing or not in the expected shape."""


class Tile(BaseModel):
    label: str
    before: str = ""
    after: str
    note: str = ""
    home: bool = False  # also shown as a proof number on the Home page


class Detector(BaseModel):
    note: str = ""
    tiles: list[Tile]


class Clip(BaseModel):
    name: str
    drone_frames: int = Field(gt=0)
    right: Share
    missed: Share


class Tracking(BaseModel):
    verdict: str
    tiles: list[Tile]
    clips: list[Clip]


class Video(BaseModel):
    file: Annotated[str, Field(pattern=VIDEO_NAME)]
    title: str
    problem: str
    result: str


class Limitation(BaseModel):
    title: str
    detail: str


class Results(BaseModel):
    detector: Detector
    tracking: Tracking
    videos: list[Video]
    limitations: list[Limitation]


def load(path: Path) -> Results:
    """The checked results file, or ResultsError with a reason a person can act on."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ResultsError(f"no results file at {path}") from error
    try:
        return Results.model_validate(json.loads(text))
    except json.JSONDecodeError as error:
        raise ResultsError(f"{path.name} is not valid JSON: {error}") from error
    except ValidationError as error:
        raise ResultsError(f"{path.name} has the wrong shape: {error}") from error


def video_path(results: Results, folder: Path, name: str) -> Path | None:
    """The video's path if the results file lists it AND it exists, else None."""
    if not re.match(VIDEO_NAME, name) or name not in {v.file for v in results.videos}:
        return None
    path = folder / name
    return path if path.is_file() else None


def make_router(results_file: Path, videos_dir: Path) -> APIRouter:
    router = APIRouter(prefix="/drone/results")

    def current() -> Results:
        try:
            return load(results_file)
        except ResultsError as error:
            raise HTTPException(404, str(error)) from error

    @router.get("/data")
    def data() -> dict[str, Any]:
        results = current()
        out = results.model_dump()
        out["videos"] = [{**v.model_dump(),
                          "available": video_path(results, videos_dir, v.file) is not None}
                         for v in results.videos]
        return out

    @router.get("/video/{name}")
    def video(name: str) -> FileResponse:
        path = video_path(current(), videos_dir, name)
        if path is None:
            raise HTTPException(404, "no such before/after video")
        return FileResponse(path, media_type="video/mp4")

    return router
