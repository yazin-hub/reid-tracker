"""web_clips.py - a small preview picture + length for each video in the Live page's list.

WHAT IT DOES
    GET /drone/thumb?source=<name>      a 160 px wide JPEG from ~1 s into the clip
    GET /drone/clip-info?source=<name>  {"seconds", "width", "height"}
    <name> is exactly what /drone/clips lists ("a.mp4" or "upload:a.mp4"); it goes
    through web_drone.resolve_source, so nothing outside the two folders can be read.

WHY A CACHE
    Opening a 4K video takes ~0.1-0.3 s. Results are kept per (file, size, change time),
    so the list loads fast after the first time and a replaced file gets a new picture.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException, Response

import web_drone

THUMB_WIDTH = 160
THUMB_AT_S = 1.0     # picture from 1 s in (the first page is often black)
JPEG_QUALITY = 80


def _key(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=256)
def _info(key: tuple[str, int, int]) -> dict[str, Any] | None:
    capture = cv2.VideoCapture(key[0])
    try:
        fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not capture.isOpened() or fps <= 0 or frames <= 0:
            return None
        return {"seconds": round(frames / fps, 1), "width": int(width), "height": int(height)}
    finally:
        capture.release()


@lru_cache(maxsize=256)
def _thumb(key: tuple[str, int, int]) -> bytes | None:
    capture = cv2.VideoCapture(key[0])
    try:
        fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps > 0 and frames > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, min(int(fps * THUMB_AT_S), int(frames) - 1))
        ok, picture = capture.read()
    finally:
        capture.release()
    if not ok:
        return None
    height = max(1, round(picture.shape[0] * THUMB_WIDTH / picture.shape[1]))
    small = cv2.resize(picture, (THUMB_WIDTH, height), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return jpeg.tobytes() if ok else None


def clip_info(path: Path) -> dict[str, Any] | None:
    """Length and size of a video, or None if OpenCV cannot read it."""
    return _info(_key(path))


def thumbnail(path: Path) -> bytes | None:
    """A small JPEG preview of a video, or None if OpenCV cannot read it."""
    return _thumb(_key(path))


def make_router(clips_dir: Path, uploads_dir: Path | None) -> APIRouter:
    router = APIRouter(prefix="/drone")

    def video(source: str) -> Path:
        path = web_drone.resolve_source(source, clips_dir, uploads_dir)
        if not isinstance(path, Path):  # unknown name, or the camera (no file)
            raise HTTPException(404, "no such clip")
        return path

    @router.get("/clip-info")
    def info(source: str) -> dict[str, Any]:
        result = clip_info(video(source))
        if result is None:
            raise HTTPException(404, "cannot read this clip")
        return result

    @router.get("/thumb")
    def thumb(source: str) -> Response:
        data = thumbnail(video(source))
        if data is None:
            raise HTTPException(404, "cannot read this clip")
        return Response(data, media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=300"})

    return router
