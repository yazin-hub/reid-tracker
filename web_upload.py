"""web_upload.py - W3: drag a video onto the Live page, then track it like a test clip.

WHAT IT DOES
    POST /drone/upload  (multipart form, field "file")
      1. tidy the name: a plain file name, letters/digits/._- only, video types only
      2. save it into a hidden ".incoming" folder (FastAPI stops anything over MAX_BYTES: 413)
      3. check OpenCV can really read a picture from it (a renamed .txt is refused: 415)
      4. move it into the uploads folder, never over an existing file (a.mp4 -> a-2.mp4)
    The answer {"name", "source": "upload:<name>"} is what /drone/start accepts.

WHERE THE FILES GO
    ~/Desktop/omokai/drone/uploads/ (set in web_app.py): outside the repo, so an upload
    can never end up in git. Uploaded videos are private test material, never published.

WHAT TO CHECK IF IT BREAKS
    - 413: the file is bigger than MAX_BYTES.
    - 415 "could not read": OpenCV cannot open the video (codec); convert it to H.264 mp4.
"""

import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import cv2
from fastapi import APIRouter, HTTPException, UploadFile

from web_drone import VIDEO_TYPES

MAX_BYTES = 500 * 1024 * 1024  # 500 MB: a few minutes of 1080p
MAX_NAME = 80                  # characters before the extension
INCOMING = ".incoming"         # half-finished uploads, never listed as clips
CHUNK = 1024 * 1024


def safe_name(original: str | None) -> str | None:
    """A plain, safe file name with a video extension, or None if it is not a video type."""
    base = re.split(r"[\\/]", original or "")[-1]
    stem, dot, ext = base.rpartition(".")
    if not dot or f".{ext.lower()}" not in VIDEO_TYPES:
        return None
    stem = re.sub(r"[^A-Za-z0-9.-]+", "_", stem).strip("._-")[:MAX_NAME] or "upload"
    return f"{stem}.{ext.lower()}"


def free_name(folder: Path, name: str) -> str:
    """name, or name-2, name-3 ... so an earlier upload is never overwritten."""
    stem, ext = name.rsplit(".", 1)
    candidate, n = name, 1
    while (folder / candidate).exists():
        n += 1
        candidate = f"{stem}-{n}.{ext}"
    return candidate


def readable_video(path: Path) -> bool:
    """True if OpenCV can open the file and read one picture."""
    capture = cv2.VideoCapture(str(path))
    try:
        ok, _ = capture.read()
        return bool(ok)
    finally:
        capture.release()


def save_upload(data: BinaryIO, original: str | None, folder: Path,
                can_read: Callable[[Path], bool] = readable_video) -> str:
    """Save one uploaded video into folder; returns its final name. HTTPException if refused."""
    name = safe_name(original)
    if name is None:
        raise HTTPException(415, f"only video files ({', '.join(sorted(VIDEO_TYPES))})")
    incoming = folder / INCOMING
    incoming.mkdir(parents=True, exist_ok=True)
    part = incoming / name
    try:
        with open(part, "wb") as out:
            shutil.copyfileobj(data, out, CHUNK)
        if not can_read(part):
            raise HTTPException(415, "could not read a picture from this file - is it a video?")
        final = free_name(folder, name)
        part.rename(folder / final)
        return final
    finally:
        part.unlink(missing_ok=True)  # refused or crashed: no half file left behind


def make_router(uploads_dir: Path, max_bytes: int = MAX_BYTES) -> APIRouter:
    router = APIRouter(prefix="/drone")

    @router.post("/upload", max_body_size=max_bytes)
    def upload(file: UploadFile) -> dict[str, str]:
        name = save_upload(file.file, file.filename, uploads_dir)
        return {"name": name, "source": f"upload:{name}"}

    return router
