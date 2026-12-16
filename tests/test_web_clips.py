"""HUD round 1: clip preview pictures + clip info for the source list (web_clips.py)."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import web_clips


def make_video(path: Path, frames: int = 20, fps: int = 10, size=(64, 48)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), (i * 10) % 256, np.uint8))
    writer.release()
    return path


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    clips, ups = tmp_path / "clips", tmp_path / "ups"
    clips.mkdir()
    ups.mkdir()
    make_video(clips / "a.mp4")
    make_video(ups / "mine.mp4", frames=30)
    (clips / "broken.mp4").write_bytes(b"not a video")
    return clips, ups


def make_client(clips: Path, ups: Path) -> TestClient:
    app = FastAPI()
    app.include_router(web_clips.make_router(clips, ups))
    return TestClient(app)


def test_info_gives_length_and_size(folders):
    info = web_clips.clip_info(folders[0] / "a.mp4")
    assert info == {"seconds": 2.0, "width": 64, "height": 48}


def test_info_of_a_broken_file_is_none(folders):
    assert web_clips.clip_info(folders[0] / "broken.mp4") is None


def test_thumbnail_is_a_small_jpeg(folders):
    data = web_clips.thumbnail(folders[0] / "a.mp4")
    assert data is not None and data[:2] == b"\xff\xd8"  # JPEG start
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape[1] == web_clips.THUMB_WIDTH


def test_thumbnail_is_cached_until_the_file_changes(folders, monkeypatch):
    path = folders[0] / "a.mp4"
    first = web_clips.thumbnail(path)
    monkeypatch.setattr(web_clips.cv2, "VideoCapture", lambda *_: pytest.fail("not cached"))
    assert web_clips.thumbnail(path) == first


def test_routes_for_a_clip_and_an_upload(folders):
    client = make_client(*folders)
    assert client.get("/drone/clip-info", params={"source": "a.mp4"}).json()["seconds"] == 2.0
    assert client.get("/drone/clip-info", params={"source": "upload:mine.mp4"}).json()["seconds"] == 3.0
    r = client.get("/drone/thumb", params={"source": "upload:mine.mp4"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


@pytest.mark.parametrize("source", ["../clips/a.mp4", "/etc/passwd", "camera:0", "nope.mp4",
                                    "upload:../clips/a.mp4"])
def test_routes_refuse_anything_not_in_the_lists(folders, source):
    client = make_client(*folders)
    assert client.get("/drone/thumb", params={"source": source}).status_code == 404
    assert client.get("/drone/clip-info", params={"source": source}).status_code == 404


def test_routes_for_an_unreadable_listed_clip_are_404(folders):
    client = make_client(*folders)
    assert client.get("/drone/thumb", params={"source": "broken.mp4"}).status_code == 404
