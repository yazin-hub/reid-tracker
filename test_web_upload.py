"""W3: drag-and-drop upload of a video (web_upload.py) + using it as a source."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import web_drone
import web_upload


def tiny_video(path: Path, frames: int = 3) -> bytes:
    """A real, readable 64x48 mp4 (OpenCV writes it), returned as bytes."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def video_bytes(tmp_path: Path) -> bytes:
    return tiny_video(tmp_path / "made.mp4")


@pytest.fixture
def uploads(tmp_path: Path) -> Path:
    return tmp_path / "uploads"  # not created yet: the upload makes it


def files(folder: Path) -> list[str]:
    """File names only (the empty hidden .incoming folder may stay)."""
    return sorted(p.name for p in folder.iterdir() if p.is_file()) if folder.exists() else []


def make_client(uploads_dir: Path, max_bytes: int = web_upload.MAX_BYTES) -> TestClient:
    app = FastAPI()
    app.include_router(web_upload.make_router(uploads_dir, max_bytes))
    return TestClient(app)


def send(client: TestClient, name: str, data: bytes):
    return client.post("/drone/upload", files={"file": (name, data, "video/mp4")})


# --- safe_name -----------------------------------------------------------------

@pytest.mark.parametrize("original, expected", [
    ("drone.mp4", "drone.mp4"),
    ("My Drone (1).MOV", "My_Drone_1.mov"),
    ("../../etc/evil.mp4", "evil.mp4"),
    ("C:\\Users\\x\\clip.mkv", "clip.mkv"),
    ("ünïcode.mp4", "n_code.mp4"),
    (".mp4", "upload.mp4"),
])
def test_safe_name_keeps_a_plain_file_name(original, expected):
    assert web_upload.safe_name(original) == expected


@pytest.mark.parametrize("original", ["notes.txt", "video.mp4.exe", "noext", "", None])
def test_safe_name_refuses_non_video_types(original):
    assert web_upload.safe_name(original) is None


def test_safe_name_shortens_very_long_names():
    name = web_upload.safe_name("a" * 300 + ".mp4")
    assert name is not None and len(name) <= web_upload.MAX_NAME + 4
    assert name.endswith(".mp4")


# --- upload route ---------------------------------------------------------------

def test_upload_saves_a_real_video_and_returns_its_source(uploads, video_bytes):
    r = send(make_client(uploads), "my clip.mp4", video_bytes)
    assert r.status_code == 200
    assert r.json() == {"name": "my_clip.mp4", "source": "upload:my_clip.mp4"}
    assert (uploads / "my_clip.mp4").read_bytes() == video_bytes


def test_same_name_twice_never_overwrites(uploads, video_bytes):
    client = make_client(uploads)
    send(client, "a.mp4", video_bytes)
    second = send(client, "a.mp4", video_bytes).json()
    assert second["name"] == "a-2.mp4"
    assert files(uploads) == ["a-2.mp4", "a.mp4"]


def test_wrong_file_type_is_refused(uploads):
    r = send(make_client(uploads), "notes.txt", b"hello")
    assert r.status_code == 415
    assert "video" in r.json()["detail"]
    assert files(uploads) == []


def test_fake_video_is_refused_and_not_kept(uploads):
    r = send(make_client(uploads), "fake.mp4", b"this is not a video at all")
    assert r.status_code == 415
    assert "could not read" in r.json()["detail"]
    assert files(uploads) == [] and files(uploads / ".incoming") == []  # no half file


def test_too_big_is_refused_and_not_kept(uploads, video_bytes):
    r = send(make_client(uploads, max_bytes=len(video_bytes) // 2), "big.mp4", video_bytes)
    assert r.status_code == 413
    assert files(uploads) == []


def test_upload_without_a_file_is_422(uploads):
    assert make_client(uploads).post("/drone/upload").status_code == 422


# --- uploads as a source on the Live page -------------------------------------------

def idle_worker(video, link, options):
    while not link.stopped:
        link.wait_for_click(0.05)


def make_drone_client(clips_dir: Path, uploads_dir: Path):
    session = web_drone.DroneSession(idle_worker)
    app = FastAPI()
    app.include_router(web_drone.make_router(session, clips_dir, uploads_dir=uploads_dir))
    return TestClient(app), session


def test_clips_also_lists_uploads(tmp_path):
    clips, ups = tmp_path / "clips", tmp_path / "ups"
    clips.mkdir()
    ups.mkdir()
    (clips / "a.mp4").write_bytes(b"x")
    (ups / "mine.mov").write_bytes(b"x")
    (ups / "half.mp4.part").write_bytes(b"x")
    client, _ = make_drone_client(clips, ups)
    assert client.get("/drone/clips").json() == {"clips": ["a.mp4"], "uploads": ["mine.mov"]}


def test_resolve_upload_source_stays_inside_the_uploads_folder(tmp_path):
    ups = tmp_path / "ups"
    ups.mkdir()
    (ups / "mine.mp4").write_bytes(b"x")
    (tmp_path / "outside.mp4").write_bytes(b"x")
    assert web_drone.resolve_source("upload:mine.mp4", tmp_path, ups) == ups / "mine.mp4"
    assert web_drone.resolve_source("upload:../outside.mp4", tmp_path, ups) is None
    assert web_drone.resolve_source("upload:nope.mp4", tmp_path, ups) is None
    assert web_drone.resolve_source("upload:mine.mp4", tmp_path, None) is None


def test_start_an_uploaded_clip(tmp_path):
    clips, ups = tmp_path / "clips", tmp_path / "ups"
    clips.mkdir()
    ups.mkdir()
    (ups / "mine.mp4").write_bytes(b"x")
    client, session = make_drone_client(clips, ups)
    try:
        r = client.post("/drone/start", json={"source": "upload:mine.mp4"})
        assert r.status_code == 200
        assert session.source == "upload:mine.mp4"
    finally:
        session.stop()


# --- review finding 4: same-name uploads at the same time ----------------------------

def test_two_same_name_uploads_at_once_both_survive(tmp_path, video_bytes):
    import io

    folder = tmp_path / "uploads"
    started_second = []

    def check_and_start_another(path):
        if not started_second:  # while upload 1 is half done, upload 2 of the same name runs
            started_second.append(web_upload.save_upload(io.BytesIO(video_bytes), "a.mp4", folder))
        return web_upload.readable_video(path)

    first = web_upload.save_upload(io.BytesIO(video_bytes), "a.mp4", folder,
                                   can_read=check_and_start_another)
    assert sorted([first, started_second[0]]) == ["a-2.mp4", "a.mp4"]
    assert (folder / "a.mp4").read_bytes() == video_bytes
    assert (folder / "a-2.mp4").read_bytes() == video_bytes
    assert files(folder / ".incoming") == []


def test_name_taken_at_the_last_moment_is_never_overwritten(tmp_path, video_bytes, monkeypatch):
    import io

    folder = tmp_path / "uploads"
    real_free_name = web_upload.free_name

    def free_then_someone_takes_it(where, name):
        chosen = real_free_name(where, name)
        if chosen == "a.mp4":
            (where / chosen).write_bytes(b"someone else's file")  # appears just before our move
        return chosen

    monkeypatch.setattr(web_upload, "free_name", free_then_someone_takes_it)
    name = web_upload.save_upload(io.BytesIO(video_bytes), "a.mp4", folder)
    assert name == "a-2.mp4"
    assert (folder / "a.mp4").read_bytes() == b"someone else's file"


def test_gives_up_clearly_when_no_free_name_can_be_found(tmp_path, video_bytes, monkeypatch):
    import io

    from fastapi import HTTPException

    folder = tmp_path / "uploads"
    folder.mkdir()
    (folder / "a.mp4").write_bytes(b"taken")
    monkeypatch.setattr(web_upload, "free_name", lambda where, name: "a.mp4")  # always taken
    with pytest.raises(HTTPException) as refused:
        web_upload.save_upload(io.BytesIO(video_bytes), "a.mp4", folder)
    assert refused.value.status_code == 409
    assert files(folder / ".incoming") == []
