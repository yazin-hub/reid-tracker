"""W4: the Results page data (web_results.py) and its routes."""
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import web_results

GOOD = {
    "detector": {"note": "test set used once",
                 "tiles": [{"label": "DUT test AP50", "before": "0.18", "after": "0.97",
                            "note": "untrained -> final"}]},
    "tracking": {"verdict": "Right drone in 96.4% of drone frames.",
                 "tiles": [{"label": "right", "before": "", "after": "96.4%", "note": ""}],
                 "clips": [{"name": "video02", "drone_frames": 83, "right": 0.976,
                            "missed": 0.024}]},
    "videos": [{"file": "05-camera-jump.mp4", "title": "Camera jump",
                "problem": "jumps", "result": "27% -> 78%"}],
    "limitations": [{"title": "Bird", "detail": "taken for 0.4 s"}],
}


def write(folder: Path, data: object) -> Path:
    path = folder / "web-results.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def videos(tmp_path: Path) -> Path:
    folder = tmp_path / "videos"
    folder.mkdir()
    (folder / "05-camera-jump.mp4").write_bytes(b"fake mp4")
    (folder / "secret.mp4").write_bytes(b"not listed")
    return folder


def make_client(results_file: Path, videos_dir: Path) -> TestClient:
    app = FastAPI()
    app.include_router(web_results.make_router(results_file, videos_dir))
    return TestClient(app)


# --- load ------------------------------------------------------------------

def test_load_reads_a_good_file(tmp_path):
    results = web_results.load(write(tmp_path, GOOD))
    assert results.tracking.clips[0].name == "video02"
    assert results.videos[0].file == "05-camera-jump.mp4"


def test_load_missing_file_says_where_it_looked(tmp_path):
    with pytest.raises(web_results.ResultsError, match="web-results.json"):
        web_results.load(tmp_path / "web-results.json")


def test_load_broken_json_is_a_clear_error(tmp_path):
    path = tmp_path / "web-results.json"
    path.write_text("{ not json")
    with pytest.raises(web_results.ResultsError, match="not valid JSON"):
        web_results.load(path)


def test_load_wrong_shape_is_a_clear_error(tmp_path):
    bad = {**GOOD, "tracking": {"verdict": "x", "tiles": [], "clips": [{"name": "v"}]}}
    with pytest.raises(web_results.ResultsError, match="drone_frames"):
        web_results.load(write(tmp_path, bad))


def test_shares_must_be_between_0_and_1(tmp_path):
    clip = {"name": "v", "drone_frames": 10, "right": 96.4, "missed": 0.0}
    bad = {**GOOD, "tracking": {**GOOD["tracking"], "clips": [clip]}}
    with pytest.raises(web_results.ResultsError):
        web_results.load(write(tmp_path, bad))


@pytest.mark.parametrize("name", ["../x.mp4", "a/b.mp4", "notes.md", ".mp4"])
def test_video_names_must_be_plain_mp4_names(tmp_path, name):
    bad = {**GOOD, "videos": [{**GOOD["videos"][0], "file": name}]}
    with pytest.raises(web_results.ResultsError):
        web_results.load(write(tmp_path, bad))


# --- videos ------------------------------------------------------------------

def test_video_path_only_for_listed_existing_files(tmp_path, videos):
    results = web_results.load(write(tmp_path, GOOD))
    assert web_results.video_path(results, videos, "05-camera-jump.mp4") == (
        videos / "05-camera-jump.mp4")
    assert web_results.video_path(results, videos, "secret.mp4") is None  # not listed
    assert web_results.video_path(results, videos, "../videos/05-camera-jump.mp4") is None


def test_video_path_listed_but_missing_on_disk(tmp_path):
    results = web_results.load(write(tmp_path, GOOD))
    assert web_results.video_path(results, tmp_path / "nope", "05-camera-jump.mp4") is None


# --- routes ------------------------------------------------------------------

def test_data_route_adds_whether_each_video_is_there(tmp_path, videos):
    client = make_client(write(tmp_path, GOOD), videos)
    data = client.get("/drone/results/data").json()
    assert data["tracking"]["verdict"].startswith("Right drone")
    assert data["videos"][0]["available"] is True


def test_data_route_without_file_is_404_with_reason(tmp_path, videos):
    client = make_client(tmp_path / "web-results.json", videos)
    r = client.get("/drone/results/data")
    assert r.status_code == 404
    assert "web-results.json" in r.json()["detail"]


def test_data_route_reads_the_file_again_each_time(tmp_path, videos):
    path = write(tmp_path, GOOD)
    client = make_client(path, videos)
    client.get("/drone/results/data")
    write(tmp_path, {**GOOD, "limitations": []})
    assert client.get("/drone/results/data").json()["limitations"] == []


def test_video_route_serves_a_listed_video(tmp_path, videos):
    client = make_client(write(tmp_path, GOOD), videos)
    r = client.get("/drone/results/video/05-camera-jump.mp4")
    assert r.status_code == 200
    assert r.content == b"fake mp4"


def test_video_route_supports_seeking(tmp_path, videos):
    client = make_client(write(tmp_path, GOOD), videos)
    r = client.get("/drone/results/video/05-camera-jump.mp4", headers={"Range": "bytes=0-3"})
    assert r.status_code == 206
    assert r.content == b"fake"


@pytest.mark.parametrize("name", ["secret.mp4", "..%2Fweb-results.json", "nope.mp4"])
def test_video_route_refuses_anything_else(tmp_path, videos, name):
    client = make_client(write(tmp_path, GOOD), videos)
    assert client.get(f"/drone/results/video/{name}").status_code == 404


def test_tiles_can_be_marked_for_the_home_page(tmp_path, videos):
    tile = {"label": "Right drone", "after": "96.4%", "home": True}
    data = {**GOOD, "tracking": {**GOOD["tracking"], "tiles": [tile]}}
    client = make_client(write(tmp_path, data), videos)
    out = client.get("/drone/results/data").json()
    assert out["tracking"]["tiles"][0]["home"] is True
    assert out["detector"]["tiles"][0]["home"] is False  # default: not on Home
