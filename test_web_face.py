"""Face preview page: the face session + its /face routes (fake worker, no models)."""
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import web_drone
import web_face

FRAME = np.zeros((50, 100, 3), dtype=np.uint8)  # 100 wide, 50 high


def wait_until(check, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.01)
    return False


def status(page, event="", state="TRACKING"):
    return {"page": page, "seconds": page / 30, "state": state, "target_id": 3,
            "event": event, "video_fps": 30.0}


def worker(source, link, options):
    """Publishes pictures with statuses (one event), then waits until stopped."""
    worker.source = source
    link.publish(FRAME, ([], 1.0), status(0))
    link.publish(FRAME, ([], 1.0), status(1, event="LOST", state="LOST"))
    while not link.stopped:
        click = link.take_click()
        if click is not None:
            worker.clicks.append(click)
        time.sleep(0.005)


@pytest.fixture
def clips_dir(tmp_path):
    (tmp_path / "leave_return.mp4").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("not a video")
    return tmp_path


def make_client(clips_dir, busy=None, shown=None):
    worker.clicks = []
    session = web_face.make_session(worker)
    app = FastAPI()
    app.include_router(web_face.make_router(session, clips_dir, busy=busy, shown=shown))
    return TestClient(app), session


@pytest.fixture
def face(clips_dir):
    client, session = make_client(clips_dir)
    yield client, session
    session.stop()


def test_clips_lists_camera_rule_and_only_videos(face):
    client, _ = face
    assert client.get("/face/clips").json() == {"clips": ["leave_return.mp4"]}


def test_start_a_clip_runs_the_worker_with_its_path(face, clips_dir):
    client, session = face
    assert client.post("/face/start", json={"source": "leave_return.mp4"}).status_code == 200
    assert wait_until(lambda: getattr(worker, "source", None) == clips_dir / "leave_return.mp4")
    assert session.is_running


def test_start_the_camera(face):
    client, _ = face
    assert client.post("/face/start", json={"source": "camera:0"}).status_code == 200
    assert wait_until(lambda: getattr(worker, "source", None) == 0)


@pytest.mark.parametrize("name", ["../secret.mp4", "notes.txt", "missing.mp4", "upload:x.mp4"])
def test_unknown_source_is_refused(face, name):
    client, _ = face
    assert client.post("/face/start", json={"source": name}).status_code == 404


def test_start_is_refused_while_the_drone_tracker_runs(clips_dir):
    client, session = make_client(clips_dir, busy=lambda: "the drone tracker is running")
    r = client.post("/face/start", json={"source": "leave_return.mp4"})
    assert r.status_code == 409 and "drone" in r.json()["detail"]
    assert not session.is_running


def test_state_shows_live_numbers_and_events(face):
    client, _ = face
    client.post("/face/start", json={"source": "leave_return.mp4"})
    assert wait_until(lambda: client.get("/face/state").json()["events"] != [])
    state = client.get("/face/state").json()
    assert state["running"] and state["source"] == "leave_return.mp4"
    assert state["live"]["state"] == "LOST"
    assert state["events"] == [{"seconds": 1 / 30, "event": "LOST", "target_id": 3}]


def test_click_becomes_frame_pixels(face):
    client, _ = face
    client.post("/face/start", json={"source": "leave_return.mp4"})
    assert wait_until(lambda: client.get("/face/state").json()["frame_size"] is not None)
    assert client.post("/face/click", json={"x": 0.5, "y": 0.5}).json() == {"x": 50.0, "y": 25.0}
    assert wait_until(lambda: worker.clicks == [(50.0, 25.0)])


def test_click_pause_need_a_running_tracker(face):
    client, _ = face
    assert client.post("/face/click", json={"x": 0.5, "y": 0.5}).status_code == 409
    assert client.post("/face/pause").status_code == 409


def test_pause_toggles_and_stop_ends(face):
    client, session = face
    client.post("/face/start", json={"source": "leave_return.mp4"})
    assert client.post("/face/pause").json() == {"paused": True}
    assert client.post("/face/stop").json() == {"stopped": True}
    assert not session.is_running


def test_face_link_keeps_only_real_events():
    link = web_face.FaceLink()
    link.publish(FRAME, None, status(0))
    link.publish(FRAME, None, status(1, event="SEARCHING", state="SEARCHING"))
    link.publish(FRAME, None, None)
    assert [e["event"] for e in link.events] == ["SEARCHING"]


def test_face_link_keeps_the_newest_events_only():
    link = web_face.FaceLink()
    for page in range(web_drone.MAX_EVENTS + 5):
        link.publish(FRAME, None, status(page, event="LOST"))
    assert len(link.events) == web_drone.MAX_EVENTS
    assert link.events[-1]["seconds"] == (web_drone.MAX_EVENTS + 4) / 30


def test_drone_start_is_refused_while_the_face_tracker_runs(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    session = web_drone.DroneSession(lambda s, link, o: None)
    app = FastAPI()
    app.include_router(web_drone.make_router(session, tmp_path,
                                             busy=lambda: "the face tracker is running"))
    r = TestClient(app).post("/drone/start", json={"source": "a.mp4"})
    assert r.status_code == 409 and "face" in r.json()["detail"]


def test_only_the_chosen_clips_are_listed_and_startable(clips_dir):
    (clips_dir / "office.mp4").write_bytes(b"x")
    (clips_dir / "two_people_mixkit.mp4").write_bytes(b"x")
    client, session = make_client(clips_dir, shown=("office.mp4", "two_people_mixkit.mp4", "gone.mp4"))
    assert client.get("/face/clips").json() == {"clips": ["office.mp4", "two_people_mixkit.mp4"]}
    assert client.post("/face/start", json={"source": "leave_return.mp4"}).status_code == 404
    assert client.post("/face/start", json={"source": "office.mp4"}).status_code == 200
    session.stop()
