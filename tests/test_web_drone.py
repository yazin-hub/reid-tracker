"""W2a: the drone session + its web routes (fake worker, no YOLO)."""
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import web_drone

FRAME = np.zeros((50, 100, 3), dtype=np.uint8)  # 100 wide, 50 high


def wait_until(check, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.01)
    return False


def idle_worker(video, link, options):
    """Publishes one picture, then waits until stopped (records any click it gets)."""
    idle_worker.options = options
    link.publish(FRAME, ("info",))
    while not link.stopped:
        click = link.take_click()
        if click is not None:
            idle_worker.clicks.append(click)
        time.sleep(0.005)


def short_worker(video, link, options):
    """Publishes 3 pictures and ends by itself."""
    for _ in range(3):
        link.publish(FRAME, ("info",))
        time.sleep(0.02)


def crashing_worker(video, link, options):
    raise RuntimeError("cannot open video")


@pytest.fixture
def clips_dir(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    (tmp_path / "b.mov").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("not a video")
    return tmp_path


def make_client(worker, clips_dir):
    idle_worker.clicks = []
    if hasattr(idle_worker, "options"):
        del idle_worker.options
    session = web_drone.DroneSession(worker)
    app = FastAPI()
    app.include_router(web_drone.make_router(session, clips_dir))
    return TestClient(app), session


@pytest.fixture
def idle(clips_dir):
    client, session = make_client(idle_worker, clips_dir)
    yield client, session
    session.stop()


def test_clips_lists_only_video_files(idle):
    client, _ = idle
    assert client.get("/drone/clips").json() == {"clips": ["a.mp4", "b.mov"], "uploads": []}


def test_start_unknown_clip_is_404(idle):
    client, session = idle
    assert client.post("/drone/start", json={"source": "nope.mp4"}).status_code == 404
    assert not session.is_running


def test_start_cannot_escape_the_clips_folder(idle):
    client, _ = idle
    r = client.post("/drone/start", json={"source": "../secret.mp4"})
    assert r.status_code == 404


def test_start_runs_the_worker_and_state_says_so(idle):
    client, session = idle
    assert client.post("/drone/start", json={"source": "a.mp4"}).status_code == 200
    assert wait_until(lambda: session.is_running)
    state = client.get("/drone/state").json()
    assert state["running"] is True
    assert state["source"] == "a.mp4"
    assert state["paused"] is False


def test_second_start_while_running_is_409(idle):
    client, _ = idle
    client.post("/drone/start", json={"source": "a.mp4"})
    assert client.post("/drone/start", json={"source": "b.mov"}).status_code == 409


def test_camera_zero_is_allowed_and_other_cameras_are_not(idle):
    client, _ = idle
    assert client.post("/drone/start", json={"source": "camera:0"}).status_code == 200
    client.post("/drone/stop")
    assert client.post("/drone/start", json={"source": "camera:7"}).status_code == 404


def test_click_scales_fractions_to_frame_pixels(idle):
    client, session = idle
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: session.frame_size is not None)
    r = client.post("/drone/click", json={"x": 0.5, "y": 0.5})
    assert r.status_code == 200
    assert wait_until(lambda: idle_worker.clicks)
    assert idle_worker.clicks[0] == (50.0, 25.0)


@pytest.mark.parametrize("body", [{"x": 1.5, "y": 0.5}, {"x": -0.1, "y": 0.5}, {"x": 0.5}])
def test_click_rejects_bad_numbers(idle, body):
    client, _ = idle
    client.post("/drone/start", json={"source": "a.mp4"})
    assert client.post("/drone/click", json=body).status_code == 422


def test_click_without_a_run_is_409(idle):
    client, _ = idle
    assert client.post("/drone/click", json={"x": 0.5, "y": 0.5}).status_code == 409


def test_pause_toggles_and_is_reported(idle):
    client, _ = idle
    client.post("/drone/start", json={"source": "a.mp4"})
    assert client.post("/drone/pause").json() == {"paused": True}
    assert client.get("/drone/state").json()["paused"] is True
    assert client.post("/drone/pause").json() == {"paused": False}


def test_pause_without_a_run_is_409(idle):
    client, _ = idle
    assert client.post("/drone/pause").status_code == 409


def test_stop_ends_the_worker(idle):
    client, session = idle
    client.post("/drone/start", json={"source": "a.mp4"})
    assert client.post("/drone/stop").status_code == 200
    assert not session.is_running


def test_can_start_again_after_stop(idle):
    client, _ = idle
    client.post("/drone/start", json={"source": "a.mp4"})
    client.post("/drone/stop")
    assert client.post("/drone/start", json={"source": "b.mov"}).status_code == 200


def test_worker_crash_is_reported_in_state(clips_dir):
    client, session = make_client(crashing_worker, clips_dir)
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    state = client.get("/drone/state").json()
    assert state["running"] is False
    assert "cannot open video" in state["error"]


def test_stream_sends_jpeg_pictures_then_ends_with_the_worker(clips_dir):
    client, _ = make_client(short_worker, clips_dir)
    client.post("/drone/start", json={"source": "a.mp4"})
    with client.stream("GET", "/drone/stream") as r:
        assert r.headers["content-type"].startswith("multipart/x-mixed-replace")
        body = b"".join(r.iter_bytes())
    assert b"--frame" in body
    assert b"\xff\xd8" in body  # JPEG start marker


def test_stream_without_a_run_is_409(idle):
    client, _ = idle
    assert client.get("/drone/stream").status_code == 409


def test_start_without_options_uses_the_mockup_defaults(idle):
    client, _ = idle
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: hasattr(idle_worker, "options"))
    assert idle_worker.options == web_drone.Options(
        trail=True, crosshair=False, magnifier=True, show_ids=False, realtime=False,
        model="final")


def test_start_passes_the_switches_to_the_worker(idle):
    client, _ = idle
    body = {"source": "a.mp4", "options": {"trail": False, "show_ids": True}}
    assert client.post("/drone/start", json=body).status_code == 200
    assert wait_until(lambda: hasattr(idle_worker, "options"))
    assert idle_worker.options.trail is False
    assert idle_worker.options.show_ids is True
    assert idle_worker.options.magnifier is True


def test_state_reports_the_options_of_the_run(idle):
    client, _ = idle
    client.post("/drone/start", json={"source": "a.mp4", "options": {"crosshair": True}})
    assert client.get("/drone/state").json()["options"]["crosshair"] is True


def test_start_rejects_unknown_switch(idle):
    client, _ = idle
    body = {"source": "a.mp4", "options": {"laser": True}}
    assert client.post("/drone/start", json=body).status_code == 422


# --- last run: its files can be opened from the page --------------------------


def make_run_client(tmp_path, clips_dir, opened):
    run_dir = tmp_path / "results" / "a"
    run_dir.mkdir(parents=True)
    (run_dir / "tracked.mp4").write_bytes(b"video")
    (run_dir / "frames.csv").write_text("frame,state\n0,SEARCHING\n")
    (run_dir / "secret.txt").write_text("not for the page")

    def finished_worker(video, link, options):
        link.publish(FRAME, ("info",))
        return run_dir / "tracked.mp4"

    session = web_drone.DroneSession(finished_worker)
    app = FastAPI()
    app.include_router(web_drone.make_router(session, clips_dir, opener=opened.append))
    return TestClient(app), session, run_dir


def test_last_run_lists_only_the_result_files_that_exist(tmp_path, clips_dir):
    client, session, run_dir = make_run_client(tmp_path, clips_dir, [])
    assert client.get("/drone/state").json()["last_run"] is None
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    last = client.get("/drone/state").json()["last_run"]
    assert last == {"folder": str(run_dir), "files": ["tracked.mp4", "frames.csv"]}


def test_result_file_can_be_opened(tmp_path, clips_dir):
    client, session, _ = make_run_client(tmp_path, clips_dir, [])
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    r = client.get("/drone/files/frames.csv")
    assert r.status_code == 200
    assert "SEARCHING" in r.text


@pytest.mark.parametrize("name", ["secret.txt", "boxes.csv", "..%2Fsecret.txt"])
def test_other_files_cannot_be_opened(tmp_path, clips_dir, name):
    client, session, _ = make_run_client(tmp_path, clips_dir, [])
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    assert client.get(f"/drone/files/{name}").status_code == 404


def test_files_before_any_run_is_404(idle):
    client, _ = idle
    assert client.get("/drone/files/frames.csv").status_code == 404


def test_show_in_finder_opens_the_run_folder(tmp_path, clips_dir):
    opened = []
    client, session, run_dir = make_run_client(tmp_path, clips_dir, opened)
    assert client.post("/drone/open-folder").status_code == 409  # no run yet
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    assert client.post("/drone/open-folder").status_code == 200
    assert opened == [run_dir]


def test_a_new_start_forgets_the_old_run(tmp_path, clips_dir):
    client, session, _ = make_run_client(tmp_path, clips_dir, [])
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    session._worker = idle_worker
    client.post("/drone/start", json={"source": "a.mp4"})
    assert client.get("/drone/state").json()["last_run"] is None
    session.stop()


def test_an_old_video_from_another_run_is_not_listed(tmp_path, clips_dir):
    client, session, run_dir = make_run_client(tmp_path, clips_dir, [])
    (run_dir / "tracked-crosshair.mp4").write_bytes(b"old run")
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    assert "tracked-crosshair.mp4" not in client.get("/drone/state").json()["last_run"]["files"]
    assert client.get("/drone/files/tracked-crosshair.mp4").status_code == 404


def test_report_data_of_the_last_run(tmp_path, clips_dir):
    client, session, _ = make_run_client(tmp_path, clips_dir, [])
    assert client.get("/drone/report/data").status_code == 404  # no run yet
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    data = client.get("/drone/report/data").json()
    assert data["summary"]["pages"] == 1
    assert data["source"] == "a.mp4"
    [event] = data["events"]             # one SEARCHING row
    assert "no drone" in event["text"].lower()


# --- live panels (W2c) --------------------------------------------------------------


def status(page, state, target=None):
    return {"page": page, "seconds": page / 10, "state": state, "target_id": target,
            "frames_lost": 0, "max_lost": 60, "drones": 1, "boxes": [], "trail": []}


def story_worker(video, link, options):
    """CONFIRMING -> LOCKED -> LOST, then waits (like a real run)."""
    for page, state, target in [(0, "CONFIRMING", None), (1, "LOCKED", 0), (2, "LOST", 0)]:
        link.publish(FRAME, ("info",), status(page, state, target))
        time.sleep(0.02)
    while not link.stopped:
        time.sleep(0.005)


def test_state_has_the_live_status_events_and_loop_speed(clips_dir):
    client, session = make_client(story_worker, clips_dir)
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: client.get("/drone/state").json()["live"]["page"] == 2)
    data = client.get("/drone/state").json()
    assert data["live"]["state"] == "LOST"
    assert data["live"]["loop_fps"] > 0
    texts = [e["text"] for e in data["events"]]
    assert "Locked on drone #0" in texts
    assert any("Lost the target" in t for t in texts)
    session.stop()


def test_a_new_start_clears_the_old_live_panels(clips_dir):
    client, session = make_client(story_worker, clips_dir)
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: client.get("/drone/state").json()["events"])
    client.post("/drone/stop")
    session._worker = idle_worker
    client.post("/drone/start", json={"source": "a.mp4"})
    data = client.get("/drone/state").json()
    assert data["events"] == []
    assert data["live"] is None
    session.stop()


def test_loop_fps_is_pictures_per_second_over_the_last_ones():
    assert web_drone.loop_fps([0.0, 0.1, 0.2, 0.3]) == pytest.approx(10.0)
    assert web_drone.loop_fps([5.0]) == 0.0


# --- review finding 2: Stop while the model is still loading -----------------------

def test_stop_tells_the_truth_when_the_worker_is_still_busy(clips_dir, monkeypatch):
    import threading

    loading = threading.Event()

    def deaf_worker(video, link, options):  # like YOLO loading: does not look at Stop
        loading.wait(5)

    monkeypatch.setattr(web_drone, "STOP_WAIT_S", 0.05)
    client, session = make_client(deaf_worker, clips_dir)
    try:
        client.post("/drone/start", json={"source": "a.mp4"})
        assert client.post("/drone/stop").json() == {"stopped": False}
        assert client.get("/drone/state").json()["stopping"] is True
        r = client.post("/drone/start", json={"source": "a.mp4"})
        assert r.status_code == 409
        assert "still stopping" in r.json()["detail"]
    finally:
        loading.set()
        session.stop()
    assert client.get("/drone/state").json()["stopping"] is False


def test_stop_says_stopped_when_it_really_stopped(idle):
    client, _ = idle
    client.post("/drone/start", json={"source": "a.mp4"})
    assert client.post("/drone/stop").json() == {"stopped": True}


# --- review finding 3: a crashed run keeps its files reachable --------------------

def test_crashed_run_still_offers_its_files_and_report(tmp_path, clips_dir):
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    def crash_after_saving(video, link, options):
        link.output = run_dir / "tracked.mp4"
        (run_dir / "frames.csv").write_text(
            "frame,state,target_id,boxes,confirmed,frames_lost\n0,LOCKED,1,1,1,0\n")
        raise RuntimeError("detector broke")

    client, session = make_client(crash_after_saving, clips_dir)
    client.post("/drone/start", json={"source": "a.mp4"})
    session.stop()
    state = client.get("/drone/state").json()
    assert state["error"] == "detector broke"
    assert state["last_run"]["folder"] == str(run_dir)
    assert "frames.csv" in state["last_run"]["files"]
    assert client.get("/drone/files/frames.csv").status_code == 200


def test_run_that_crashed_before_saving_offers_nothing(clips_dir):
    client, session = make_client(crashing_worker, clips_dir)
    client.post("/drone/start", json={"source": "a.mp4"})
    session.stop()
    assert client.get("/drone/state").json()["last_run"] is None


def test_report_of_a_broken_csv_is_422_with_a_reason(tmp_path, clips_dir):
    client, session, run_dir = make_run_client(tmp_path, clips_dir, [])
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    (run_dir / "frames.csv").write_text("frame,state,target_id\nzero,LOCKED,1\n")
    r = client.get("/drone/report/data")
    assert r.status_code == 422
    assert "frames.csv" in r.json()["detail"]


def test_show_in_finder_failure_is_reported(tmp_path, clips_dir):
    def broken_opener(folder):
        raise OSError("open: command not found")

    client, session, _ = make_run_client(tmp_path, clips_dir, [])
    session_router_app = FastAPI()
    session_router_app.include_router(
        web_drone.make_router(session, clips_dir, opener=broken_opener))
    broken = TestClient(session_router_app)
    client.post("/drone/start", json={"source": "a.mp4"})
    assert wait_until(lambda: not session.is_running)
    r = broken.post("/drone/open-folder")
    assert r.status_code == 500
    assert "could not open the folder" in r.json()["detail"]


def test_start_passes_the_model_choice(idle):
    client, _ = idle
    body = {"source": "a.mp4", "options": {"model": "base"}}
    assert client.post("/drone/start", json=body).status_code == 200
    assert wait_until(lambda: hasattr(idle_worker, "options"))
    assert idle_worker.options.model == "base"


def test_start_refuses_an_unknown_model(idle):
    client, _ = idle
    body = {"source": "a.mp4", "options": {"model": "../../etc/passwd"}}
    assert client.post("/drone/start", json=body).status_code == 422


def test_start_refuses_stage1_now_that_it_is_removed(idle):
    client, _ = idle
    body = {"source": "a.mp4", "options": {"model": "stage1"}}
    assert client.post("/drone/start", json=body).status_code == 422
