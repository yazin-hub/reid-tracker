"""test_drone_live.py - D6.5 tests for drone_live.py (the video loop's helpers).

The loop itself (model + video) is checked by watching the output video.
These tests cover the parts that are pure logic: config -> settings, and
the detector's raw numbers -> Detection boxes.

Run:  .venv/bin/python -m pytest test_drone_live.py -q
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

import drone_live
import drone_window
import tracker

CONFIG = {
    "confirm_need": 3, "confirm_window": 5, "click_margin": 20,
    "base_radius": 30, "min_growth": 10, "max_radius": 200, "max_lost_frames": 60,
    "speed_window": 5, "speed_decay_frames": 10, "grace_frames": 3, "reacquired_show_frames": 30,
    "target_color": "#FF0000", "other_color": "#FFFF00",
    "target_thickness": 3, "other_thickness": 2, "trail_length": 30, "show_ids": False,
    "crosshair": False, "show_trail": True,
}


def test_config_colours_become_bgr_for_opencv():
    _, _, style = drone_live.settings_from_config(CONFIG)
    assert (style.target_color, style.other_color) == ((0, 0, 255), (0, 255, 255))


def test_config_numbers_reach_the_settings():
    confirm, lost, _ = drone_live.settings_from_config(CONFIG)
    assert (confirm.need, confirm.window, lost.max_radius, lost.grace_frames) == (3, 5, 200.0, 3)


def test_debug_flag_overrides_the_config():
    _, _, style = drone_live.settings_from_config(CONFIG, show_ids=True)
    assert style.show_ids is True


def test_crosshair_flag_overrides_the_config():
    _, _, style = drone_live.settings_from_config(CONFIG, crosshair=True)
    assert style.crosshair is True


def test_no_trail_flag_overrides_the_config():
    _, _, style = drone_live.settings_from_config(CONFIG, show_trail=False)
    assert style.show_trail is False


def test_tracked_time_counts_up_and_restarts_on_a_new_lock():
    assert drone_live.next_tracked_frames(10, has_target=True, new_lock=False) == 11
    assert drone_live.next_tracked_frames(10, has_target=True, new_lock=True) == 1
    assert drone_live.next_tracked_frames(10, has_target=False, new_lock=False) == 0


def test_raw_boxes_become_detections():
    xyxy = np.array([[10.0, 20.0, 30.0, 40.0]])
    conf = np.array([0.8])
    detections = drone_live.to_detections(xyxy, conf)
    d = detections[0]
    assert (d.x1, d.y1, d.x2, d.y2, d.conf, d.cls_id) == (10.0, 20.0, 30.0, 40.0, 0.8, 0)


def test_no_boxes_gives_no_detections():
    assert drone_live.to_detections(np.zeros((0, 4)), np.zeros(0)) == []


def test_box_rows_list_every_box_with_confirmed_and_target_flags():
    import tracker
    tracks = [tracker.Track(10, 20, 30, 40, 1, 0.9), tracker.Track(50, 60, 70, 80, 2, 0.3)]
    rows = drone_live.box_rows(7, tracks, confirmed={1}, target_id=1)
    assert rows == [
        [7, 1, 10.0, 20.0, 30.0, 40.0, 0.9, True, True],
        [7, 2, 50.0, 60.0, 70.0, 80.0, 0.3, False, False],
    ]


# --- fix 3: zoomed second look ------------------------------------------------------

ZOOM_CFG = {"zoom": True, "zoom_window": 256, "zoom_scan_rows": 2, "zoom_scan_cols": 2,
            "zoom_scan_overlap": 0.1, "zoom_scan_every": 5, "zoom_dup_iou": 0.3}


def test_zoom_settings_come_from_the_config():
    z = drone_live.zoom_from_config(ZOOM_CFG)
    assert (z.window, z.scan_every, z.dup_iou) == (256, 5, 0.3)


def test_zoom_scan_is_on_unless_the_config_turns_it_off():
    assert drone_live.zoom_from_config(ZOOM_CFG).scan is True
    assert drone_live.zoom_from_config({**ZOOM_CFG, "zoom_scan": False}).scan is False


def test_zoom_switched_off_gives_none():
    assert drone_live.zoom_from_config({**ZOOM_CFG, "zoom": False}) is None


def test_detect_with_zoom_adds_boxes_only_the_zoom_found():
    import numpy as np

    from drone_zoom import Window
    from proposer import Detection

    frame = np.zeros((512, 640, 3), dtype=np.uint8)
    seen_sizes = []

    def look(image):  # fake detector: full picture finds nothing, the window finds one box
        seen_sizes.append(image.shape[:2])
        return [] if image.shape[:2] == (512, 640) else [Detection(5, 7, 15, 17, 0.4, 0)]

    found = drone_live.detect_with_zoom(look, frame, [Window(100, 50, 356, 306)], dup_iou=0.3)
    assert seen_sizes == [(512, 640), (256, 256)]
    assert [(d.x1, d.y1) for d in found] == [(105, 57)]


def test_fix45_settings_come_from_the_config():
    _, lost, _ = drone_live.settings_from_config({**CONFIG, "size_ratio": 2.0,
                                                  "single_max_lost": 10})
    assert (lost.size_ratio, lost.single_max_lost) == (2.0, 10)


def test_fix45_missing_in_the_config_means_off():
    cfg = {k: v for k, v in CONFIG.items() if k not in ("size_ratio", "single_max_lost")}
    _, lost, _ = drone_live.settings_from_config(cfg)
    assert (lost.size_ratio, lost.single_max_lost) == (0.0, 0)


@pytest.mark.parametrize(
    ("given", "source"), [("0", 0), ("clips/a.mp4", "clips/a.mp4"), ("48.mp4", "48.mp4")]
)
def test_capture_source_tells_a_camera_number_from_a_file(given, source):
    assert drone_live.capture_source(Path(given)) == source


# --- click_report: one line of evidence per click -----------------------------------------


def test_click_report_shows_distance_to_every_box_and_the_result():
    tracks = [
        tracker.Track(100, 100, 120, 110, 1, 0.9),
        tracker.Track(300, 100, 320, 110, 2, 0.8),
    ]
    line = drone_live.click_report(7, (130.0, 105.0), tracks, {1}, 2, 1)
    assert line == "frame 7: click (130,105) | #1 10px | #2 170px unconfirmed | target 2 -> 1"


# --- run_live: the video loop in a worker thread, the window on the main thread -----------


def fake_window_loop(link, worker_alive):
    while worker_alive():
        pass
    return 0


def test_run_live_returns_what_the_worker_made(monkeypatch):
    monkeypatch.setattr(drone_live.drone_window, "run_window", fake_window_loop)
    assert drone_live.run_live(lambda link: Path("tracked.mp4")) == Path("tracked.mp4")


def test_run_live_gives_the_worker_the_shared_link(monkeypatch):
    monkeypatch.setattr(drone_live.drone_window, "run_window", fake_window_loop)
    seen = []
    drone_live.run_live(lambda link: seen.append(link))
    assert isinstance(seen[0], drone_live.drone_window.LiveLink)


def test_run_live_raises_a_worker_crash_in_the_main_thread(monkeypatch):
    monkeypatch.setattr(drone_live.drone_window, "run_window", fake_window_loop)

    def crash(link):
        raise ValueError("detector broke")

    with pytest.raises(ValueError, match="detector broke"):
        drone_live.run_live(crash)


def test_run_live_shows_the_real_message_when_the_video_cannot_open(monkeypatch):
    # SystemExit is not an Exception: a thread drops it silently unless we catch it.
    monkeypatch.setattr(drone_live.drone_window, "run_window", fake_window_loop)

    def cannot_open(link):
        raise SystemExit("cannot open missing.mp4")

    with pytest.raises(SystemExit, match="cannot open missing.mp4"):
        drone_live.run_live(cannot_open)


def test_run_live_lets_the_worker_save_when_the_window_is_interrupted(monkeypatch):
    # Ctrl-C lands on the main thread. The worker must still be told to stop and be
    # waited for, or it is killed before it closes the video and writes the CSVs.
    links, saved = [], []

    def interrupted(link, worker_alive):
        raise KeyboardInterrupt

    def work(link):
        links.append(link)
        while link.wait_for_go():
            time.sleep(0.001)
        time.sleep(0.05)  # closing the video takes a moment
        saved.append("video + csv")
        return Path("tracked.mp4")

    monkeypatch.setattr(drone_live.drone_window, "run_window", interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            drone_live.run_live(work)
        assert saved == ["video + csv"]
    finally:
        for link in links:
            link.stop()  # never leave a looping thread behind if the test fails


# --- pick the chip: Apple (mps), NVIDIA (cuda), else plain CPU -----------------


@pytest.mark.parametrize(
    ("has_mps", "has_cuda", "expected"),
    [
        (True, False, "mps"),     # Mac with Apple chip
        (False, True, "cuda"),    # Windows / Linux with NVIDIA card
        (False, False, "cpu"),    # no graphics chip
    ],
)
def test_pick_device_uses_the_chip_the_computer_has(has_mps, has_cuda, expected):
    assert drone_live.pick_device(has_mps=has_mps, has_cuda=has_cuda) == expected


# --- a crash keeps the rows; the speed on screen is the current speed ----------


def test_run_keeps_the_csv_rows_when_it_crashes_midway(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    calls = []

    def detector_breaks_on_frame_2(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("detector broke")
        return []

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: None))
    monkeypatch.setattr(drone_live, "detect_with_zoom", detector_breaks_on_frame_2)
    monkeypatch.setattr(drone_live, "RESULTS", tmp_path / "results")
    cfg = yaml.safe_load(drone_live.CONFIG_PATH.read_text())["track"]

    with pytest.raises(RuntimeError, match="detector broke"):
        drone_live.run(video, {**cfg, "zoom": False}, {}, None, name="crash")

    [frames_csv] = (tmp_path / "results").rglob("frames.csv")
    rows = frames_csv.read_text().splitlines()
    assert len(rows) == 3  # header + frames 0 and 1


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        ([], 0.0),                       # nothing measured yet
        ([0.0, 0.0], 0.0),               # too fast to measure: no divide by zero
        ([1.0] * 50 + [0.1] * 30, 10.0),  # only the last 30 frames count
    ],
)
def test_recent_fps(times, expected):
    assert drone_live.recent_fps(times) == pytest.approx(expected)


# --- camera after a pause, and a safe results folder name ----------------------


class FakeCamera:
    def __init__(self):
        self.grabbed = 0

    def grab(self):
        self.grabbed += 1
        return True


@pytest.mark.parametrize(
    ("source", "was_paused", "thrown_away"),
    [("0", True, drone_live.CAMERA_STALE_FRAMES), ("0", False, 0), ("clip.mp4", True, 0)],
)
def test_old_camera_frames_are_thrown_away_after_a_pause(source, was_paused, thrown_away):
    camera = FakeCamera()
    drone_live.drop_stale_frames(camera, Path(source), was_paused)
    assert camera.grabbed == thrown_away


@pytest.mark.parametrize("bad", ["../x", "a/b", "..", "/tmp/x"])
def test_results_name_cannot_leave_the_results_folder(bad):
    with pytest.raises(ValueError, match="name"):
        drone_live.check_name(bad)


def test_results_name_accepts_a_plain_name():
    assert drone_live.check_name("clip7-zoom") == "clip7-zoom"


# --- real-time switch: skip pages when behind, real page numbers everywhere -----


@pytest.mark.parametrize(
    ("next_pos", "elapsed", "skip", "wait"),
    [
        (11, 1 / 30, 0, 0.0),     # exactly on time: nothing to do
        (11, 0.2, 5, 0.0),        # 0.2 s at 30 fps = page 16 is due -> skip 11..15
        (11, 0.0, 0, 1 / 30),     # computer is early: wait one page
    ],
)
def test_realtime_plan_skips_when_behind_and_waits_when_early(next_pos, elapsed, skip, wait):
    got_skip, got_wait = drone_live.realtime_plan(next_pos, anchor_pos=10, elapsed=elapsed,
                                                  fps=30.0)
    assert got_skip == skip
    assert got_wait == pytest.approx(wait)


def test_tracked_time_counts_skipped_pages_too():
    assert drone_live.next_tracked_frames(10, has_target=True, new_lock=False, step=3) == 13
    assert drone_live.next_tracked_frames(10, has_target=True, new_lock=True, step=3) == 1


def make_clip(path: Path, frames: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return path


def run_with_slow_detector(monkeypatch, tmp_path, realtime: bool) -> tuple[list[str], int]:
    """Fake detector that takes 2 pages' time (1/15 s) on a 30 fps clip of 20 pages."""
    video = make_clip(tmp_path / "clip.mp4", 20)
    fake_now = [0.0]

    def slow_detector(*args):
        fake_now[0] += 1 / 15
        return []

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: None))
    monkeypatch.setattr(drone_live, "detect_with_zoom", slow_detector)
    monkeypatch.setattr(drone_live, "clock", lambda: fake_now[0])
    monkeypatch.setattr(drone_live, "sleep", lambda s: fake_now.__setitem__(0, fake_now[0] + s))
    monkeypatch.setattr(drone_live, "RESULTS", tmp_path / "results")
    cfg = yaml.safe_load(drone_live.CONFIG_PATH.read_text())["track"]
    out = drone_live.run(video, {**cfg, "zoom": False}, {}, None, name="rt", realtime=realtime)
    [frames_csv] = (tmp_path / "results").rglob("frames.csv")
    pages = [row.split(",")[0] for row in frames_csv.read_text().splitlines()[1:]]
    saved = int(cv2.VideoCapture(str(out)).get(cv2.CAP_PROP_FRAME_COUNT))
    return pages, saved


def test_realtime_off_keeps_every_page(monkeypatch, tmp_path):
    pages, saved = run_with_slow_detector(monkeypatch, tmp_path, realtime=False)
    assert pages == [str(i) for i in range(20)]
    assert saved == 20


def test_realtime_on_skips_pages_but_keeps_real_page_numbers_and_length(monkeypatch, tmp_path):
    pages, saved = run_with_slow_detector(monkeypatch, tmp_path, realtime=True)
    numbers = [int(p) for p in pages]
    assert len(numbers) < 15                       # about every 2nd page was looked at
    assert numbers == sorted(set(numbers))         # real page numbers, going up
    assert max(numbers) >= 17                      # still reached the end of the clip
    assert saved >= 18                             # saved video keeps the clip's length


def test_realtime_is_ignored_for_a_camera():
    assert drone_live.use_realtime(True, Path("0")) is False
    assert drone_live.use_realtime(True, Path("clip.mp4")) is True
    assert drone_live.use_realtime(False, Path("clip.mp4")) is False


# --- clicks are saved: clicks.csv ----------------------------------------------


def test_click_row_names_the_drone_under_the_click_or_empty_sky():
    aimed = SimpleNamespace(track_id=3)
    assert drone_live.click_row(12, (10.0, 20.5), aimed) == [12, 10.0, 20.5, 3]
    assert drone_live.click_row(12, (10.0, 20.5), None) == [12, 10.0, 20.5, ""]


def test_clicks_csv_is_always_written_so_an_old_one_never_stays(tmp_path):
    drone_live.write_csvs(tmp_path, [[0, "SEARCHING", "", 0, 0, 0]], [])
    assert (tmp_path / "clicks.csv").read_text().splitlines() == ["frame,x,y,aimed_id"]


def test_run_saves_a_click_from_the_live_link(monkeypatch, tmp_path):
    from drone_window import LiveLink

    video = make_clip(tmp_path / "clip.mp4", 3)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: None))
    monkeypatch.setattr(drone_live, "detect_with_zoom", lambda *a: [])
    monkeypatch.setattr(drone_live, "RESULTS", tmp_path / "results")
    cfg = yaml.safe_load(drone_live.CONFIG_PATH.read_text())["track"]
    link = LiveLink()
    link.add_click((10.0, 20.0))  # waiting before the first page: lands on page 0
    drone_live.run(video, {**cfg, "zoom": False}, {}, None, name="clicks", link=link)
    [clicks_csv] = (tmp_path / "results").rglob("clicks.csv")
    assert clicks_csv.read_text().splitlines() == ["frame,x,y,aimed_id", "0,10.0,20.0,"]


def test_a_click_is_saved_at_the_page_the_user_saw(monkeypatch, tmp_path):
    from drone_window import LiveLink

    video = make_clip(tmp_path / "clip.mp4", 3)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: None))
    monkeypatch.setattr(drone_live, "detect_with_zoom", lambda *a: [])
    monkeypatch.setattr(drone_live, "RESULTS", tmp_path / "results")
    cfg = yaml.safe_load(drone_live.CONFIG_PATH.read_text())["track"]

    class SeenEarlier(LiveLink):
        def clicked_on(self):
            return (7, [], set())  # the picture on screen was page 7

    link = SeenEarlier()
    link.add_click((1.0, 2.0))
    drone_live.run(video, {**cfg, "zoom": False}, {}, None, name="seen", link=link)
    [clicks_csv] = (tmp_path / "results").rglob("clicks.csv")
    assert clicks_csv.read_text().splitlines()[1].startswith("7,")


# --- live status for the web page (W2c) -------------------------------------------


def test_live_status_has_the_numbers_and_map_points_as_fractions():
    import drone_track

    tracks = [tracker.Track(10, 10, 30, 30, 3, 0.9), tracker.Track(60, 40, 80, 60, 7, 0.8),
              tracker.Track(0, 0, 4, 4, 9, 0.3)]
    memory = drone_track.TargetMemory(target_id=3, frames_lost=2)
    status = drone_live.live_status(
        page=45, video_fps=30.0, state=drone_track.State.LOCKED, memory=memory,
        tracks=tracks, confirmed={3, 7}, trail=((20.0, 20.0), (50.0, 25.0)),
        max_lost=60, size=(100, 50))
    assert status["page"] == 45
    assert status["seconds"] == 1.5
    assert status["state"] == "LOCKED"
    assert status["target_id"] == 3
    assert status["frames_lost"] == 2
    assert status["max_lost"] == 60
    assert status["drones"] == 2                     # only confirmed ones count
    assert status["boxes"] == [{"id": 3, "x": 0.2, "y": 0.4, "target": True},
                               {"id": 7, "x": 0.7, "y": 1.0, "target": False}]
    assert status["trail"] == [[0.2, 0.4], [0.5, 0.5]]


def test_run_publishes_a_status_with_every_picture(monkeypatch, tmp_path):
    from drone_window import LiveLink

    video = make_clip(tmp_path / "clip.mp4", 3)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: None))
    monkeypatch.setattr(drone_live, "detect_with_zoom", lambda *a: [])
    monkeypatch.setattr(drone_live, "RESULTS", tmp_path / "results")
    cfg = yaml.safe_load(drone_live.CONFIG_PATH.read_text())["track"]
    seen = []

    class Recorder(LiveLink):
        def publish(self, picture, info=None, status=None):
            seen.append(status)

    drone_live.run(video, {**cfg, "zoom": False}, {}, None, name="status", link=Recorder())
    assert [s["page"] for s in seen] == [0, 1, 2]
    assert seen[0]["state"] == "SEARCHING"


def test_run_tells_the_link_where_its_files_go_even_if_it_crashes(monkeypatch, tmp_path):
    """Review finding 3: the web page must find a crashed run's CSVs."""
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    calls = []

    def detector_breaks_on_frame_2(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("detector broke")
        return []

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: None))
    monkeypatch.setattr(drone_live, "detect_with_zoom", detector_breaks_on_frame_2)
    monkeypatch.setattr(drone_live, "RESULTS", tmp_path / "results")
    cfg = yaml.safe_load(drone_live.CONFIG_PATH.read_text())["track"]
    link = drone_window.LiveLink()

    with pytest.raises(RuntimeError, match="detector broke"):
        drone_live.run(video, {**cfg, "zoom": False}, {}, None, name="crash", link=link)
    assert link.output is not None
    assert link.output.name == "tracked.mp4"
    assert (link.output.parent / "frames.csv").is_file()
