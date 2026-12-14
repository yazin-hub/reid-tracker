"""Tests for drone_replay.py: re-run only the tracking rules on boxes saved by an earlier run."""

import csv

import pytest

import drone_live
import drone_replay
import drone_track
import tracker

CONFIG = {
    "confirm_need": 3, "confirm_window": 5, "click_margin": 40,
    "base_radius": 30, "min_growth": 10, "max_radius": 200, "max_lost_frames": 60,
    "speed_window": 5, "speed_decay_frames": 15, "grace_frames": 2,
    "reacquired_show_frames": 15, "size_ratio": 2.0, "single_max_lost": 10,
    "target_color": "#ff0000", "other_color": "#ffff00", "target_thickness": 2,
    "other_thickness": 1, "trail_length": 30, "show_ids": False, "crosshair": False,
    "show_trail": True,
}


def write_boxes(folder, rows, n_frames):
    """A fake results folder like drone_live makes: boxes.csv + frames.csv."""
    with open(folder / "boxes.csv", "w", newline="") as f:
        csv.writer(f).writerows([drone_live.BOX_FIELDS, *rows])
    with open(folder / "frames.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [drone_live.CSV_FIELDS, *[[i, "x", "", 0, 0, 0] for i in range(n_frames)]])


def row(frame, track_id, x, size=20):
    return [frame, track_id, x, 100, x + size, 100 + size, 0.9, True, False]


# --- reading a saved run ---------------------------------------------------------------------


def test_load_run_groups_boxes_by_frame_and_counts_empty_frames(tmp_path):
    write_boxes(tmp_path, [row(0, 1, 50), row(0, 2, 300), row(2, 1, 55)], n_frames=4)
    tracks, n_frames = drone_replay.load_run(tmp_path)
    assert n_frames == 4
    assert tracks[0] == [tracker.Track(50.0, 100.0, 70.0, 120.0, 1, 0.9),
                         tracker.Track(300.0, 100.0, 320.0, 120.0, 2, 0.9)]
    assert tracks.get(1, []) == []
    assert [t.track_id for t in tracks[2]] == [1]


# --- changing a setting -------------------------------------------------------------------------


def test_override_changes_one_setting_and_keeps_the_original():
    changed = drone_replay.apply_overrides(CONFIG, ["max_lost_frames=30", "size_ratio=1.5"])
    assert changed["max_lost_frames"] == 30
    assert changed["size_ratio"] == 1.5
    assert CONFIG["max_lost_frames"] == 60  # the original is untouched


def test_override_of_an_unknown_setting_is_refused():
    with pytest.raises(ValueError, match="max_lost"):
        drone_replay.apply_overrides(CONFIG, ["max_lost=30"])


def test_override_without_equals_sign_is_refused():
    with pytest.raises(ValueError, match="name=value"):
        drone_replay.apply_overrides(CONFIG, ["max_lost_frames"])


# --- replaying the rules ------------------------------------------------------------------------


def leave_and_come_back_elsewhere():
    """Drone 1 seen frames 0-9, gone 10-29, drone 2 appears FAR away from frame 30 on."""
    tracks = {i: [tracker.Track(50, 100, 70, 120, 1, 0.9)] for i in range(10)}
    tracks |= {i: [tracker.Track(900, 500, 920, 520, 2, 0.9)] for i in range(30, 100)}
    return tracks


def first_frame_on(results, track_id):
    return next(i for i, r in enumerate(results) if r.memory.target_id == track_id)


def test_replay_gives_one_result_per_frame():
    results = drone_replay.replay(leave_and_come_back_elsewhere(), 100, CONFIG)
    assert len(results) == 100
    assert all(isinstance(r, drone_track.Tracking) for r in results)


def test_replay_shows_the_effect_of_giving_up_sooner():
    slow = drone_replay.replay(leave_and_come_back_elsewhere(), 100, CONFIG)
    fast = drone_replay.replay(leave_and_come_back_elsewhere(), 100,
                               drone_replay.apply_overrides(CONFIG, ["max_lost_frames=25"]))
    assert first_frame_on(fast, 2) < first_frame_on(slow, 2)


# --- writing the new result (same files as drone_live, so drone_track_eval can score it) ------


def test_save_writes_the_new_target_into_boxes_and_frames(tmp_path):
    tracks = leave_and_come_back_elsewhere()
    results = drone_replay.replay(tracks, 100, CONFIG)
    drone_replay.save(tmp_path, tracks, results, CONFIG)
    with open(tmp_path / "boxes.csv", newline="") as f:
        boxes = list(csv.DictReader(f))
    with open(tmp_path / "frames.csv", newline="") as f:
        frames = list(csv.DictReader(f))
    assert len(frames) == 100
    assert boxes[0]["is_target"] == "False"         # frame 0: not confirmed yet
    assert frames[5]["target_id"] == "1"
    assert frames[99]["target_id"] == "2"
