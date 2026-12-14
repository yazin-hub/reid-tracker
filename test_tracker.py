"""test_tracker.py - Module 3 tests for tracker.py. No camera or video needed.

Each test feeds fake face boxes to the tracker and checks the IDs that come out.
Run:  .venv/bin/python -m pytest test_tracker.py -q

These tests describe how the tracker behaves today (see the module 3 notes in the
README). If a BoxMOT upgrade breaks one, read the failure: it may be a real change
in behavior, not a bug in tracker.py.
"""

import numpy as np
import pytest

import proposer
import tracker

TRACK_BUFFER = 30
TRACK_IOU = 0.1
FACE_CONF = 0.8
BLANK_FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
BOX_SIZE = 100


def make_tracker() -> tracker.ByteTrackTracker:
    """A fresh tracker with fixed settings, so tests do not depend on config.yaml."""
    return tracker.ByteTrackTracker(TRACK_BUFFER, TRACK_IOU, FACE_CONF)


def face(x: float, y: float = 100.0) -> proposer.Detection:
    """A fake face box with its top-left corner at (x, y)."""
    return proposer.Detection(x, y, x + BOX_SIZE, y + BOX_SIZE, 0.9, 0)


def ids(tracks: list[tracker.Track]) -> list[int]:
    return sorted(t.track_id for t in tracks)


def feed(t: tracker.ByteTrackTracker, frames: list[list[proposer.Detection]]) -> list[list[int]]:
    """Give the tracker one list of detections per frame; return the IDs seen per frame."""
    return [ids(t.update(detections, BLANK_FRAME)) for detections in frames]


def test_no_detections_gives_no_tracks():
    assert feed(make_tracker(), [[]]) == [[]]


def test_one_visible_face_keeps_its_id():
    result = feed(make_tracker(), [[face(100 + 3 * i)] for i in range(20)])
    seen = {frame_ids[0] for frame_ids in result if frame_ids}
    assert seen == {0}


def test_two_separate_faces_get_different_ids_and_keep_them():
    frames = [[face(50 + 2 * i), face(400 - 2 * i)] for i in range(20)]
    result = feed(make_tracker(), frames)
    assert result[-1] == [0, 1]
    assert all(r == [0, 1] for r in result[5:])  # stable once both are confirmed


def test_short_gap_keeps_the_id():
    frames = [[face(300)]] * 10 + [[]] * 10 + [[face(300)]] * 5
    result = feed(make_tracker(), frames)
    assert result[-1] == [0]


def test_gap_longer_than_buffer_gives_a_new_id():
    frames = [[face(300)]] * 10 + [[]] * (TRACK_BUFFER + 30) + [[face(300)]] * 5
    result = feed(make_tracker(), frames)
    assert result[-1] == [1]


def test_returning_far_from_the_old_spot_gives_a_new_id():
    # Gap is shorter than the buffer, but the new box does not overlap the old one.
    frames = [[face(100)]] * 10 + [[]] * 5 + [[face(450)]] * 5
    result = feed(make_tracker(), frames)
    assert result[-1] == [1]


def test_track_seen_only_once_dies_on_one_missed_frame():
    # A new track needs two sightings in a row to be confirmed (module 3 finding).
    frames = [[]] * 3 + [[face(300)]] + [[]] + [[face(300)]] * 3
    result = feed(make_tracker(), frames)
    assert result[-1] == [1]  # ID 0 was used up by the track that died


def test_new_box_seen_only_every_5th_frame_is_never_returned():
    # Drone finding F: the no-target zoom scan looked every 5th frame -> a drone only the
    # zoom sees never becomes a track (so it can never be locked). Hence zoom_scan: false.
    frames = [[]] + ([[face(300)]] + [[]] * 4) * 10
    assert all(seen == [] for seen in feed(make_tracker(), frames))


def test_track_seen_twice_survives_one_missed_frame():
    frames = [[]] * 3 + [[face(300)]] * 2 + [[]] + [[face(300)]] * 3
    result = feed(make_tracker(), frames)
    assert result[-1] == [0]


def test_lost_moving_track_drifts_so_a_return_at_the_last_spot_gets_a_new_id():
    # Documents the measured drift: a lost box keeps sliding along its last speed.
    x = 100.0
    frames = []
    for _ in range(30):
        frames.append([face(x)])
        x += 3
    frames += [[]] * 40 + [[face(x)]] * 5  # returns exactly where it was last seen
    result = feed(make_tracker(), frames)
    assert result[-1] != [0]


@pytest.mark.parametrize("track_iou, expected_id", [(0.05, 0), (0.7, 1)])
def test_track_iou_setting_changes_matching(track_iou: float, expected_id: int):
    # A face returns 30 px from where it left (IoU about 0.54). A loose setting
    # keeps the ID; a very strict one does not. Catches a setting that does nothing.
    t = tracker.ByteTrackTracker(TRACK_BUFFER, track_iou, FACE_CONF)
    frames = [[face(300)]] * 10 + [[]] * 5 + [[face(330)]] * 5
    result = feed(t, frames)
    assert result[-1] == [expected_id]


def test_track_objects_cannot_be_changed():
    t = make_tracker()
    tracks = []
    for i in range(5):
        tracks = t.update([face(300 + i)], BLANK_FRAME)
    assert tracks
    with pytest.raises(AttributeError):
        tracks[0].track_id = 99  # frozen dataclass


def test_build_tracker_reads_the_face_threshold_for_the_face_proposer():
    config = {"proposer": "face", "face_conf": 0.8, "det_conf": 0.4,
              "track_buffer": 30, "track_iou": 0.3}
    assert isinstance(tracker.build_tracker(config), tracker.ByteTrackTracker)


def make_track(track_id: int, x: float = 100.0) -> tracker.Track:
    return tracker.Track(x, 100.0, x + BOX_SIZE, 200.0, track_id, 0.9)


def test_same_id_always_gets_the_same_color():
    assert tracker.color_for(3) == tracker.color_for(3)
    assert tracker.color_for(0) != tracker.color_for(1)


def test_colors_repeat_after_the_palette_ends():
    n = len(tracker.ID_COLORS)
    assert tracker.color_for(0) == tracker.color_for(n)


def test_report_id_changes_prints_appeared_and_not_seen(capsys):
    after_first = tracker.report_id_changes([make_track(0), make_track(1)], set(), 5)
    after_second = tracker.report_id_changes([make_track(1)], after_first, 6)
    printed = capsys.readouterr().out
    assert after_first == {0, 1}
    assert after_second == {1}
    assert "frame 5: ID 0 appeared" in printed
    assert "frame 5: ID 1 appeared" in printed
    assert "frame 6: ID 0 not seen" in printed


def test_report_id_changes_is_quiet_when_nothing_changed(capsys):
    tracker.report_id_changes([make_track(2)], {2}, 9)
    assert capsys.readouterr().out == ""


def test_draw_tracks_changes_the_picture():
    picture = np.zeros((300, 400, 3), dtype=np.uint8)
    tracker.draw_tracks(picture, [make_track(0, x=50.0)])
    assert picture.any()  # something was drawn


# --- Drone option (D6.5 fix 2): match by centre DISTANCE instead of overlap -----
# A 10 px drone whose box wobbles (night lights, jittery detector) often does not
# overlap its own last box, so IoU matching drops the track. Centroid keeps it.
# (A smooth, steady path is fine with IoU too: the Kalman prediction moves the box.)

def wobbling_tiny_drone() -> list[list[proposer.Detection]]:
    """10 px box, jumps 12 px right every other frame and 12 px down every third."""
    frames = []
    for i in range(20):
        x = 100 + (12 if i % 2 else 0)
        y = 200 + (12 if i % 3 == 0 else 0)
        frames.append([proposer.Detection(x, y, x + 10, y + 10, 0.9, 0)])
    return frames


def frames_with_a_track(t: tracker.ByteTrackTracker) -> int:
    return sum(1 for frame_ids in feed(t, wobbling_tiny_drone()) if frame_ids)


def test_iou_matching_keeps_losing_a_wobbling_tiny_drone():
    t = tracker.ByteTrackTracker(TRACK_BUFFER, TRACK_IOU, FACE_CONF)
    assert frames_with_a_track(t) < 10  # measured: 4 of 20 (the night-clip problem)


def test_centroid_matching_keeps_a_wobbling_tiny_drone_tracked():
    t = tracker.ByteTrackTracker(TRACK_BUFFER, TRACK_IOU, FACE_CONF, asso_func="centroid")
    assert frames_with_a_track(t) == 20
