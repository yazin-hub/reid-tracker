"""test_drone_zoom.py - tests for drone_zoom.py (fix 3: zoomed second look for tiny drones).

Where to look (plan_windows):
    LOCKED              -> nowhere extra (no cost while things work)
    target LOST         -> one zoom window around the predicted spot, every frame
    no target at all    -> a 2 x 2 scan of the whole picture, every `scan_every` frames
Then boxes found in a window are moved back to picture coordinates (shift_back) and
added to the normal detections unless they are the same drone twice (merge).

Run:  .venv/bin/python -m pytest test_drone_zoom.py -q
"""

from dataclasses import replace

import pytest

import drone_zoom as dz
from drone_track import LostSettings, TargetMemory
from proposer import Detection

LOST = LostSettings(30.0, 10.0, 200.0, 60, 5, speed_decay_frames=10, grace_frames=3,
                    reacquired_show_frames=30)
ZOOM = dz.ZoomSettings(window=160, scan_rows=2, scan_cols=2, scan_overlap=0.1,
                       scan_every=5, dup_iou=0.3)
W, H = 640, 512


def det(x1: float, y1: float, size: float = 10.0, conf: float = 0.5) -> Detection:
    return Detection(x1, y1, x1 + size, y1 + size, conf, 0)


# --- one zoom window --------------------------------------------------------------

def test_zoom_window_is_centred_on_the_spot():
    assert dz.zoom_window((300.0, 250.0), 160, W, H) == dz.Window(220, 170, 380, 330)


def test_zoom_window_near_the_edge_slides_inside_the_picture():
    assert dz.zoom_window((10.0, 500.0), 160, W, H) == dz.Window(0, 352, 160, 512)


def test_zoom_window_never_bigger_than_the_picture():
    assert dz.zoom_window((50.0, 50.0), 160, 100, 80) == dz.Window(0, 0, 100, 80)


# --- scan tiles ---------------------------------------------------------------------

def test_scan_tiles_cover_the_whole_picture_with_a_little_overlap():
    tiles = dz.scan_tiles(W, H, rows=2, cols=2, overlap=0.1)
    assert len(tiles) == 4
    assert min(t.x1 for t in tiles) == 0 and max(t.x2 for t in tiles) == W
    assert min(t.y1 for t in tiles) == 0 and max(t.y2 for t in tiles) == H
    left, right = tiles[0], tiles[1]
    assert left.x2 > right.x1  # overlap: a drone on the seam is whole in one tile


# --- back to picture coordinates -------------------------------------------------------

def test_box_found_in_a_window_moves_back_to_picture_coordinates():
    found = dz.shift_back(det(5, 7), dz.Window(220, 170, 380, 330))
    assert (found.x1, found.y1, found.x2, found.y2) == (225, 177, 235, 187)


# --- merge ---------------------------------------------------------------------------------

def test_merge_keeps_a_new_drone_found_only_by_zoom():
    assert dz.merge([det(0, 0)], [det(300, 300)], dup_iou=0.3) == [det(0, 0), det(300, 300)]


def test_merge_drops_the_same_drone_found_twice():
    assert dz.merge([det(100, 100)], [det(101, 101)], dup_iou=0.3) == [det(100, 100)]


def test_merge_drops_duplicates_between_overlapping_tiles():
    assert dz.merge([], [det(100, 100), det(101, 100)], dup_iou=0.3) == [det(100, 100)]


# --- where to look ---------------------------------------------------------------------------

def test_no_extra_look_while_locked():
    locked = TargetMemory(1, ((300.0, 250.0),), 0)
    assert dz.plan_windows(locked, 7, W, H, LOST, ZOOM) == []


def test_lost_target_gets_one_window_around_the_guess():
    lost = TargetMemory(1, ((300.0, 250.0),), 2)   # standing still -> guess = last spot
    assert dz.plan_windows(lost, 7, W, H, LOST, ZOOM) == [dz.Window(220, 170, 380, 330)]


@pytest.mark.parametrize("frame, expected", [(10, 4), (11, 0)])
def test_without_target_scan_only_every_few_frames(frame, expected):
    assert len(dz.plan_windows(TargetMemory(), frame, W, H, LOST, ZOOM)) == expected


NO_SCAN = replace(ZOOM, scan=False)


def test_scan_switched_off_gives_no_windows_without_target():
    # Finding F: a box seen only every scan_every-th frame is dropped by ByteTrack -> no gain
    assert dz.plan_windows(TargetMemory(), 10, W, H, LOST, NO_SCAN) == []


def test_scan_switched_off_keeps_the_lost_target_window():
    lost = TargetMemory(1, ((300.0, 250.0),), 2)
    assert dz.plan_windows(lost, 7, W, H, LOST, NO_SCAN) == [dz.Window(220, 170, 380, 330)]


def test_bad_settings_are_a_clear_error():
    with pytest.raises(ValueError, match="scan_every"):
        dz.ZoomSettings(window=160, scan_rows=2, scan_cols=2, scan_overlap=0.1,
                        scan_every=0, dup_iou=0.3)


# --- sticky zoom: once needed, keep zooming for `hold` frames (no on/off flicker) -----

def test_hold_restarts_whenever_zoom_is_needed():
    assert dz.next_hold(left=3, needed=True, hold=30) == 30


def test_hold_counts_down_when_not_needed_and_stops_at_zero():
    assert dz.next_hold(left=3, needed=False, hold=30) == 2
    assert dz.next_hold(left=0, needed=False, hold=30) == 0


def test_holding_keeps_one_window_on_the_locked_target():
    locked = TargetMemory(1, ((300.0, 250.0),), 0)
    assert dz.plan_windows(locked, 7, W, H, LOST, ZOOM, holding=True) == [
        dz.Window(220, 170, 380, 330)]


def test_zoom_needed_only_when_the_target_is_lost_or_absent():
    assert dz.zoom_needed(TargetMemory(1, ((1.0, 1.0),), 2)) is True
    assert dz.zoom_needed(TargetMemory()) is True
    assert dz.zoom_needed(TargetMemory(1, ((1.0, 1.0),), 0)) is False


# --- zoom only for TINY drones (user rule, after DUT: zoom hurt normal-size drones) ---------

TINY = replace(ZOOM, tiny_px=40.0)


def test_lost_big_drone_gets_no_zoom():
    lost_big = TargetMemory(1, ((300.0, 250.0),), 2, size=60.0)
    assert dz.plan_windows(lost_big, 7, W, H, LOST, TINY) == []


def test_lost_tiny_drone_gets_zoom():
    lost_tiny = TargetMemory(1, ((300.0, 250.0),), 2, size=20.0)
    assert len(dz.plan_windows(lost_tiny, 7, W, H, LOST, TINY)) == 1


def test_only_tiny_finds_from_the_zoom_are_kept():
    finds = [det(0, 0, size=20), det(100, 100, size=181)]   # 181 px = the DUT video05 false find
    assert dz.keep_tiny(finds, 40.0) == [det(0, 0, size=20)]


def test_tiny_rule_off_keeps_everything():
    finds = [det(0, 0, size=20), det(100, 100, size=181)]
    assert dz.keep_tiny(finds, 0.0) == finds
