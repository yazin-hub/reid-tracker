"""Tests for select_target.pick_track and ClickBox (no camera needed)."""

import cv2

import select_target
from tracker import Track


def box(track_id: int, x1: float, y1: float, x2: float, y2: float) -> Track:
    return Track(x1, y1, x2, y2, track_id, 0.9)


def test_click_inside_a_box_returns_its_id():
    tracks = [box(1, 0, 0, 100, 100), box(2, 200, 0, 300, 100)]
    assert select_target.pick_track(tracks, 250, 50) == 2


def test_click_outside_every_box_returns_none():
    tracks = [box(1, 0, 0, 100, 100)]
    assert select_target.pick_track(tracks, 500, 500) is None


def test_no_tracks_returns_none():
    assert select_target.pick_track([], 10, 10) is None


def test_click_on_the_edge_counts_as_inside():
    tracks = [box(1, 0, 0, 100, 100)]
    assert select_target.pick_track(tracks, 100, 100) == 1


def test_overlapping_boxes_pick_the_closest_center():
    # Both contain (60, 50). Box 2's center (80, 50) is closer than box 1's (50, 50)?
    # distance to 1 = 10, to 2 = 20 -> box 1 wins.
    tracks = [box(1, 0, 0, 100, 100), box(2, 60, 0, 100, 100)]
    assert select_target.pick_track(tracks, 60, 50) == 1


def test_clickbox_keeps_left_press_and_forgets_after_take():
    clicks = select_target.ClickBox()
    clicks.on_mouse(cv2.EVENT_LBUTTONDOWN, 12, 34, 0, None)
    assert clicks.take() == (12, 34)
    assert clicks.take() is None


def test_clickbox_ignores_mouse_moves():
    clicks = select_target.ClickBox()
    clicks.on_mouse(cv2.EVENT_MOUSEMOVE, 5, 5, 0, None)
    assert clicks.take() is None
