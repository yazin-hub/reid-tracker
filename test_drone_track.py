"""test_drone_track.py - D6 tests for drone_track.py. No video, no model needed.

D6 step 1: the CONFIRM rule ("M of N").
A drone track is shown as CONFIRMED only if the tracker saw it in at least
3 of the last 5 frames. One-frame flickers (like the "48" sign false alarm)
never reach 3, so they never raise an alarm.

Run:  .venv/bin/python -m pytest test_drone_track.py -q
"""

import drone_track
import tracker

NEED = 3    # M: frames the drone must be seen in ...
WINDOW = 5  # N: ... out of the last this many frames


def feed(frames: list[set[int]]) -> set[int]:
    """Give the rule one set of seen track IDs per frame; return the confirmed IDs at the end."""
    history: dict[int, tuple[bool, ...]] = {}
    for seen_ids in frames:
        history = drone_track.update_history(history, seen_ids, WINDOW)
    return drone_track.confirmed_ids(history, NEED)


def test_nothing_seen_means_nothing_confirmed():
    assert feed([set(), set(), set()]) == set()


def test_seen_in_only_2_of_5_frames_is_not_confirmed():
    assert feed([{7}, set(), {7}, set(), set()]) == set()


def test_seen_in_3_of_5_frames_is_confirmed():
    assert feed([{7}, set(), {7}, set(), {7}]) == {7}


def test_one_frame_flicker_is_never_confirmed():
    # The "48" sign: a box pops up for one frame, then vanishes.
    assert feed([{9}, set(), set(), set(), set(), set()]) == set()


def test_old_sightings_fall_out_of_the_window():
    # Seen 3 times long ago, then 5 empty frames: no longer confirmed.
    assert feed([{7}, {7}, {7}, set(), set(), set(), set(), set()]) == set()


def test_two_drones_are_judged_separately():
    frames = [{1, 2}, {1}, {1, 2}, set(), {1}]  # drone 1: 4 of 5, drone 2: 2 of 5
    assert feed(frames) == {1}


def test_update_history_does_not_change_the_old_history():
    # Immutability: the old dict must stay as it was (no hidden side effects).
    old = drone_track.update_history({}, {7}, WINDOW)
    snapshot = dict(old)
    drone_track.update_history(old, {7}, WINDOW)
    assert old == snapshot


# ---------------------------------------------------------------------------
# D6.2: the TARGET LOCK.
# Lock automatically on a confirmed drone, then STAY on it (no jumping).
# Only a click on another confirmed drone switches the target.
# ---------------------------------------------------------------------------

CLICK_MARGIN = 20  # pixels: a click this close to a tiny drone's box still counts


def drone(track_id: int, x: float, conf: float = 0.9, size: float = 15.0) -> tracker.Track:
    """A fake drone box (15 px, like a distant drone) with its top-left corner at (x, 100)."""
    return tracker.Track(x, 100.0, x + size, 100.0 + size, track_id, conf)


def test_no_confirmed_drone_means_no_target():
    tracks = [drone(1, 50)]
    assert drone_track.choose_target(None, tracks, confirmed=set()) is None


def test_first_confirmed_drone_is_locked_automatically():
    tracks = [drone(1, 50)]
    assert drone_track.choose_target(None, tracks, confirmed={1}) == 1


def test_two_confirmed_at_once_locks_the_more_confident_one():
    tracks = [drone(1, 50, conf=0.6), drone(2, 300, conf=0.9)]
    assert drone_track.choose_target(None, tracks, confirmed={1, 2}) == 2


def test_locked_target_stays_when_a_more_confident_drone_appears():
    # Locked on 1. Drone 2 is more confident, but we must NOT jump to it.
    tracks = [drone(1, 50, conf=0.5), drone(2, 300, conf=0.95)]
    assert drone_track.choose_target(1, tracks, confirmed={1, 2}) == 1


def test_click_inside_another_confirmed_drone_switches_target():
    tracks = [drone(1, 50), drone(2, 300)]
    result = drone_track.click_target(1, tracks, {1, 2}, (307, 107), CLICK_MARGIN)
    assert result == 2


def test_click_just_outside_a_tiny_drone_still_selects_it():
    # Drone 2 spans x 300-315. A click at x=325 is 10 px outside: within the margin.
    tracks = [drone(1, 50), drone(2, 300)]
    result = drone_track.click_target(1, tracks, {1, 2}, (325, 107), CLICK_MARGIN)
    assert result == 2


def test_click_on_empty_sky_keeps_the_target():
    tracks = [drone(1, 50), drone(2, 300)]
    result = drone_track.click_target(1, tracks, {1, 2}, (600, 400), CLICK_MARGIN)
    assert result == 1


def test_click_on_an_unconfirmed_box_is_ignored():
    # Drone 2 is not confirmed, so it is not drawn: clicking there changes nothing.
    tracks = [drone(1, 50), drone(2, 300)]
    result = drone_track.click_target(1, tracks, {1}, (307, 107), CLICK_MARGIN)
    assert result == 1
