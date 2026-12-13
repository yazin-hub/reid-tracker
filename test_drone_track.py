"""test_drone_track.py - D6 tests for drone_track.py. No video, no model needed.

D6 step 1: the CONFIRM rule ("M of N").
A drone track is shown as CONFIRMED only if the tracker saw it in at least
3 of the last 5 frames. One-frame flickers (like the "48" sign false alarm)
never reach 3, so they never raise an alarm.

Run:  .venv/bin/python -m pytest test_drone_track.py -q
"""

import drone_track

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
