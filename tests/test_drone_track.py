"""test_drone_track.py - D6 tests for drone_track.py. No video, no model needed.

D6 step 1: the CONFIRM rule ("M of N").
A drone track is shown as CONFIRMED only if the tracker saw it in at least
3 of the last 5 frames. One-frame flickers (like the "48" sign false alarm)
never reach 3, so they never raise an alarm.

Run:  .venv/bin/python -m pytest test_drone_track.py -q
"""

from dataclasses import replace

import pytest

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
    result = drone_track.click_target(1, tracks, (307, 107), CLICK_MARGIN)
    assert result == 2


def test_click_just_outside_a_tiny_drone_still_selects_it():
    # Drone 2 spans x 300-315. A click at x=325 is 10 px outside: within the margin.
    tracks = [drone(1, 50), drone(2, 300)]
    result = drone_track.click_target(1, tracks, (325, 107), CLICK_MARGIN)
    assert result == 2


def test_click_on_empty_sky_keeps_the_target():
    tracks = [drone(1, 50), drone(2, 300)]
    result = drone_track.click_target(1, tracks, (600, 400), CLICK_MARGIN)
    assert result == 1


def test_click_on_an_unconfirmed_box_takes_it_at_once():
    # Decided 2026-12-14: the user's click IS the confirmation, no waiting for 3 of 5.
    tracks = [drone(1, 50), drone(2, 300)]
    result = drone_track.click_target(1, tracks, (307, 107), CLICK_MARGIN)
    assert result == 2


# ---------------------------------------------------------------------------
# D6.3: LOST + RE-ACQUIRE (motion only, no appearance).
# When the target vanishes we guess where it moved (average speed of the last
# frames) and search a circle around that guess. The circle grows with the
# drone's speed and time lost, up to a cap. A CONFIRMED drone inside the circle
# becomes the target again (even with a new ID). Too long lost -> give up.
# ---------------------------------------------------------------------------

SETTINGS = drone_track.LostSettings(
    base_radius=30.0,     # px: circle size right after the drone vanishes
    min_growth=10.0,      # px per lost frame, at least (slow or still drones)
    max_radius=200.0,     # px: the circle never gets bigger than this
    max_lost_frames=60,   # ~2 s at 30 FPS, then give up
    speed_window=5,       # frames used to average the speed
    speed_decay_frames=10,  # the guess slows down: old speed trusted less over time
    grace_frames=3,       # missing 1-2 frames still counts as LOCKED (no flicker)
    reacquired_show_frames=30,  # "RE-ACQUIRED" stays on screen ~1 s
)


def drone_at(track_id: int, cx: float, cy: float) -> tracker.Track:
    """A fake 15 px drone box CENTERED on (cx, cy)."""
    half = 7.5
    return tracker.Track(cx - half, cy - half, cx + half, cy + half, track_id, 0.9)


def moving_right(target_id: int = 1, frames_lost: int = 0) -> drone_track.TargetMemory:
    """Target seen at x = 0, 10, 20, 30, 40 (10 px per frame to the right), y = 100."""
    centers = tuple((float(x), 100.0) for x in range(0, 50, 10))
    return drone_track.TargetMemory(target_id, centers, frames_lost)


def test_target_seen_is_not_lost():
    memory = moving_right(frames_lost=3)
    new = drone_track.follow(memory, [drone_at(1, 50, 100)], {1}, SETTINGS)
    assert (new.target_id, new.frames_lost, new.centers[-1]) == (1, 0, (50.0, 100.0))


def test_missing_target_counts_lost_frames():
    new = drone_track.follow(moving_right(), [], set(), SETTINGS)
    assert (new.target_id, new.frames_lost) == (1, 1)


def test_guess_moves_along_the_speed_but_slows_down():
    # Last seen at x=40, moving 10 px/frame, lost 3 frames. Full speed would say x=70;
    # the slowing guess moves 10 x 10 x (1 - e^-0.3) = 25.9 px -> x = 65.9.
    x, y = drone_track.predicted_center(moving_right(frames_lost=3), SETTINGS)
    assert (x, y) == (pytest.approx(65.92, abs=0.01), 100.0)


def test_guess_stops_instead_of_running_away():
    # Lost 60 frames: full speed would put it 600 px away; the slowing guess
    # can never move more than speed x speed_decay_frames = 100 px.
    x, _ = drone_track.predicted_center(moving_right(frames_lost=60), SETTINGS)
    assert 135.0 < x <= 140.0


def test_speed_is_averaged_over_several_frames():
    # Shaky box: steps 12, 6, 14, 8 px. Average = 10 px/frame, not the last step (8).
    centers = ((0.0, 100.0), (12.0, 100.0), (18.0, 100.0), (32.0, 100.0), (40.0, 100.0))
    memory = drone_track.TargetMemory(1, centers, frames_lost=1)
    x, _ = drone_track.predicted_center(memory, SETTINGS)
    assert x == pytest.approx(49.52, abs=0.01)  # 40 + 10 x 10 x (1 - e^-0.1)


def test_search_circle_grows_with_time_lost():
    early = drone_track.search_radius(moving_right(frames_lost=1), SETTINGS)
    later = drone_track.search_radius(moving_right(frames_lost=5), SETTINGS)
    assert later > early


def test_search_circle_stops_at_the_maximum():
    assert drone_track.search_radius(moving_right(frames_lost=59), SETTINGS) == 200.0


def test_fast_drone_gets_a_bigger_circle():
    fast = drone_track.TargetMemory(1, ((0.0, 100.0), (40.0, 100.0)), frames_lost=2)
    slow = drone_track.TargetMemory(1, ((0.0, 100.0), (2.0, 100.0)), frames_lost=2)
    assert drone_track.search_radius(fast, SETTINGS) > drone_track.search_radius(slow, SETTINGS)


def test_confirmed_drone_inside_the_circle_is_reacquired_with_its_new_id():
    # Missing now = lost 1 frame -> guess x=50. ByteTrack now calls it ID 7, at x=55 (inside the circle).
    new = drone_track.follow(moving_right(), [drone_at(7, 55, 100)], {7}, SETTINGS)
    assert (new.target_id, new.frames_lost) == (7, 0)


def test_confirmed_drone_outside_the_circle_is_ignored():
    new = drone_track.follow(moving_right(), [drone_at(7, 600, 400)], {7}, SETTINGS)
    assert (new.target_id, new.frames_lost) == (1, 1)


def test_unconfirmed_box_inside_the_circle_is_ignored():
    new = drone_track.follow(moving_right(), [drone_at(7, 50, 100)], set(), SETTINGS)
    assert (new.target_id, new.frames_lost) == (1, 1)


def test_two_drones_inside_the_circle_takes_the_closest_to_the_guess():
    # Guess after 1 lost frame = x 50. Drone 7 is 15 px away, drone 8 only 3 px.
    tracks = [drone_at(7, 65, 100), drone_at(8, 53, 100)]
    new = drone_track.follow(moving_right(), tracks, {7, 8}, SETTINGS)
    assert new.target_id == 8


def test_lost_too_long_drops_the_target():
    new = drone_track.follow(moving_right(frames_lost=60), [], set(), SETTINGS)
    assert new.target_id is None


def test_just_reacquired_target_is_guessed_to_stand_still():
    # Only one center known (just found again): no speed yet -> guess = last spot.
    memory = drone_track.TargetMemory(7, ((50.0, 100.0),), frames_lost=4)
    assert drone_track.predicted_center(memory, SETTINGS) == (50.0, 100.0)


def test_guess_without_any_center_is_a_clear_error():
    with pytest.raises(ValueError, match="at least one seen center"):
        drone_track.predicted_center(drone_track.TargetMemory(1, (), frames_lost=1), SETTINGS)


def test_follow_with_no_target_changes_nothing():
    empty = drone_track.TargetMemory()
    assert drone_track.follow(empty, [drone_at(7, 50, 100)], {7}, SETTINGS) == empty


# ---------------------------------------------------------------------------
# D6.4: the 5 STATES shown on screen.
#   SEARCHING    no target, nothing seen
#   CONFIRMING   no target, something seen but not yet 3 of 5
#   LOCKED       following the target (a 1-2 frame miss still counts: no flicker)
#   LOST         target missing for grace_frames (3) or more
#   REACQUIRED   back after a REAL loss; label shown for ~1 s, then LOCKED
# ---------------------------------------------------------------------------

State = drone_track.State


def run_frames(
    memory: drone_track.TargetMemory, frames: list[list[tracker.Track]], confirmed: set[int]
) -> drone_track.TargetMemory:
    """Feed several frames to follow(), one list of tracks per frame."""
    for tracks in frames:
        memory = drone_track.follow(memory, tracks, confirmed, SETTINGS)
    return memory


def state_of(memory: drone_track.TargetMemory, history: dict | None = None) -> drone_track.State:
    return drone_track.track_state(memory, history or {}, SETTINGS)


def test_no_target_and_nothing_seen_is_searching():
    assert state_of(drone_track.TargetMemory()) == State.SEARCHING


def test_something_seen_but_not_confirmed_is_confirming():
    history = {7: (True, False, True)}  # 2 ticks: not yet 3 of 5
    assert state_of(drone_track.TargetMemory(), history) == State.CONFIRMING


def test_target_seen_is_locked():
    assert state_of(moving_right()) == State.LOCKED


def test_one_missed_frame_still_shows_locked():
    # The detector misses ~1 frame in 10: that must not flicker to LOST.
    memory = run_frames(moving_right(), [[]], set())
    assert state_of(memory) == State.LOCKED


def test_missing_three_frames_is_lost():
    memory = run_frames(moving_right(), [[], [], []], set())
    assert state_of(memory) == State.LOST


def test_back_after_a_real_loss_is_reacquired():
    # Missing 3 frames, then seen again (same ID).
    memory = run_frames(moving_right(), [[], [], [], [drone_at(1, 80, 100)]], {1})
    assert state_of(memory) == State.REACQUIRED


def test_back_with_a_new_id_inside_the_circle_is_reacquired():
    # Missing 3 frames; on the 4th, ByteTrack shows ID 7 right at the guess (x=80).
    memory = run_frames(moving_right(), [[], [], [], [drone_at(7, 80, 100)]], {7})
    assert (memory.target_id, state_of(memory)) == (7, State.REACQUIRED)


def test_back_after_a_one_frame_blink_is_just_locked():
    memory = run_frames(moving_right(), [[], [drone_at(1, 60, 100)]], {1})
    assert state_of(memory) == State.LOCKED


def test_reacquired_label_goes_back_to_locked_after_about_one_second():
    back = [[], [], [], [drone_at(1, 80, 100)]]
    still_seen = [[drone_at(1, 80, 100)]] * 30  # 30 more frames (~1 s at 30 FPS)
    memory = run_frames(moving_right(), back + still_seen, {1})
    assert state_of(memory) == State.LOCKED


def test_given_up_target_goes_back_to_searching():
    memory = run_frames(moving_right(), [[]] * 61, set())  # lost longer than 60 frames
    assert state_of(memory) == State.SEARCHING


# ---------------------------------------------------------------------------
# D6.5: step() = ONE video frame through the whole logic:
# confirm (3 of 5) -> follow (lost / re-acquire) -> lock or click.
# ---------------------------------------------------------------------------

CONFIRM = drone_track.ConfirmSettings(need=3, window=5, click_margin=20.0)


def run_steps(
    frames: list[list[tracker.Track]], clicks: dict[int, tuple[float, float]] | None = None
) -> list[drone_track.Tracking]:
    """Feed frames to step(); clicks = {frame index: (x, y)}. Returns the result of every frame."""
    clicks = clicks or {}
    tracking = drone_track.Tracking()
    results = []
    for i, tracks in enumerate(frames):
        tracking = drone_track.step(tracking, tracks, clicks.get(i), CONFIRM, SETTINGS)
        results.append(tracking)
    return results


def test_step_locks_a_drone_on_its_third_sighting():
    results = run_steps([[drone_at(1, 10 * i, 100)] for i in range(4)])
    targets = [r.memory.target_id for r in results]
    assert targets == [None, None, 1, 1] and results[2].new_lock


def test_step_click_on_another_drone_switches_and_restarts():
    frames = [[drone_at(1, 50, 100), drone_at(2, 300, 100)] for _ in range(5)]
    results = run_steps(frames, clicks={4: (300, 100)})
    last = results[-1]
    assert (last.memory.target_id, last.new_lock, len(last.memory.centers)) == (2, True, 1)


def test_step_reacquire_with_new_id_is_not_a_new_lock():
    # Drone 1 flies right 10 px/frame (x 0..40), hides 3 frames, then comes back
    # as ID 7 on its path. It needs 3 sightings to be confirmed, then re-locks.
    seen = [[drone_at(1, 10 * i, 100)] for i in range(5)]
    hidden: list[list[tracker.Track]] = [[], [], []]
    back = [[drone_at(7, 10 * i, 100)] for i in range(8, 11)]
    last = run_steps(seen + hidden + back)[-1]
    assert (last.memory.target_id, last.new_lock) == (7, False)


# --- fix 4 (size check) + fix 5 (single-drone rule, with the "rival" guard) -------------

FIX45 = replace(SETTINGS, size_ratio=2.0, single_max_lost=10)


def box_at(track_id: int, cx: float, cy: float, size: float) -> tracker.Track:
    half = size / 2
    return tracker.Track(cx - half, cy - half, cx + half, cy + half, track_id, 0.9)


def lost_target(frames_lost: int = 2, size: float = 15.0,
                rivals: frozenset[int] = frozenset()) -> drone_track.TargetMemory:
    """Target 1 standing still at (100, 100), size 15 px, missing for `frames_lost` frames."""
    return drone_track.TargetMemory(1, ((100.0, 100.0),), frames_lost, size=size, rivals=rivals)


def test_memory_remembers_the_target_size_while_seen():
    seen = drone_track.follow(lost_target(0), [box_at(1, 100, 100, 20)], {1}, FIX45)
    assert seen.size == pytest.approx(20.0)


def test_other_drones_seen_together_with_the_target_become_rivals():
    tracks = [box_at(1, 100, 100, 15), box_at(7, 400, 100, 15)]
    assert drone_track.follow(lost_target(0), tracks, {1, 7}, FIX45).rivals == {7}


def test_fix4_much_bigger_thing_inside_the_circle_is_not_taken_back():
    big = box_at(5, 110, 100, 60)   # 4x the size: a bird or a sign, not our drone
    assert drone_track.follow(lost_target(), [big], {5}, FIX45).target_id == 1


def test_fix4_similar_size_inside_the_circle_is_taken_back():
    assert drone_track.follow(lost_target(), [box_at(5, 110, 100, 20)], {5}, FIX45).target_id == 5


def test_fix5_one_similar_drone_far_away_soon_after_the_loss_is_taken_back():
    jumped = box_at(5, 100, 400, 15)   # camera jump: 300 px away, outside the circle
    assert drone_track.follow(lost_target(), [jumped], {5}, FIX45).target_id == 5


def test_fix5_two_drones_far_away_is_too_unsure_so_wait():
    tracks = [box_at(5, 100, 400, 15), box_at(6, 500, 100, 15)]
    assert drone_track.follow(lost_target(), tracks, {5, 6}, FIX45).target_id == 1


def test_fix5_never_takes_a_rival_the_bird_case():
    bird = box_at(7, 100, 400, 15)   # seen TOGETHER with our drone earlier = different object
    memory = lost_target(rivals=frozenset({7}))
    assert drone_track.follow(memory, [bird], {7}, FIX45).target_id == 1


def test_rival_inside_the_circle_is_not_taken_either():
    memory = lost_target(rivals=frozenset({7}))
    assert drone_track.follow(memory, [box_at(7, 105, 100, 15)], {7}, FIX45).target_id == 1


def test_fix5_only_right_after_the_loss():
    late = lost_target(frames_lost=15)   # > single_max_lost: no longer a camera jump
    assert drone_track.follow(late, [box_at(5, 100, 400, 15)], {5}, FIX45).target_id == 1


def test_fix5_off_by_default_keeps_the_old_behaviour():
    assert drone_track.follow(lost_target(), [box_at(5, 100, 400, 15)], {5},
                              SETTINGS).target_id == 1


def test_rivals_are_kept_after_a_reacquire():
    memory = lost_target(rivals=frozenset({7}))
    back = drone_track.follow(memory, [box_at(5, 110, 100, 15)], {5}, FIX45)
    assert (back.target_id, back.rivals) == (5, {7})


def test_reacquire_frame_records_drones_seen_together_as_rivals():
    # Finding D: the frame we find our drone again is a "seen together" frame too.
    memory = lost_target(rivals=frozenset({7}))
    tracks = [box_at(5, 110, 100, 15), box_at(8, 400, 100, 15)]
    back = drone_track.follow(memory, tracks, {5, 8}, FIX45)
    assert (back.target_id, back.rivals) == (5, {7, 8})


def test_lock_frame_records_other_confirmed_drones_as_rivals():
    # Finding D: two drones confirmed together; we lock the more confident one. If ours is
    # missed on the very next frame, fix 5 must NOT jump to the other one.
    ours, other = box_at(1, 100, 100, 15), box_at(2, 400, 100, 15)
    tracking = drone_track.Tracking()
    for _ in range(NEED):
        tracking = drone_track.step(tracking, [ours, replace(other, conf=0.5)], None,
                                    CONFIRM, FIX45)
    assert tracking.memory.target_id == 1 and tracking.memory.rivals == {2}
    tracking = drone_track.step(tracking, [replace(other, conf=0.5)], None, CONFIRM, FIX45)
    assert tracking.memory.target_id == 1   # still ours (LOST), not the other drone


def test_lock_frame_does_not_mark_unconfirmed_boxes_as_rivals():
    # The reverted 2026-12-14 change: unconfirmed boxes (e.g. a 2nd ID on our own drone)
    # must stay possible targets.
    ours, fresh = box_at(1, 100, 100, 15), box_at(9, 400, 100, 15)
    tracking = drone_track.Tracking()
    for _ in range(NEED - 1):
        tracking = drone_track.step(tracking, [ours], None, CONFIRM, FIX45)
    tracking = drone_track.step(tracking, [ours, fresh], None, CONFIRM, FIX45)
    assert tracking.memory.target_id == 1 and tracking.memory.rivals == frozenset()


# --- size = middle value of recent boxes, so one glitchy box cannot fool the size check ---

def test_one_glitchy_big_box_does_not_change_the_remembered_size():
    memory = drone_track.TargetMemory(1, ((100.0, 100.0),), 0, size=52.0,
                                      sizes=(50.0, 52.0, 55.0, 51.0))
    seen = drone_track.follow(memory, [box_at(1, 100, 100, 143)], {1}, FIX45)
    assert seen.size == pytest.approx(52.0)      # middle of 50, 51, 52, 55, 143


def test_size_history_keeps_only_the_recent_boxes():
    memory = drone_track.TargetMemory(1, ((100.0, 100.0),), 0, size=10.0,
                                      sizes=(10.0, 10.0, 10.0, 10.0, 10.0))
    seen = drone_track.follow(memory, [box_at(1, 100, 100, 20)], {1}, FIX45)
    assert len(seen.sizes) == FIX45.speed_window


def test_our_number_on_a_3x_bigger_box_is_not_our_drone_any_more():
    # ByteTrack moved our number onto a big wrong object: treat the target as lost.
    memory = drone_track.TargetMemory(1, ((100.0, 100.0),), 0, size=55.0, sizes=(55.0,))
    hijacked = drone_track.follow(memory, [box_at(1, 120, 120, 160)], {1}, FIX45)
    assert (hijacked.target_id, hijacked.frames_lost) == (1, 1)


def test_our_number_on_a_slightly_bigger_box_is_still_ours():
    memory = drone_track.TargetMemory(1, ((100.0, 100.0),), 0, size=55.0, sizes=(55.0,))
    assert drone_track.follow(memory, [box_at(1, 102, 100, 70)], {1}, FIX45).frames_lost == 0


# --- aim_click / settle_click: a click is judged on the picture the user SAW ----------------
# Small drones vanish for a frame or get a new ByteTrack number; the click must survive that.
# A click is a human confirmation: boxes without the 3-of-5 confirm count too (no wait).

MARGIN, HOLD = 40.0, 10


def t(x, y, track_id, w=30):
    return tracker.Track(x, y, x + w, y + w, track_id, 0.9)


def test_aim_click_takes_the_drone_under_the_click():
    pending = drone_track.aim_click([t(100, 100, 3)], (115, 115), MARGIN, HOLD)
    assert pending == drone_track.PendingClick(3, (115.0, 115.0), HOLD)


def test_aim_click_on_empty_sky_gives_nothing():
    assert drone_track.aim_click([t(100, 100, 3)], (600, 600), MARGIN, HOLD) is None


def test_aim_click_35px_beside_a_small_drone_still_counts():
    pending = drone_track.aim_click([t(100, 100, 3)], (165, 115), MARGIN, HOLD)
    assert pending is not None and pending.track_id == 3


def test_aim_click_between_two_close_drones_takes_the_closer_one():
    pending = drone_track.aim_click([t(100, 100, 3), t(140, 100, 4)], (160, 115), MARGIN, HOLD)
    assert pending is not None and pending.track_id == 4


def test_settle_click_follows_the_same_number_even_if_it_moved():
    pending = drone_track.PendingClick(3, (115.0, 115.0), HOLD)
    assert drone_track.settle_click(pending, [t(300, 300, 3)], MARGIN) == ((315.0, 315.0), None)


def test_settle_click_waits_only_while_no_drone_is_there():
    pending = drone_track.PendingClick(3, (115.0, 115.0), HOLD)
    point, left = drone_track.settle_click(pending, [], MARGIN)
    assert point is None
    assert left == drone_track.PendingClick(3, (115.0, 115.0), HOLD - 1)


def test_settle_click_takes_a_renamed_drone_at_the_same_spot_at_once():
    pending = drone_track.PendingClick(3, (115.0, 115.0), HOLD)
    assert drone_track.settle_click(pending, [t(105, 100, 7)], MARGIN) == ((120.0, 115.0), None)


def test_settle_click_takes_the_nearest_drone_not_a_farther_one():
    # Seen 2026-12-14: click hit a merged box (#4) between two small drones; the farther
    # #3 was taken by mistake. The nearest (#7) must win.
    pending = drone_track.PendingClick(4, (181.0, 813.0), HOLD)
    tracks = [t(195, 790, 3, w=25), t(161, 818, 7, w=27)]
    assert drone_track.settle_click(pending, tracks, MARGIN) == ((174.5, 831.5), None)


def test_settle_click_gives_up_after_the_hold_frames():
    pending = drone_track.PendingClick(3, (115.0, 115.0), 1)
    assert drone_track.settle_click(pending, [], MARGIN) == (None, None)


def test_settle_click_with_nothing_pending_does_nothing():
    assert drone_track.settle_click(None, [t(100, 100, 3)], MARGIN) == (None, None)


def test_step_locks_a_clicked_drone_seen_for_the_first_time():
    tracks = [t(100, 100, 1)]
    tracking = drone_track.Tracking()
    for _ in range(3):
        tracking = drone_track.step(tracking, tracks, None, CONFIRM, SETTINGS)
    both = [*tracks, t(300, 300, 2)]          # drone 2 appears: not confirmed yet
    point, _ = drone_track.settle_click(drone_track.PendingClick(2, (0.0, 0.0), HOLD),
                                        both, MARGIN)
    tracking = drone_track.step(tracking, both, point, CONFIRM, SETTINGS)
    assert tracking.memory.target_id == 2
    tracking = drone_track.step(tracking, both, None, CONFIRM, SETTINGS)
    assert tracking.memory.target_id == 2     # and it stays the target


# --- bad settings are refused (they used to run and give wrong results) --------


@pytest.mark.parametrize(
    "bad",
    [
        {"size_ratio": 0.5},          # no box can ever fit: target never taken back
        {"speed_decay_frames": 0},    # divides by zero
        {"max_lost_frames": -1},
    ],
)
def test_lost_settings_refuses_a_bad_value(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        replace(SETTINGS, **bad)


@pytest.mark.parametrize(
    ("need", "window"),
    [(6, 5), (0, 5)],  # need 6 of 5 = nothing ever confirmed; need 0 = everything is
)
def test_confirm_settings_refuses_a_bad_value(need, window):
    with pytest.raises(ValueError, match="confirm_need"):
        drone_track.ConfirmSettings(need=need, window=window, click_margin=40)
