"""Tests for state.py (module 7 re-link) with FAKE scores: no camera, no model.

Each Candidate is "track ID + how much this face looks like the target gallery
+ how much it looks like a known other person". The state machine only sees these
numbers, so we can test every transition in milliseconds.
"""

import state
from state import Candidate, Mode

CFG = state.StateConfig(
    lost_frames=30, lock_sim=0.45, top2_gap=0.10, negative_weight=0.5,
    confirm_window=5, confirm_needed=3,
)
TARGET = 1  # the track ID the user clicked
NEW_ID = 7  # the ID ByteTrack gives the same person when they come back
OTHER_ID = 8


def me(track_id: int = NEW_ID, sim: float = 0.80) -> Candidate:
    return Candidate(track_id, sim, None)


def stranger(track_id: int = OTHER_ID, sim: float = 0.20) -> Candidate:
    return Candidate(track_id, sim, None)


def lost_for(frames: int) -> state.TargetState:
    """Target was tracked, then gone for `frames` frames with nobody else visible."""
    current = state.start(TARGET)
    for frame_idx in range(frames):
        current, _ = state.step(current, frame_idx, set(), [], CFG)
    return current


def run(current: state.TargetState, first_frame: int,
        frames: list[list[Candidate]]) -> tuple[state.TargetState, list[Mode], list[str]]:
    """Feed one candidate list per frame; return final state, modes and events."""
    modes, events = [], []
    for offset, candidates in enumerate(frames):
        visible = {c.track_id for c in candidates}
        current, event = state.step(current, first_frame + offset, visible, candidates, CFG)
        modes.append(current.mode)
        events.append(event)
    return current, modes, events


# ---- scoring ------------------------------------------------------------------------

def test_score_subtracts_the_negative_gallery() -> None:
    assert state.score(Candidate(3, 0.8, 0.4), CFG) == 0.8 - 0.5 * 0.4


def test_score_without_negatives_is_the_gallery_score() -> None:
    assert state.score(Candidate(3, 0.8, None), CFG) == 0.8


def test_score_is_none_when_the_gallery_is_empty() -> None:
    assert state.score(Candidate(3, None, None), CFG) is None


# ---- no target / tracking -------------------------------------------------------------

def test_no_target_stays_idle() -> None:
    current, event = state.step(state.TargetState(), 0, {1, 2}, [], CFG)
    assert current.mode is Mode.IDLE
    assert event == ""


def test_target_visible_stays_tracking() -> None:
    current, event = state.step(state.start(TARGET), 0, {TARGET}, [], CFG)
    assert current.mode is Mode.TRACKING
    assert current.target_id == TARGET
    assert event == ""


# ---- leaving ------------------------------------------------------------------------

def test_target_gone_becomes_lost() -> None:
    current, event = state.step(state.start(TARGET), 10, set(), [], CFG)
    assert current.mode is Mode.LOST
    assert current.lost_since == 10
    assert event == "LOST"


def test_old_id_back_during_lost_means_the_tracker_recovered() -> None:
    current, event = state.step(lost_for(5), 5, {TARGET}, [], CFG)
    assert current.mode is Mode.TRACKING
    assert current.target_id == TARGET
    assert event == "RECOVERED"


def test_gone_longer_than_the_track_buffer_becomes_searching() -> None:
    current = lost_for(CFG.lost_frames + 1)
    assert current.mode is Mode.SEARCHING


# ---- coming back (re-link) ------------------------------------------------------------

def test_matching_face_relocks_after_three_checks() -> None:
    current, modes, events = run(lost_for(40), 40, [[me()], [me()], [me()]])
    assert modes == [Mode.CONFIRMING, Mode.CONFIRMING, Mode.TRACKING]
    assert events[-1] == "RE-LOCKED"
    assert current.target_id == NEW_ID


def test_relock_tolerates_one_missed_check() -> None:
    current, modes, _ = run(lost_for(40), 40, [[me()], [], [me()], [me()]])
    assert modes[-1] is Mode.TRACKING
    assert current.target_id == NEW_ID


def test_one_lucky_frame_is_not_enough() -> None:
    frames = [[me()], [], [], [], [], [me()], [], [], [], []]
    current, modes, _ = run(lost_for(40), 40, frames)
    assert Mode.TRACKING not in modes
    assert current.target_id == TARGET  # never switched


def test_stranger_never_locks() -> None:
    current, modes, _ = run(lost_for(40), 40, [[stranger()]] * 20)
    assert set(modes) == {Mode.SEARCHING}
    assert current.target_id == TARGET


def test_two_similar_faces_do_not_lock() -> None:
    # Both pass 0.45, but they are only 0.05 apart: too close to call (top-2 gap).
    frames = [[me(NEW_ID, 0.80), me(OTHER_ID, 0.75)]] * 10
    _, modes, _ = run(lost_for(40), 40, frames)
    assert Mode.TRACKING not in modes


def test_face_that_looks_like_a_known_other_person_does_not_lock() -> None:
    # 0.6 vs the target, but 0.9 vs a negative: score 0.6 - 0.5 * 0.9 = 0.15.
    _, modes, _ = run(lost_for(40), 40, [[Candidate(NEW_ID, 0.6, 0.9)]] * 10)
    assert Mode.TRACKING not in modes


def test_relock_also_works_inside_the_lost_window() -> None:
    # ByteTrack can give a NEW ID even within 30 frames if the face reappears elsewhere.
    current, modes, _ = run(lost_for(5), 5, [[me()], [me()], [me()]])
    assert modes[-1] is Mode.TRACKING
    assert current.target_id == NEW_ID


def test_suspect_drops_the_id_even_though_it_is_still_visible() -> None:
    caught = state.suspect(state.start(TARGET), 50)
    current, _ = state.step(caught, 51, {TARGET}, [stranger(TARGET)], CFG)
    assert current.mode is Mode.SEARCHING
    assert current.target_id is None


def test_after_suspect_the_rejected_id_cannot_win_back() -> None:
    # The wrong person keeps the old ID and even scores well: still ignored.
    frames = [[me(TARGET, 0.9), me(NEW_ID, 0.8)]] * 3
    current, _, events = run(state.suspect(state.start(TARGET), 50), 51, frames)
    assert events[-1] == "RE-LOCKED"
    assert current.target_id == NEW_ID


def test_votes_are_cleared_after_a_relock() -> None:
    current, _, _ = run(lost_for(40), 40, [[me()], [me()], [me()]])
    assert current.votes == ()
