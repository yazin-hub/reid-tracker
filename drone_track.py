"""drone_track.py - D6: drone tracking logic on top of the detector + ByteTrack.

WHAT IT DOES (built step by step, test-first)
    D6.1 CONFIRM rule ("M of N"): a drone track counts as CONFIRMED only if the
         tracker saw it in at least M of the last N frames (we use 3 of 5).
         One-frame false alarms (the "48" sign) never reach M, so no alarm.
    D6.2 TARGET LOCK: lock automatically on a confirmed drone (the most confident
         if several appear at once), then STAY on it: a more confident drone does
         not steal the lock. Only a click on another confirmed drone switches.
    Later steps (not written yet): lost + re-acquire, states, trail.

INPUTS
    update_history(history, seen_ids, window): the track IDs ByteTrack returned
    in THIS frame, plus the history so far.
    choose_target / click_target: the current target ID (None = no target),
    this frame's tracks (tracker.Track boxes) and the confirmed IDs.

OUTPUTS
    update_history -> a NEW history dict {track_id: (seen?, seen?, ...)}, the
    newest frame last, at most `window` entries per ID. The old dict is unchanged.
    confirmed_ids -> the set of IDs seen in at least `need` of those frames.
    choose_target / click_target -> the target ID to follow now, or None.

WHAT TO CHECK IF IT BREAKS
    - A real drone is never confirmed: the detector misses it too often (fewer
      than M hits in N frames). Print the history for that ID; lower M or raise N.
    - False alarms get confirmed: they last 3+ frames. Raise M (e.g. 4 of 5).
    - Confirmation feels late: M frames is the minimum delay (3 frames ~ 0.1 s at 30 FPS).
    - Target jumps to another drone by itself: choose_target got current=None,
      so the lock was lost somewhere upstream. Print the target ID per frame.
    - Click does nothing: the drone is not confirmed yet (not drawn), or the
      click is farther than click_margin from its box. Print the click and boxes.
"""

from dataclasses import replace

import tracker  # module 3: the Track box type
from select_target import pick_track  # module 4: which box contains a click

History = dict[int, tuple[bool, ...]]


def update_history(history: History, seen_ids: set[int], window: int) -> History:
    """Add one frame: True for every ID seen now, False for known IDs not seen.

    IDs whose whole window is False are dropped, so the dict does not grow forever.
    """
    all_ids = set(history) | seen_ids
    new_history: History = {}
    for track_id in all_ids:
        old_flags = history.get(track_id, ())
        flags = (*old_flags, track_id in seen_ids)[-window:]  # keep only the last `window`
        if any(flags):
            new_history[track_id] = flags
    return new_history


def confirmed_ids(history: History, need: int) -> set[int]:
    """IDs seen in at least `need` of the frames kept in their window."""
    return {track_id for track_id, flags in history.items() if sum(flags) >= need}


def choose_target(
    current: int | None, tracks: list[tracker.Track], confirmed: set[int]
) -> int | None:
    """Keep the current target; if there is none, lock the most confident confirmed drone."""
    if current is not None:
        return current  # stay locked: never jump to a "better" drone by ourselves
    candidates = [t for t in tracks if t.track_id in confirmed]
    if not candidates:
        return None
    best = max(candidates, key=lambda t: t.conf)
    return best.track_id


def click_target(
    current: int | None,
    tracks: list[tracker.Track],
    confirmed: set[int],
    click: tuple[float, float],
    margin: float,
) -> int | None:
    """Switch to the confirmed drone under the click; a click on nothing keeps the target.

    Each box is grown by `margin` pixels on every side first, because a distant
    drone can be only ~15 px wide and is hard to hit exactly.
    """
    clickable = [_grow(t, margin) for t in tracks if t.track_id in confirmed]
    clicked = pick_track(clickable, click[0], click[1])
    return clicked if clicked is not None else current


def _grow(track: tracker.Track, margin: float) -> tracker.Track:
    """A NEW box, `margin` pixels bigger on every side (the original is unchanged)."""
    return replace(
        track,
        x1=track.x1 - margin, y1=track.y1 - margin,
        x2=track.x2 + margin, y2=track.y2 + margin,
    )
