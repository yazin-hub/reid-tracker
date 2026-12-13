"""drone_track.py - D6: drone tracking logic on top of the detector + ByteTrack.

WHAT IT DOES (built step by step, test-first)
    D6.1 CONFIRM rule ("M of N"): a drone track counts as CONFIRMED only if the
         tracker saw it in at least M of the last N frames (we use 3 of 5).
         One-frame false alarms (the "48" sign) never reach M, so no alarm.
    Later steps (not written yet): target lock, lost + re-acquire, states, trail.

INPUTS
    update_history(history, seen_ids, window): the track IDs ByteTrack returned
    in THIS frame, plus the history so far.

OUTPUTS
    update_history -> a NEW history dict {track_id: (seen?, seen?, ...)}, the
    newest frame last, at most `window` entries per ID. The old dict is unchanged.
    confirmed_ids -> the set of IDs seen in at least `need` of those frames.

WHAT TO CHECK IF IT BREAKS
    - A real drone is never confirmed: the detector misses it too often (fewer
      than M hits in N frames). Print the history for that ID; lower M or raise N.
    - False alarms get confirmed: they last 3+ frames. Raise M (e.g. 4 of 5).
    - Confirmation feels late: M frames is the minimum delay (3 frames ~ 0.1 s at 30 FPS).
"""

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
