"""state.py - Module 7: the target's state machine (re-link after leaving the frame).

WHAT IT DOES
    ByteTrack (module 3) only knows box positions. When the target leaves for longer
    than track_buffer, its ID is retired and the person comes back with a NEW ID.
    This module notices that and moves the target to the new ID - but only when the
    face clearly matches the gallery (module 6), several checks in a row.

        IDLE ──click──> TRACKING ──ID gone──> LOST ──buffer over──> SEARCHING
                           ^                    │  (old ID back = RECOVERED)   │
                           │                    v                             v
                           └──── RE-LOCKED ── CONFIRMING <── a face passes the checks

    A face only counts as a vote if:
      1. score = sim(target gallery) - negative_weight * sim(other people) >= lock_sim
      2. it beats the second-best face by at least top2_gap (no "too close to call")
    The target moves to that ID when it won confirm_needed of the last confirm_window checks.

    Every function returns a NEW TargetState (nothing is changed in place).

INPUTS (per frame)
    visible_ids : track IDs on screen this frame
    candidates  : one Candidate per visible face (track ID + gallery scores)

OUTPUTS
    step(...) -> (new TargetState, event) ; event is "", "LOST", "RECOVERED",
                 "SEARCHING" or "RE-LOCKED" (print / log these)

WHAT TO CHECK IF IT BREAKS
    - Never re-locks: print the candidate scores. Below lock_sim = threshold too strict
      or gallery polluted; many CONFIRMING but no lock = confirm_needed too high or
      a second face too close (top2_gap).
    - Locks on a stranger: lock_sim too low, or the gallery holds the stranger
      (was it frozen while not TRACKING?).
"""

from dataclasses import dataclass, replace
from enum import Enum


class Mode(Enum):
    IDLE = "IDLE"              # no target chosen yet
    TRACKING = "TRACKING"      # the target's track ID is on screen
    LOST = "LOST"              # ID gone, ByteTrack may still bring it back
    SEARCHING = "SEARCHING"    # ID retired, only re-identification can find the target
    CONFIRMING = "CONFIRMING"  # a face passes the checks, collecting votes


@dataclass(frozen=True)
class StateConfig:
    lost_frames: int        # = track_buffer: after this, the old ID will not come back
    lock_sim: float         # a face's score must be at least this to get a vote
    top2_gap: float         # ...and beat the second-best face by at least this
    negative_weight: float  # how much looking like a known other person counts against
    confirm_window: int     # look at the last N checks
    confirm_needed: int     # the same ID must win at least this many of them
    min_views: int = 0      # no re-lock while the gallery holds fewer views (0 = off)

    @classmethod
    def from_config(cls, config: dict) -> "StateConfig":
        return cls(
            lost_frames=config["track_buffer"],
            lock_sim=config["lock_sim"],
            top2_gap=config["top2_gap"],
            negative_weight=config["negative_weight"],
            confirm_window=config["confirm_window"],
            confirm_needed=config["confirm_needed"],
            min_views=config.get("relock_min_views", 0),
        )


@dataclass(frozen=True)
class Candidate:
    """One visible face while searching: who it is (track ID) and how it scores."""

    track_id: int
    target_sim: float | None    # gallery.similarity(...), None if the gallery is empty
    negative_sim: float | None  # gallery.negative_similarity(...), None if no negatives


@dataclass(frozen=True)
class TargetState:
    mode: Mode = Mode.IDLE
    target_id: int | None = None
    lost_since: int = -1                  # frame the target's ID disappeared
    votes: tuple[int | None, ...] = ()    # winning track ID of each recent check
    rejected_id: int | None = None        # ID the verifier caught as a wrong person


def start(track_id: int) -> TargetState:
    """The user picked a target (module 4 click), or a re-lock succeeded."""
    return TargetState(mode=Mode.TRACKING, target_id=track_id)


def suspect(current: TargetState, frame_idx: int) -> TargetState:
    """The verifier says the target's ID now sits on someone else (ID switch).
    Drop that ID - it is still on screen, but it is no longer our person - and search."""
    return TargetState(mode=Mode.SEARCHING, target_id=None, lost_since=frame_idx,
                       rejected_id=current.target_id)


def score(candidate: Candidate, cfg: StateConfig) -> float | None:
    """Gallery match minus a penalty for looking like someone we know is NOT the target."""
    if candidate.target_sim is None:
        return None
    penalty = 0.0 if candidate.negative_sim is None else max(candidate.negative_sim, 0.0)
    return candidate.target_sim - cfg.negative_weight * penalty


def winner(candidates: list[Candidate], cfg: StateConfig) -> int | None:
    """Track ID of the face that clearly matches the target this frame, else None."""
    scored = sorted(((s, c.track_id) for c in candidates
                     if (s := score(c, cfg)) is not None), reverse=True)
    if not scored or scored[0][0] < cfg.lock_sim:
        return None  # nobody looks like the target
    if len(scored) > 1 and scored[0][0] - scored[1][0] < cfg.top2_gap:
        return None  # two faces too close to call: do not guess
    return scored[0][1]


def step(current: TargetState, frame_idx: int, visible_ids: set[int],
         candidates: list[Candidate], cfg: StateConfig) -> tuple[TargetState, str]:
    """Advance one frame. Returns (new state, event)."""
    if current.mode is Mode.IDLE:
        return current, ""
    if current.target_id is not None and current.target_id in visible_ids:
        # the target's own ID is on screen
        event = "" if current.mode is Mode.TRACKING else "RECOVERED"
        return start(current.target_id), event
    if current.mode is Mode.TRACKING:  # it just disappeared
        return replace(current, mode=Mode.LOST, lost_since=frame_idx, votes=()), "LOST"
    return search(current, frame_idx, candidates, cfg)


def search(current: TargetState, frame_idx: int, candidates: list[Candidate],
           cfg: StateConfig) -> tuple[TargetState, str]:
    """Target ID is gone: vote for the best-matching face, re-lock after enough votes."""
    allowed = [c for c in candidates if c.track_id != current.rejected_id]
    best = winner(allowed, cfg)
    votes = (current.votes + (best,))[-cfg.confirm_window:]
    if best is not None and votes.count(best) >= cfg.confirm_needed:
        return start(best), "RE-LOCKED"
    if best is not None:
        return replace(current, mode=Mode.CONFIRMING, votes=votes), ""

    waited = frame_idx - current.lost_since
    may_come_back = current.target_id is not None and waited < cfg.lost_frames
    mode = Mode.LOST if may_come_back else Mode.SEARCHING
    event = "SEARCHING" if mode is Mode.SEARCHING and current.mode is Mode.LOST else ""
    return replace(current, mode=mode, votes=votes), event
