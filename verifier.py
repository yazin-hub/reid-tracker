"""verifier.py - Module 7: is the box we call "the target" still the target?

WHAT IT DOES
    ByteTrack (module 3) matches boxes by position only. When two faces cross, it can
    swap their IDs and the green box silently moves to the wrong person. While the
    state machine (state.py) is TRACKING, this module checks every frame and answers:
        OK      - looks like the target: safe to add this face to the gallery
        RISKY   - the target box overlaps another face: freeze the gallery, do not judge
                  (the crop may hold parts of TWO faces, so its score means nothing)
        SUSPECT - probably an ID switch: purge the gallery since crossing_started_at
                  (gallery.purge_since) and go back to searching
    Rules, in order:
      1. overlap > overlap_iou                        -> RISKY
      2. crossing just ended                          -> check NOW (most likely switch moment)
      3. otherwise check only every check_every frames (SFace is expensive)
      4. right after a crossing: another face beats the target box by rival_margin
                                                      -> SUSPECT at once
      5. score < drift_thresh on strikes_to_suspect checks in a row -> SUSPECT
         (one bad frame - blur, head turned - is not a switch)
    Every call returns a NEW VerifierState (nothing is changed in place).

INPUTS (per frame)
    target  : the target's Detection;  others : [(track_id, Detection)] for everyone else
    sim_of  : function(Detection) -> gallery score, or None when SFace cannot run
              (no landmarks / empty gallery). Faked in test_verifier.py.

OUTPUTS
    update(...) -> (new VerifierState, Verdict, rival track ID or None)

WHAT TO CHECK IF IT BREAKS
    - Always SUSPECT: drift_thresh too high for SFace -> print the scores, recalibrate.
    - Never SUSPECT on a real switch: was the gallery frozen during the crossing
      (polluted gallery scores the stranger high)? check_every too large?
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum

import gallery  # module 6: iou()
import proposer  # module 2: Detection

SimFn = Callable[[proposer.Detection], float | None]


class Verdict(Enum):
    OK = "OK"
    RISKY = "RISKY"
    SUSPECT = "SUSPECT"


@dataclass(frozen=True)
class VerifierConfig:
    check_every: int         # normal check every N frames (cost control)
    drift_thresh: float      # gallery score below this = "doesn't look like the target"
    strikes_to_suspect: int  # this many low checks in a row = switch
    overlap_iou: float       # target overlapping another face above this = crossing
    rival_margin: float      # another face beating the target box by this = switch

    @classmethod
    def from_config(cls, config: dict) -> "VerifierConfig":
        return cls(
            check_every=config["verify_every"],
            drift_thresh=config["drift_thresh"],
            strikes_to_suspect=config["strikes_to_suspect"],
            overlap_iou=config["gallery_max_overlap"],  # same rule as "clean crop"
            rival_margin=config["rival_margin"],
        )


@dataclass(frozen=True)
class VerifierState:
    strikes: int = 0
    in_crossing: bool = False
    crossing_started_at: int = -1  # first overlap frame: purge the gallery from here
    force_check: bool = False      # a crossing just ended: check on the next frame
    last_sim: float | None = None  # for the overlay


def update(current: VerifierState, frame_idx: int, target: proposer.Detection,
           others: list[tuple[int, proposer.Detection]], sim_of: SimFn,
           cfg: VerifierConfig) -> tuple[VerifierState, Verdict, int | None]:
    """One frame of checking. Returns (new state, verdict, rival track ID or None)."""
    # 1) Crossing: the crop may hold two faces, so neither judge nor store.
    overlap = max((gallery.iou(target, det) for _, det in others), default=0.0)
    if overlap > cfg.overlap_iou:
        started = current.crossing_started_at if current.in_crossing else frame_idx
        return replace(current, in_crossing=True, crossing_started_at=started), \
            Verdict.RISKY, None

    # 2) + 3) Check now if a crossing just ended, otherwise only every N-th frame.
    forced = current.in_crossing or current.force_check
    current = replace(current, in_crossing=False, force_check=False)
    if not forced and frame_idx % cfg.check_every != 0:
        return current, Verdict.OK, None

    sim = sim_of(target)
    if sim is None:  # SFace could not run: no evidence; keep a pending forced check
        return replace(current, force_check=forced), Verdict.OK, None
    current = replace(current, last_sim=sim)

    # 4) Right after a crossing: does someone ELSE look more like the target?
    if forced:
        rival = find_rival(sim, others, sim_of, cfg)
        if rival is not None:
            return replace(current, strikes=0), Verdict.SUSPECT, rival

    # 5) Strike counter.
    strikes = current.strikes + 1 if sim < cfg.drift_thresh else 0
    if strikes >= cfg.strikes_to_suspect:
        return replace(current, strikes=0), Verdict.SUSPECT, None
    return replace(current, strikes=strikes), Verdict.OK, None


def find_rival(target_sim: float, others: list[tuple[int, proposer.Detection]],
               sim_of: SimFn, cfg: VerifierConfig) -> int | None:
    """Track ID of another face that matches the gallery clearly better, else None."""
    for track_id, det in others:
        rival_sim = sim_of(det)
        if rival_sim is not None and rival_sim > target_sim + cfg.rival_margin:
            return track_id
    return None
