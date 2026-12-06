"""Tests for verifier.py with FAKE scores: no camera, no model.

`sim_of` stands in for "SFace the box, then score it against the gallery". Here it
just looks the box up in a dict, so each test decides exactly who scores what.
"""

from collections.abc import Callable

import proposer
import verifier
from verifier import Verdict, VerifierState

CFG = verifier.VerifierConfig(
    check_every=1, drift_thresh=0.40, strikes_to_suspect=3,
    overlap_iou=0.10, rival_margin=0.05,
)
OTHER_ID = 2


def box(x1: float) -> proposer.Detection:
    return proposer.Detection(x1, 100, x1 + 100, 300, 0.9, 0)


TARGET = box(100)
FAR = box(400)      # no overlap with TARGET
OVERLAP = box(150)  # half on top of TARGET -> crossing


def scores(table: dict[proposer.Detection, float | None]
           ) -> Callable[[proposer.Detection], float | None]:
    return lambda det: table[det]


def run(cfg: verifier.VerifierConfig, frames: list[tuple[int, proposer.Detection]],
        sim_of: Callable[[proposer.Detection], float | None]
        ) -> tuple[VerifierState, list[Verdict], list[int | None]]:
    """frames = (frame_idx, where the other person is). Returns final state, verdicts, rivals."""
    current = VerifierState()
    verdicts, rivals = [], []
    for frame_idx, other in frames:
        current, verdict, rival = verifier.update(
            current, frame_idx, TARGET, [(OTHER_ID, other)], sim_of, cfg)
        verdicts.append(verdict)
        rivals.append(rival)
    return current, verdicts, rivals


# ---- normal tracking ------------------------------------------------------------------

def test_stays_ok_when_the_target_matches() -> None:
    _, verdicts, _ = run(CFG, [(f, FAR) for f in range(20)],
                         scores({TARGET: 0.8, FAR: 0.2}))
    assert set(verdicts) == {Verdict.OK}


def test_single_bad_frame_is_not_a_switch() -> None:
    table: dict[proposer.Detection, float | None] = {TARGET: 0.8, FAR: 0.2}
    current = VerifierState()
    verdicts = []
    for frame_idx, target_score in enumerate([0.8, 0.3, 0.8, 0.3, 0.8]):  # blurry frames
        table[TARGET] = target_score
        current, verdict, _ = verifier.update(
            current, frame_idx, TARGET, [(OTHER_ID, FAR)], scores(table), CFG)
        verdicts.append(verdict)
    assert set(verdicts) == {Verdict.OK}
    assert current.strikes == 0  # every good frame resets the count


def test_sustained_low_score_becomes_suspect() -> None:
    current, verdicts, _ = run(CFG, [(f, FAR) for f in range(3)],
                               scores({TARGET: 0.2, FAR: 0.2}))
    assert verdicts == [Verdict.OK, Verdict.OK, Verdict.SUSPECT]
    assert current.strikes == 0  # reset after raising the alarm


def test_no_face_numbers_means_no_judgement() -> None:
    # e.g. face turned away: no landmarks, so SFace cannot run -> no strike either way
    current, verdicts, _ = run(CFG, [(f, FAR) for f in range(5)],
                               scores({TARGET: None, FAR: 0.2}))
    assert set(verdicts) == {Verdict.OK}
    assert current.strikes == 0


def test_only_checks_every_nth_frame() -> None:
    calls: list[proposer.Detection] = []

    def counting(det: proposer.Detection) -> float | None:
        calls.append(det)
        return 0.8

    every_5 = verifier.VerifierConfig(5, 0.40, 3, 0.10, 0.05)
    run(every_5, [(f, FAR) for f in range(10)], counting)
    assert len(calls) == 2  # frames 0 and 5 only: SFace is expensive


# ---- crossings ------------------------------------------------------------------------

def test_overlap_is_risky_and_remembers_when_it_started() -> None:
    current, verdicts, _ = run(CFG, [(7, OVERLAP), (8, OVERLAP), (9, OVERLAP)],
                               scores({TARGET: 0.8, OVERLAP: 0.2}))
    assert verdicts == [Verdict.RISKY] * 3
    assert current.crossing_started_at == 7  # first overlap frame, for purge_since


def test_switch_during_crossing_is_caught_right_after() -> None:
    # IDs swapped during the crossing: the target box now holds the stranger (0.3)
    # and the other ID holds the real target (0.8).
    rare = verifier.VerifierConfig(100, 0.40, 3, 0.10, 0.05)  # only a forced check can catch it
    _, verdicts, rivals = run(rare, [(1, OVERLAP), (2, OVERLAP), (3, FAR)],
                              scores({TARGET: 0.3, OVERLAP: 0.3, FAR: 0.8}))
    assert verdicts == [Verdict.RISKY, Verdict.RISKY, Verdict.SUSPECT]
    assert rivals[-1] == OTHER_ID


def test_forced_check_waits_for_a_readable_face() -> None:
    # Crossing ends but the face is turned away (None): the rival check must still
    # happen on the first frame SFace can read, not be forgotten.
    rare = verifier.VerifierConfig(100, 0.40, 3, 0.10, 0.05)
    table: dict[proposer.Detection, float | None] = {TARGET: 0.3, OVERLAP: 0.3, FAR: 0.8}
    current = VerifierState()
    verdicts = []
    for frame_idx, other, target_score in [(1, OVERLAP, 0.3), (2, FAR, None), (3, FAR, 0.3)]:
        table[TARGET] = target_score
        current, verdict, _ = verifier.update(
            current, frame_idx, TARGET, [(OTHER_ID, other)], scores(table), rare)
        verdicts.append(verdict)
    assert verdicts == [Verdict.RISKY, Verdict.OK, Verdict.SUSPECT]


def test_clean_crossing_ends_ok() -> None:
    rare = verifier.VerifierConfig(100, 0.40, 3, 0.10, 0.05)
    current, verdicts, rivals = run(rare, [(1, OVERLAP), (2, FAR), (3, FAR)],
                                    scores({TARGET: 0.8, OVERLAP: 0.2, FAR: 0.2}))
    assert verdicts == [Verdict.RISKY, Verdict.OK, Verdict.OK]
    assert rivals == [None, None, None]
    assert not current.in_crossing
