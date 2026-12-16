"""Tests for gallery.py with FAKE embeddings (no camera, no model, runs in seconds)."""

import numpy as np

import gallery
import proposer

LANDMARKS = tuple(float(i) for i in range(10))
FRAME_SHAPE = (1080, 1920, 3)
CFG = gallery.GalleryConfig(
    min_conf=0.85, max_overlap=0.1, min_face_px=80, aspect_min=1.0, aspect_max=1.6,
    add_every=5, warmup=3, admit_sim=0.4, top_k=3, max_size=4, negative_max_size=2,
)

# Fake 3-number "embeddings". ME and ME_TOO point almost the same way (similarity ~0.99),
# STRANGER points a different way (similarity 0 with ME).
ME = np.array([1.0, 0.0, 0.0])
ME_TOO = np.array([0.99, 0.1, 0.0])
STRANGER = np.array([0.0, 1.0, 0.0])
BAD_FIRST = np.array([0.35, 0.0, 0.94])  # like the bad first frame: ~0.35 with ME


def face(x1: float = 100, y1: float = 100, w: float = 200, h: float = 250,
         conf: float = 0.93, landmarks: tuple[float, ...] | None = LANDMARKS
         ) -> proposer.Detection:
    return proposer.Detection(x1, y1, x1 + w, y1 + h, conf, 0, landmarks)


def filled(*vectors: np.ndarray, spacing: int = 5) -> gallery.Gallery:
    """A gallery that already holds these vectors, added `spacing` frames apart."""
    result = gallery.Gallery()
    for i, vec in enumerate(vectors):
        result, _ = gallery.try_add(result, vec, i * spacing, CFG)
    return result


# ---- iou ----------------------------------------------------------------------------

def test_iou_same_box_is_one_and_separate_boxes_are_zero() -> None:
    assert gallery.iou(face(), face()) == 1.0
    assert gallery.iou(face(x1=0), face(x1=1000)) == 0.0


# ---- clean_reason -------------------------------------------------------------------

def test_clean_face_has_no_reason() -> None:
    assert gallery.clean_reason(face(), [], FRAME_SHAPE, CFG) is None


def test_unclean_faces_name_the_rule_they_broke() -> None:
    cases = [
        (face(conf=0.84), [], "low conf"),
        (face(), [face(x1=120)], "overlap"),
        (face(w=50, h=60), [], "too small"),
        (face(w=300, h=200), [], "odd shape"),
        (face(x1=0), [], "at edge"),
        (face(landmarks=None), [], "no landmarks"),
    ]
    for det, others, expected in cases:
        assert gallery.clean_reason(det, others, FRAME_SHAPE, CFG) == expected


def test_far_away_other_face_is_not_an_overlap() -> None:
    assert gallery.clean_reason(face(), [face(x1=1000)], FRAME_SHAPE, CFG) is None


# ---- try_add ------------------------------------------------------------------------

def test_first_embedding_is_added() -> None:
    result, reason = gallery.try_add(gallery.Gallery(), ME, 0, CFG)
    assert reason == "added"
    assert len(result.positives) == 1


def test_try_add_never_changes_the_old_gallery() -> None:
    empty = gallery.Gallery()
    gallery.try_add(empty, ME, 0, CFG)
    assert empty.positives == ()


def test_frames_too_close_together_are_skipped() -> None:
    start, _ = gallery.try_add(gallery.Gallery(), ME, 0, CFG)
    result, reason = gallery.try_add(start, ME_TOO, 3, CFG)
    assert reason == "too soon"
    assert result is start


def test_stranger_is_refused_after_warmup() -> None:
    warm = filled(ME, ME_TOO, ME)
    result, reason = gallery.try_add(warm, STRANGER, 100, CFG)
    assert reason == "disagrees"
    assert len(result.positives) == 3


def test_bad_first_frame_is_dropped_when_warmup_fills() -> None:
    result = filled(BAD_FIRST, ME, ME_TOO)
    kept = [e.frame_idx for e in result.positives]
    assert kept == [5, 10]  # the frame-0 entry is gone


def test_good_warmup_keeps_everything() -> None:
    assert len(filled(ME, ME_TOO, ME).positives) == 3


def test_full_gallery_drops_the_oldest() -> None:
    result = filled(ME, ME_TOO, ME, ME_TOO, ME)  # max_size is 4
    assert [e.frame_idx for e in result.positives] == [5, 10, 15, 20]


# ---- similarity ---------------------------------------------------------------------

def test_similarity_of_empty_gallery_is_none() -> None:
    assert gallery.similarity(gallery.Gallery(), ME, CFG.top_k) is None


def test_similarity_is_mean_of_best_k() -> None:
    two_me_one_stranger = gallery.Gallery(positives=(
        gallery.Entry(ME, 0), gallery.Entry(ME, 5), gallery.Entry(STRANGER, 10),
    ))
    # best 2 scores for ME are 1.0 and 1.0, so the stranger entry is ignored
    assert np.isclose(gallery.similarity(two_me_one_stranger, ME, top_k=2) or 0.0, 1.0)


# ---- purge_since --------------------------------------------------------------------

def test_purge_since_removes_entries_from_that_frame_on() -> None:
    result = gallery.purge_since(filled(ME, ME_TOO, ME), 5)
    assert [e.frame_idx for e in result.positives] == [0]


def test_purge_since_also_removes_negatives_stored_after_a_swap() -> None:
    # After an undetected ID swap the REAL target is "the other person" and gets
    # stored as a negative. Undo must remove those too, or the search later
    # penalises the real target for looking like a "known other person".
    store = gallery.add_negative(gallery.Gallery(), STRANGER, 2, CFG)
    store = gallery.add_negative(store, ME, 8, CFG)  # stored after the swap at frame 5
    result = gallery.purge_since(store, 5)
    assert [e.frame_idx for e in result.negatives] == [2]


# ---- negatives ----------------------------------------------------------------------

def test_negative_gallery_is_capped_and_scored_by_best_match() -> None:
    result = gallery.Gallery()
    assert gallery.negative_similarity(result, STRANGER) is None
    for i in range(3):  # negative_max_size is 2
        result = gallery.add_negative(result, STRANGER, i, CFG)
    assert [e.frame_idx for e in result.negatives] == [1, 2]
    assert np.isclose(gallery.negative_similarity(result, STRANGER) or 0.0, 1.0)
