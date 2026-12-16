"""Tests for pipeline.py's small helpers (no camera, no model)."""

import numpy as np

import pipeline
import render
import state
import tracker
from state import Mode

PHONE_FRAME = np.zeros((1920, 1080, 3), dtype=np.uint8)
SMALL_FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
FACE = tracker.Track(500, 500, 540, 550, track_id=14, conf=0.9)  # a 40x50 street face


def test_tall_video_is_shrunk_to_fit_and_small_video_is_not_enlarged() -> None:
    assert render.fit_scale(PHONE_FRAME, 850) == 850 / 1920
    assert render.fit_scale(SMALL_FRAME, 850) == 1.0


def test_click_inside_the_box_picks_it() -> None:
    # Screen is half size: video pixel (520, 525) is screen pixel (260, 262).
    assert pipeline.pick_face([FACE], (260, 262), 0.5) == 14


def test_click_just_next_to_a_small_face_still_picks_it() -> None:
    # Face centre on screen = (260, 262); click 20 screen px to the right.
    assert pipeline.pick_face([FACE], (280, 262), 0.5) == 14


def test_click_far_from_every_face_picks_nothing() -> None:
    assert pipeline.pick_face([FACE], (600, 600), 0.5) is None


def test_clicking_the_same_face_keeps_the_gallery() -> None:
    world = pipeline.World(target=state.start(14))
    assert pipeline.new_target(world, 14) is world


def test_clicking_another_face_starts_an_empty_gallery() -> None:
    world = pipeline.World(target=state.start(14))
    fresh = pipeline.new_target(world, 20)
    assert fresh.target.target_id == 20
    assert fresh.store.positives == ()


# ---- web page (face preview) ------------------------------------------------------------

def test_web_status_has_what_the_face_page_shows() -> None:
    rec = render.FrameRecord(frame_idx=45, seconds=1.5, mode=Mode.TRACKING, target_id=3,
                             verdict="OK", target_score=0.8412, best_other_id=5,
                             best_other_score=0.21, gallery=7, negatives=2, event="RE-LOCKED")
    status = pipeline.web_status(rec, face_count=2, fps=30.0)
    assert status == {"page": 45, "seconds": 1.5, "state": "TRACKING", "target_id": 3,
                      "verdict": "OK", "score": 0.84, "other_id": 5, "other_score": 0.21,
                      "faces": 2, "gallery": 7, "negatives": 2, "event": "RE-LOCKED",
                      "video_fps": 30.0}


def test_web_status_without_scores_sends_none() -> None:
    rec = render.FrameRecord(frame_idx=0, seconds=0.0, mode=Mode.IDLE, target_id=None,
                             verdict="-", target_score=None, best_other_id=None,
                             best_other_score=None, gallery=0, negatives=0, event="")
    status = pipeline.web_status(rec, face_count=0, fps=25.0)
    assert status["score"] is None and status["other_score"] is None
    assert status["state"] == "IDLE"


def test_web_click_is_judged_on_the_picture_that_was_clicked() -> None:
    world = pipeline.World()
    clicked = ([tracker.Track(100, 100, 200, 200, track_id=7, conf=0.9)], 0.5)  # tracks + scale of the clicked picture
    picked = pipeline.web_click(world, (75.0, 75.0), clicked)  # screen point = 150,150 in frame
    assert picked.target.target_id == 7


def test_web_click_without_a_picture_changes_nothing() -> None:
    world = pipeline.World()
    assert pipeline.web_click(world, (10.0, 10.0), None) is world
