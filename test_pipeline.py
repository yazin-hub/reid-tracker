"""Tests for pipeline.py's small helpers (no camera, no model)."""

import numpy as np

import pipeline
import render
import state
import tracker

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
