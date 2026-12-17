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


# ---- re-lock needs enough memory (look-alike found 2026-12-17: brother, late click) --------

def _searching(views: int) -> pipeline.World:
    import gallery
    store = gallery.Gallery(positives=tuple(
        gallery.Entry(np.array([1.0, 0.0, 0.0]), i) for i in range(views)))
    return pipeline.World(target=state.TargetState(mode=Mode.SEARCHING, target_id=1,
                                                    lost_since=0), store=store)


def _search_for(world: pipeline.World, min_views: int) -> list[str]:
    """Five frames with one face that matches the gallery perfectly."""
    import proposer
    settings = pipeline.Settings.from_config({**proposer.load_config(),
                                              "relock_min_views": min_views})
    det = proposer.Detection(500, 500, 600, 620, 0.95, 0)
    events = []
    for frame_idx in range(100, 105):
        world, event = pipeline.process(world, [(7, det)], {7}, SMALL_FRAME, frame_idx,
                                        settings, lambda _d: np.array([1.0, 0.0, 0.0]))
        events.append(event)
    return events


def test_a_small_memory_never_relocks_even_on_a_perfect_match() -> None:
    assert "RE-LOCKED" not in _search_for(_searching(views=9), min_views=20)


def test_a_full_memory_relocks_as_before() -> None:
    assert "RE-LOCKED" in _search_for(_searching(views=25), min_views=20)


def test_the_minimum_comes_from_the_config() -> None:
    import proposer
    assert state.StateConfig.from_config(proposer.load_config()).min_views == 15


# ---- window pacing: wait only the time that is left (it waited a whole frame before) -------

def test_window_waits_only_the_time_left_for_this_frame() -> None:
    # frame due at 1.000 s, now 0.990 s -> 10 ms left
    assert pipeline.window_wait_ms(started=0.0, seconds=1.0, now=0.990, fallback=33) == 10


def test_window_never_blocks_when_behind() -> None:
    # behind schedule: still 1 ms, so keys and clicks are read every frame
    assert pipeline.window_wait_ms(started=0.0, seconds=1.0, now=1.5, fallback=33) == 1


def test_camera_keeps_the_fixed_delay() -> None:
    assert pipeline.window_wait_ms(started=None, seconds=1.0, now=1.5, fallback=1) == 1


# ---- say WHY it waits: "memory too small" (asked 2026-12-17) -------------------------------

def test_searching_with_a_small_memory_says_click_again() -> None:
    world = _searching(views=3)
    assert pipeline.verdict_text(world, min_views=20) == "MEMORY TOO SMALL (3/20) - click again"


def test_searching_with_enough_memory_says_nothing_special() -> None:
    assert pipeline.verdict_text(_searching(views=25), min_views=20) == "-"


def test_tracking_with_a_small_memory_is_not_flagged() -> None:
    # while he is visible the memory is still growing: only searching needs the warning
    world = pipeline.World(target=state.start(1), store=_searching(views=3).store)
    assert "MEMORY" not in pipeline.verdict_text(world, min_views=20)


def test_the_record_carries_the_warning_to_the_banner_and_page() -> None:
    rec = pipeline.make_record(_searching(views=3), 10, 0.3, {}, "", min_views=20)
    assert rec.verdict == "MEMORY TOO SMALL (3/20) - click again"
