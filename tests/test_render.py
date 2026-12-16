"""Tests for render.py (module 8): overlay colours, drawing, CSV rows, snapshots.
No camera, no model: a black test image and hand-made records."""

import numpy as np

import proposer
import render
from state import Mode

BLACK = np.zeros((400, 600, 3), dtype=np.uint8)
FACE = proposer.Detection(100, 100, 200, 220, 0.9, 0)


def record(mode: Mode = Mode.TRACKING, verdict: str = "OK", event: str = "",
           target_score: float | None = 0.876) -> render.FrameRecord:
    return render.FrameRecord(
        frame_idx=379, seconds=12.63, mode=mode, target_id=1, verdict=verdict,
        target_score=target_score, best_other_id=None, best_other_score=None,
        gallery=30, negatives=0, event=event)


# ---- colours --------------------------------------------------------------------------

def test_each_state_has_its_own_banner_colour() -> None:
    assert render.banner_color(record(Mode.TRACKING)) == render.GREEN
    assert render.banner_color(record(Mode.LOST)) == render.ORANGE
    assert render.banner_color(record(Mode.SEARCHING)) == render.ORANGE
    assert render.banner_color(record(Mode.CONFIRMING)) == render.YELLOW
    assert render.banner_color(record(Mode.IDLE)) == render.GREY


def test_suspect_and_risky_override_the_state_colour() -> None:
    assert render.banner_color(record(verdict="SUSPECT")) == render.RED
    assert render.banner_color(record(verdict="RISKY")) == render.YELLOW


# ---- drawing ----------------------------------------------------------------------------

def test_overlay_returns_a_new_image_and_leaves_the_frame_untouched() -> None:
    frame = BLACK.copy()
    labels = [render.FaceLabel(1, FACE, 0.88, is_target=True)]
    out = render.draw_overlay(frame, labels, record(), scale=1.0)
    assert out is not frame
    assert out.shape == frame.shape
    assert not frame.any()  # still all black: the input was not drawn on


def test_target_box_is_green_and_other_boxes_are_not() -> None:
    other = proposer.Detection(300, 100, 400, 220, 0.9, 0)
    labels = [render.FaceLabel(1, FACE, 0.88, is_target=True),
              render.FaceLabel(2, other, 0.12, is_target=False)]
    out = render.draw_overlay(BLACK, labels, record(), scale=1.0)
    assert tuple(out[160, 100]) == render.GREEN      # left edge of the target box
    assert tuple(out[160, 300]) != render.GREEN      # left edge of the other box


def test_overlay_is_drawn_on_the_shrunk_picture() -> None:
    out = render.draw_overlay(BLACK, [], record(), scale=0.5)
    assert out.shape == (200, 300, 3)


# ---- CSV log -----------------------------------------------------------------------------

def test_csv_row_has_one_value_per_header_column() -> None:
    assert len(render.to_row(record())) == len(render.CSV_HEADER)


def test_csv_row_rounds_scores_and_leaves_missing_values_empty() -> None:
    row = dict(zip(render.CSV_HEADER, render.to_row(record(target_score=None)), strict=True))
    assert row["mode"] == "TRACKING"
    assert row["target_score"] == ""          # None -> empty cell, not "None"
    assert row["seconds"] == "12.63"
    row = dict(zip(render.CSV_HEADER, render.to_row(record()), strict=True))
    assert row["target_score"] == "0.876"


# ---- snapshots ----------------------------------------------------------------------------

def test_snapshots_only_on_the_events_worth_looking_at() -> None:
    assert render.should_snapshot("RE-LOCKED")
    assert render.should_snapshot("SUSPECT (rival ID 2)")
    assert render.should_snapshot("LOST")
    assert not render.should_snapshot("")
    assert not render.should_snapshot("SEARCHING")


def test_snapshot_name_is_a_safe_sortable_file_name() -> None:
    assert render.snapshot_name(379, "SUSPECT (rival ID 2)") == "frame000379_SUSPECT_rival_ID_2.jpg"
