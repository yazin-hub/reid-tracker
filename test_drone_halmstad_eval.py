"""Tests for drone_halmstad_eval.py: Halmstad test scoring (by distance + distractor alarms)."""

import pytest

from drone_eval import Box, Pred
from drone_halmstad_eval import (
    LOOSE_IOU,
    distractor_alarms,
    drone_scores_by_distance,
    other_line_to_box,
    read_meta,
    video_of,
)

DRONE = Box(100, 100, 120, 120)
BIRD = Box(300, 300, 320, 315)
FAR = Box(500, 50, 510, 60)


def test_video_of_strips_split_and_frame():
    assert video_of("test/V_DRONE_017_0030") == "V_DRONE_017"


def test_read_meta_from_recipe_test_rows_only():
    recipe = ("split,video,class,distance,frame\n"
              "train,V_DRONE_001,DRONE,CLOSE,0\n"
              "test,V_DRONE_009,DRONE,DISTANT,0\ntest,V_DRONE_009,DRONE,DISTANT,30\n"
              "test,V_BIRD_004,BIRD,MEDIUM,0\n")
    assert read_meta(recipe) == {"V_DRONE_009": ("DRONE", "DISTANT"),
                                 "V_BIRD_004": ("BIRD", "MEDIUM")}


def test_other_line_to_box_reads_class_and_pixels():
    cls, box = other_line_to_box("BIRD 0.5 0.5 0.1 0.2", 640, 512)
    assert cls == "BIRD" and box == pytest.approx(Box(288, 204.8, 352, 307.2))


def test_drone_scores_by_distance_only_drone_videos_split_by_distance():
    meta = {"V_DRONE_001": ("DRONE", "CLOSE"), "V_DRONE_002": ("DRONE", "DISTANT"),
            "V_BIRD_001": ("BIRD", "CLOSE")}
    gts = {"test/V_DRONE_001_0000": [DRONE], "test/V_DRONE_002_0000": [DRONE],
           "test/V_BIRD_001_0000": []}
    preds = {"test/V_DRONE_001_0000": [Pred(DRONE, 0.9)],   # close drone found
             "test/V_DRONE_002_0000": [Pred(FAR, 0.9)]}     # distant drone missed
    s = drone_scores_by_distance(gts, preds, meta, conf=0.25)
    assert s["CLOSE"].recall == 1.0 and s["DISTANT"].recall == 0.0
    assert s["all"].n_gt == 2 and set(s) == {"CLOSE", "DISTANT", "all"}


def test_loose_label_tight_prediction_missed_at_05_found_at_loose_iou():
    """Halmstad: label ~3.8x the drone's area; the model boxes the drone tightly inside it."""
    meta = {"V_DRONE_001": ("DRONE", "MEDIUM")}
    label, tight = Box(100, 100, 140, 140), Box(110, 110, 130, 130)   # IoU = 400/1600 = 0.25
    gts, preds = {"test/V_DRONE_001_0000": [label]}, {"test/V_DRONE_001_0000": [Pred(tight, .9)]}
    assert drone_scores_by_distance(gts, preds, meta, conf=0.25)["all"].recall == 0.0
    assert drone_scores_by_distance(gts, preds, meta, 0.25, LOOSE_IOU)["all"].recall == 1.0


def test_distractor_alarms_counts_frames_and_hits_on_the_object():
    meta = {"V_BIRD_001": ("BIRD", "CLOSE"), "V_AIRPLANE_001": ("AIRPLANE", "FAR"),
            "V_DRONE_001": ("DRONE", "CLOSE")}
    keys = ["test/V_BIRD_001_0000", "test/V_BIRD_001_0030", "test/V_AIRPLANE_001_0000",
            "test/V_DRONE_001_0000"]
    others = {"test/V_BIRD_001_0000": [("BIRD", BIRD)], "test/V_BIRD_001_0030": [("BIRD", BIRD)]}
    preds = {"test/V_BIRD_001_0000": [Pred(BIRD, 0.8)],            # the bird called a drone
             "test/V_BIRD_001_0030": [Pred(FAR, 0.1)],             # below threshold: ignored
             "test/V_AIRPLANE_001_0000": [Pred(FAR, 0.6)],         # random box, not the plane
             "test/V_DRONE_001_0000": [Pred(DRONE, 0.9)]}          # drone video: not counted
    out = distractor_alarms(keys, preds, others, meta, conf=0.25)
    assert out["BIRD"] == {"frames": 2, "frames_with_alarm": 1, "share": 0.5, "alarms": 1,
                           "on_object": 1}
    assert out["AIRPLANE"] == {"frames": 1, "frames_with_alarm": 1, "share": 1.0, "alarms": 1,
                               "on_object": 0}
    assert "DRONE" not in out
