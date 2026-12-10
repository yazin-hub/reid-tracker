"""Tests for drone_eval.py: our own class-agnostic drone scoring (IoU, P, R, small R, AP50)."""

import pytest

from drone_eval import (
    Box,
    Pred,
    evaluate,
    image_key,
    image_keys_from_list,
    iou,
    is_small,
    label_text_to_boxes,
    match_image,
    match_pairs,
    recall_by_size,
    score_sets,
    scores_table,
    size_bucket,
    yolo_line_to_box,
)

# ---------- IoU: the numbers worked out by hand in the session ----------


def test_iou_identical_boxes_is_one():
    assert iou(Box(0, 0, 10, 10), Box(0, 0, 10, 10)) == 1.0


def test_iou_disjoint_boxes_is_zero():
    assert iou(Box(0, 0, 10, 10), Box(20, 0, 30, 10)) == 0.0


def test_iou_touching_edges_is_zero():
    assert iou(Box(0, 0, 10, 10), Box(10, 0, 20, 10)) == 0.0


@pytest.mark.parametrize("shift, expected", [(5, 50 / 150), (2, 80 / 120)])
def test_iou_shifted_ten_px_box(shift, expected):
    assert iou(Box(0, 0, 10, 10), Box(shift, 0, 10 + shift, 10)) == pytest.approx(expected)


def test_iou_zero_area_box_is_zero_not_crash():
    assert iou(Box(5, 5, 5, 5), Box(5, 5, 5, 5)) == 0.0


# ---------- YOLO label line -> pixel box, small-drone rule ----------


def test_yolo_line_to_box_uses_image_size():
    # centre (0.5, 0.5), size (0.1, 0.2) on a 100 x 50 image
    b = yolo_line_to_box("0 0.5 0.5 0.1 0.2", 100, 50)
    assert (b.x1, b.y1, b.x2, b.y2) == pytest.approx((45, 20, 55, 30))  # floats: approx


def test_yolo_line_to_box_rejects_wrong_field_count():
    with pytest.raises(ValueError, match="5"):
        yolo_line_to_box("0 0.5 0.5 0.1", 100, 100)


@pytest.mark.parametrize("side, small", [(31, True), (32, False), (100, False)])
def test_is_small_uses_sqrt_area_below_32(side, small):
    assert is_small(Box(0, 0, side, side)) is small


# ---------- matching one image ----------


def test_match_one_hit_one_false_alarm():
    gts = [Box(0, 0, 10, 10)]
    preds = [Pred(Box(0, 0, 10, 10), 0.9), Pred(Box(50, 50, 60, 60), 0.8)]
    hits, found = match_image(gts, preds)
    assert hits == [(0.9, True), (0.8, False)]
    assert found == [True]


def test_match_duplicate_on_same_drone_counts_once():
    gts = [Box(0, 0, 10, 10)]
    preds = [Pred(Box(1, 0, 11, 10), 0.6), Pred(Box(0, 0, 10, 10), 0.9)]
    hits, found = match_image(gts, preds)
    # highest confidence claims the drone first; the second box is a false alarm
    assert hits == [(0.9, True), (0.6, False)]
    assert found == [True]


def test_match_shifted_five_px_is_a_miss():
    hits, found = match_image([Box(0, 0, 10, 10)], [Pred(Box(5, 0, 15, 10), 0.9)])
    assert hits == [(0.9, False)]
    assert found == [False]


def test_match_background_image_only_false_alarms():
    hits, found = match_image([], [Pred(Box(0, 0, 5, 5), 0.7)])
    assert hits == [(0.7, False)]
    assert found == []


# ---------- whole-dataset scores ----------


def _image(gts, preds):
    return (gts, preds)


def test_evaluate_perfect():
    s = evaluate([_image([Box(0, 0, 10, 10)], [Pred(Box(0, 0, 10, 10), 0.9)])])
    assert (s.precision, s.recall, s.ap50) == (1.0, 1.0, 1.0)
    assert s.small_recall == 1.0 and s.n_small == 1


def test_evaluate_conf_threshold_drops_weak_boxes_for_p_and_r():
    images = [_image([Box(0, 0, 10, 10)], [Pred(Box(0, 0, 10, 10), 0.1)])]
    s = evaluate(images, conf=0.25)
    assert (s.recall, s.precision, s.n_pred) == (0.0, 0.0, 0)
    assert s.ap50 == 1.0  # AP uses every box, sorted by confidence


def test_evaluate_ap50_false_alarm_ranked_above_hit_halves_ap():
    images = [
        _image([Box(0, 0, 10, 10)], [Pred(Box(0, 0, 10, 10), 0.5)]),
        _image([], [Pred(Box(0, 0, 10, 10), 0.9)]),
    ]
    s = evaluate(images, conf=0.0)
    assert s.ap50 == pytest.approx(0.5)
    assert (s.precision, s.recall) == (0.5, 1.0)


def test_evaluate_small_recall_counts_only_small_drones():
    big, small = Box(0, 0, 100, 100), Box(200, 200, 210, 210)
    s = evaluate([_image([big, small], [Pred(big, 0.9)])])
    assert s.recall == 0.5
    assert s.small_recall == 0.0 and s.n_small == 1


def test_evaluate_no_small_drones_gives_none():
    s = evaluate([_image([Box(0, 0, 100, 100)], [])])
    assert s.small_recall is None


def test_evaluate_no_drones_at_all():
    s = evaluate([_image([], [])])
    assert (s.recall, s.ap50, s.n_gt) == (0.0, 0.0, 0)


# ---------- helpers for the baseline job ----------


def test_label_text_to_boxes_handles_empty_and_multi_line():
    assert label_text_to_boxes("", 100, 100) == []
    boxes = label_text_to_boxes("0 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n", 100, 100)
    assert len(boxes) == 2


def test_image_keys_from_list_keeps_the_split():
    # val and test BOTH have 00001.jpg, so the key must include the split
    text = "./images/val/00001.jpg\n./images/test/00001.jpg\n\n"
    assert image_keys_from_list(text) == {"val/00001", "test/00001"}


def test_image_key_from_path():
    assert image_key("/data/dut-yolo/images/test/00042.jpg") == "test/00042"


def test_score_sets_scores_each_named_subset():
    drone = Box(0, 0, 10, 10)
    gts = {"a": [drone], "b": [drone]}
    preds = {"a": [Pred(drone, 0.9)], "b": []}  # found in a, missed in b
    out = score_sets(gts, preds, {"all": {"a", "b"}, "clean": {"a"}})
    assert out["all"].recall == 0.5
    assert out["clean"].recall == 1.0


def test_score_sets_image_without_predictions_counts_as_empty():
    gts = {"a": [Box(0, 0, 10, 10)]}
    out = score_sets(gts, {}, {"all": {"a"}})
    assert out["all"].recall == 0.0


def test_score_sets_rejects_unknown_stem():
    with pytest.raises(KeyError, match="zzz"):
        score_sets({"a": []}, {}, {"all": {"a", "zzz"}})


def test_scores_table_one_row_per_model_and_set():
    s = {"precision": 0.5, "recall": 0.25, "small_recall": None, "ap50": 0.125,
         "n_gt": 8, "n_small": 0, "n_pred": 4, "tp": 2}
    table = scores_table({"yolo26n.pt": {"val": s}})
    lines = table.splitlines()
    assert lines[0].startswith("| model | set |")
    assert lines[2] == "| yolo26n.pt | val | 0.125 | 0.500 | 0.250 | - | 8 | 0 |"


# ---------- size groups (for fair comparisons and charts) ----------


@pytest.mark.parametrize("side, bucket", [(31, "small"), (32, "medium"), (95, "medium"),
                                          (96, "large")])
def test_size_bucket_coco_lines(side, bucket):
    assert size_bucket(Box(0, 0, side, side)) == bucket


def test_recall_by_size_counts_found_and_total_per_group():
    small, big = Box(0, 0, 10, 10), Box(100, 100, 300, 300)
    images = [([small, big], [Pred(big, 0.9)]), ([small], [Pred(small, 0.1)])]
    out = recall_by_size(images, conf=0.25)  # the 0.1 box is below the threshold
    assert out == {"small": (0, 2), "medium": (0, 0), "large": (1, 1)}


def test_match_pairs_returns_which_box_hit():
    drone = Box(0, 0, 10, 10)
    good, bad = Pred(drone, 0.5), Pred(Box(50, 50, 60, 60), 0.9)
    pairs, found = match_pairs([drone], [good, bad])
    assert pairs == [(bad, False), (good, True)]  # highest confidence first
    assert found == [True]
