"""Tests for drone_eval.py: our own class-agnostic drone scoring (IoU, P, R, small R, AP50)."""

import pytest

from drone_eval import Box, Pred, evaluate, iou, is_small, match_image, yolo_line_to_box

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
