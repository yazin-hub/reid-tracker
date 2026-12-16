"""Tests for drone_datacheck.py: label sanity checks and the cross-dataset twin check."""

import cv2
import numpy as np

from drone_datacheck import hash_folder, label_jumps, models_disagree_with_label
from drone_eval import Box, Pred

# ---------- label jumps (labels alone, every frame of a clip) ----------


def test_label_jumps_flags_a_box_that_teleports_and_comes_back():
    rects = [[100, 100, 20, 20]] * 5
    rects[2] = [900, 500, 20, 20]  # one frame far away, then back: a labelling glitch
    exist = [1] * 5
    assert label_jumps(rects, exist, factor=5) == [2, 3]


def test_label_jumps_ignores_smooth_motion_and_absent_frames():
    rects = [[100 + 5 * i, 100, 20, 20] for i in range(5)]
    exist = [1, 1, 0, 1, 1]
    rects[2] = []
    assert label_jumps(rects, exist, factor=5) == []


# ---------- models vs label (sampled frames) ----------

GT = Box(100, 100, 120, 120)
ELSEWHERE = Box(500, 500, 530, 520)


def _agree(box, conf=0.8):
    return {m: [Pred(box, conf)] for m in ("a", "b", "c")}


def test_all_models_agree_elsewhere_is_suspicious():
    assert models_disagree_with_label([GT], _agree(ELSEWHERE), conf=0.5)


def test_models_on_the_label_is_fine():
    assert not models_disagree_with_label([GT], _agree(GT), conf=0.5)


def test_one_model_missing_is_not_enough():
    preds = _agree(ELSEWHERE)
    preds["c"] = []
    assert not models_disagree_with_label([GT], preds, conf=0.5)


def test_models_agree_on_empty_frame_is_suspicious():
    # label says "no drone", all three confidently see the same object: maybe a missed label
    assert models_disagree_with_label([], _agree(ELSEWHERE), conf=0.5)


def test_low_confidence_boxes_ignored():
    assert not models_disagree_with_label([GT], _agree(ELSEWHERE, conf=0.3), conf=0.5)


# ---------- twin check ----------


def test_hash_folder_same_picture_same_hash(tmp_path):
    img = np.tile(np.arange(64, dtype=np.uint8), (48, 1))
    cv2.imwrite(str(tmp_path / "a.jpg"), cv2.merge([img] * 3))
    cv2.imwrite(str(tmp_path / "b.jpg"), cv2.merge([img] * 3))
    cv2.imwrite(str(tmp_path / "c.jpg"), cv2.merge([img[:, ::-1]] * 3))  # mirrored
    stems, hashes = hash_folder(tmp_path)
    assert stems == ["a", "b", "c"]
    assert hashes[0] == hashes[1] != hashes[2]
