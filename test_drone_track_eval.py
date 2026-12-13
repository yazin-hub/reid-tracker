"""test_drone_track_eval.py - tests for drone_track_eval.py (score tracking with labels).

Every frame gets ONE verdict, from the true label and our TARGET box:
    correct      drone there, our target box is on it
    wrong        our target box is on something else (or there is no drone)
    missed       drone there, but we show no target box (LOST / SEARCHING)
    empty_ok     no drone, no target box
Plus a detector-only number: frames where ANY box was on the drone.

Run:  .venv/bin/python -m pytest test_drone_track_eval.py -q
"""

import drone_track_eval as ev

GT = [100.0, 100.0, 40.0, 40.0]   # x, y, w, h  -> box 100..140


def box(frame: int, x1: float, y1: float, target: bool = True) -> dict:
    """A boxes.csv row (strings, like csv.DictReader gives them), 40 px box."""
    return {"frame": str(frame), "x1": str(x1), "y1": str(y1), "x2": str(x1 + 40),
            "y2": str(y1 + 40), "is_target": str(target)}


def test_target_on_the_drone_is_correct():
    label = {"exist": [1], "gt_rect": [GT]}
    assert ev.frame_verdicts(label, [box(0, 102, 101)]) == ["correct"]


def test_target_somewhere_else_is_wrong():
    label = {"exist": [1], "gt_rect": [GT]}
    assert ev.frame_verdicts(label, [box(0, 600, 400)]) == ["wrong"]


def test_target_box_when_no_drone_is_wrong():
    label = {"exist": [0], "gt_rect": [[]]}
    assert ev.frame_verdicts(label, [box(0, 600, 400)]) == ["wrong"]


def test_no_target_box_while_the_drone_is_there_is_missed():
    label = {"exist": [1], "gt_rect": [GT]}
    assert ev.frame_verdicts(label, []) == ["missed"]


def test_no_drone_and_no_target_box_is_fine():
    label = {"exist": [0], "gt_rect": [[]]}
    assert ev.frame_verdicts(label, []) == ["empty_ok"]


def test_other_drone_boxes_do_not_count_as_the_target():
    label = {"exist": [1], "gt_rect": [GT]}
    assert ev.frame_verdicts(label, [box(0, 102, 101, target=False)]) == ["missed"]


def test_detector_found_counts_any_box_on_the_drone():
    label = {"exist": [1, 1, 0], "gt_rect": [GT, GT, []]}
    rows = [box(0, 102, 101, target=False), box(1, 600, 400, target=False)]
    assert ev.detector_found(label, rows) == 1


def test_summary_gives_shares_of_frames_with_a_drone():
    verdicts = ["correct", "correct", "missed", "wrong", "empty_ok"]
    s = ev.summarize(verdicts)
    # 4 frames have a drone or a wrong box; shares are of ALL frames.
    assert (s["correct"], s["missed"], s["wrong"], s["frames"]) == (0.4, 0.2, 0.2, 5)


def test_loose_labels_still_count_a_slightly_shifted_box():
    # IoU here is ~0.24: below the detector test cut 0.5, above our tracking cut 0.1.
    label = {"exist": [1], "gt_rect": [GT]}
    assert ev.frame_verdicts(label, [box(0, 118, 112)]) == ["correct"]


def test_score_folder_reads_the_files_drone_live_writes(tmp_path):
    import csv
    import json
    (tmp_path / "visible.json").write_text(json.dumps({"exist": [1, 1], "gt_rect": [GT, GT]}))
    with open(tmp_path / "frames.csv", "w", newline="") as f:
        csv.writer(f).writerows([["frame"], [0], [1]])
    with open(tmp_path / "boxes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "x1", "y1", "x2", "y2", "is_target"])
        w.writeheader()
        w.writerow(box(0, 102, 101))
    s = ev.score_folder(tmp_path, tmp_path / "visible.json")
    assert (s["correct"], s["missed"], s["drone_frames"], s["detector_found"]) == (0.5, 0.5, 2, 0.5)
