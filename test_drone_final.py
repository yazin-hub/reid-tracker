"""Tests for drone_final.py: merging the final-test results into one before/after table."""

import pytest

from drone_final import final_table, merge_final, run_name


def _s(ap50, recall, precision=0.9, small=None):
    return {"ap50": ap50, "recall": recall, "precision": precision, "small_recall": small,
            "n_gt": 10, "n_small": 4 if small is not None else 0, "n_pred": 10, "tp": 9}


W0, W1 = "yolo26s.pt", "/data/runs/step1/yolo26s-1280/weights/best.pt"
LABELS = {W0: "untrained", W1: "step 1"}


@pytest.mark.parametrize("weights, name", [
    (W0, "yolo26s"),
    (W1, "yolo26s-1280"),
    ("/data/runs/step2/yolo26s-1280-step2/weights/last.pt", "yolo26s-1280-step2"),
])
def test_run_name_is_the_run_folder_for_trained_weights(weights, name):
    assert run_name(weights) == name


def test_merge_final_one_flat_row_per_model_in_label_order():
    dut_au = {"dut": {W0: {"test": _s(0.2, 0.4, small=0.3), "test_clean": _s(0.6, 0.7),
                           "_speed": {}},
                      W1: {"test": _s(0.9, 0.95, small=0.9), "test_clean": _s(0.97, 0.98)}},
              "antiuav": {W0: {"test": _s(0.6, 0.5)}, W1: {"test": _s(0.8, 0.7)}}}
    halm = {"yolo26s": {"drones_by_distance": {"DISTANT": _s(0.1, 0.2), "all": _s(0.5, 0.6)},
                        "drones_by_distance_iou01": {"DISTANT": _s(0.1, 0.25),
                                                     "all": _s(0.5, 0.7)},
                        "lookalike_alarms": {"BIRD": {"share": 0.3, "on_object": 4,
                                                      "alarms": 5, "frames": 10,
                                                      "frames_with_alarm": 3}}},
            "yolo26s-1280": {"drones_by_distance": {"DISTANT": _s(0.5, 0.6), "all": _s(0.8, 0.9)},
                             "lookalike_alarms": {"BIRD": {"share": 0.1, "on_object": 1,
                                                           "alarms": 1, "frames": 10,
                                                           "frames_with_alarm": 1}}}}
    rows = merge_final(dut_au, halm, LABELS)
    assert list(rows) == ["untrained", "step 1"]
    assert rows["step 1"]["DUT test AP50"] == 0.9
    assert rows["step 1"]["DUT test tiny recall"] == 0.9
    assert rows["untrained"]["DUT clean test AP50"] == 0.6
    assert rows["step 1"]["Anti-UAV test recall"] == 0.7
    assert rows["step 1"]["Halmstad DISTANT recall"] == 0.6
    assert rows["untrained"]["Halmstad bird frames with alarm"] == 0.3
    assert rows["untrained"]["Halmstad DISTANT recall (IoU 0.1)"] == 0.25
    assert "Halmstad DISTANT recall (IoU 0.1)" not in rows["step 1"]  # old results: no column


def test_merge_final_missing_model_is_an_error_not_a_blank():
    with pytest.raises(KeyError):
        merge_final({"dut": {}, "antiuav": {}}, {}, LABELS)


def test_final_table_markdown_models_as_columns():
    rows = {"untrained": {"DUT test AP50": 0.2, "x": None}, "step 1": {"DUT test AP50": 0.9,
                                                                      "x": 0.5}}
    table = final_table(rows)
    assert table.splitlines()[0] == "| measure | untrained | step 1 |"
    assert "| DUT test AP50 | 0.200 | 0.900 |" in table
    assert "| x | - | 0.500 |" in table


def test_final_chart_writes_png(tmp_path):
    from drone_final import final_chart

    rows = {"untrained": {"DUT test AP50": 0.2, "Halmstad bird frames with alarm": 0.3},
            "step 1": {"DUT test AP50": 0.9, "Halmstad bird frames with alarm": 0.1}}
    out = final_chart(rows, tmp_path / "c.png")
    assert out.exists() and out.stat().st_size > 1000


def test_combine_runs_joins_models_from_jobs_with_different_imgsz():
    from drone_final import combine_runs

    a = {"dut": {"m1": {"test": 1}}, "antiuav": {"m1": {"test": 2}}}
    b = {"dut": {"m2": {"test": 3}}, "antiuav": {"m2": {"test": 4}}}
    assert combine_runs(a, b) == {"dut": {"m1": {"test": 1}, "m2": {"test": 3}},
                                  "antiuav": {"m1": {"test": 2}, "m2": {"test": 4}}}


def test_combine_runs_same_model_twice_is_an_error():
    from drone_final import combine_runs

    a = {"dut": {"m1": {}}, "antiuav": {"m1": {}}}
    with pytest.raises(ValueError):
        combine_runs(a, a)
