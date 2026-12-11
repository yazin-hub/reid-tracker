"""Tests for drone_viz.py: picking and drawing example images, charts (no GPU, no models)."""

import json

import cv2
import numpy as np
import pytest

from drone_eval import Box, Pred
from drone_viz import (
    Example,
    crop_window,
    load_preds,
    make_grid,
    outcomes,
    pick,
    recall_chart,
)

DRONE, FAR = Box(100, 100, 110, 110), Box(400, 400, 420, 420)


def test_load_preds_reads_saved_json(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"val/00001": [[1, 2, 3, 4, 0.5]], "val/00002": []}))
    assert load_preds(path) == {"val/00001": [Pred(Box(1, 2, 3, 4), 0.5)], "val/00002": []}


def test_outcomes_labels_hits_misses_and_false_alarms():
    gts = {"val/1": [DRONE], "val/2": [DRONE]}
    preds = {"val/1": [Pred(DRONE, 0.9), Pred(FAR, 0.8)], "val/2": [Pred(DRONE, 0.1)]}
    kinds = sorted((e.key, e.kind) for e in outcomes(gts, preds, conf=0.25))
    # image 2: the only box is below the threshold, so the drone counts as missed
    assert kinds == [("val/1", "false_alarm"), ("val/1", "hit"), ("val/2", "miss")]


def test_outcomes_keep_size_group_and_confidence():
    ex = outcomes({"val/1": [DRONE]}, {"val/1": [Pred(DRONE, 0.9)]}, conf=0.25)[0]
    assert ex == Example("val/1", "hit", DRONE, 0.9, "small")


def _ex(i, kind, conf=None, bucket="small"):
    return Example(f"val/{i:05d}", kind, DRONE, conf, bucket)


def test_pick_false_alarms_most_confident_first():
    exs = [_ex(1, "false_alarm", 0.3), _ex(2, "false_alarm", 0.9), _ex(3, "false_alarm", 0.6)]
    assert [e.conf for e in pick(exs, "false_alarm", None, 2)] == [0.9, 0.6]


def test_pick_misses_spread_evenly_and_filter_by_size():
    exs = [_ex(i, "miss") for i in range(10)] + [_ex(99, "miss", bucket="large")]
    chosen = pick(exs, "miss", {"small"}, 3)
    assert [e.key for e in chosen] == ["val/00000", "val/00003", "val/00006"]


def test_pick_returns_all_when_fewer_than_n():
    assert len(pick([_ex(1, "hit")], "hit", None, 5)) == 1


@pytest.mark.parametrize("box, expected", [
    (Box(100, 100, 110, 110), (41, 41, 169, 169)),      # tiny drone: at least 128 px window
    (Box(0, 0, 10, 10), (0, 0, 128, 128)),              # at the corner: shifted inside
    (Box(100, 100, 300, 200), (0, 0, 640, 480)),        # big box: 4x wider than the image
])
def test_crop_window_square_around_box_inside_image(box, expected):
    assert crop_window(box, 640, 480) == expected


def test_make_grid_pads_last_row():
    tiles = [np.full((4, 4, 3), i, np.uint8) for i in range(5)]
    grid = make_grid(tiles, cols=3)
    assert grid.shape == (8, 12, 3)
    assert grid[4:, 8:].max() == 0  # the empty slot is black


def test_make_grid_rejects_empty():
    with pytest.raises(ValueError):
        make_grid([], cols=3)


def test_recall_chart_writes_png(tmp_path):
    data = {"yolo26n": {"small": (1, 10), "medium": (5, 10), "large": (9, 10)}}
    out = recall_chart(data, "recall by size", tmp_path / "c.png")
    assert out.exists() and out.stat().st_size > 1000


def test_write_page_draws_green_real_and_red_model_boxes(tmp_path):
    from drone_viz import TILE, write_page

    (tmp_path / "images" / "val").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "images" / "val" / "00001.jpg"), np.full((480, 640, 3), 128, np.uint8))
    real, model_box = Box(300, 200, 340, 240), Box(310, 210, 350, 250)
    ex = Example("val/00001", "hit", model_box, 0.9, "medium")
    out = write_page(tmp_path, [ex], {"val/00001": [real]},
                     {"val/00001": [Pred(model_box, 0.9)]}, tmp_path / "page.jpg", conf=0.25)
    page = cv2.imread(str(out))
    assert page.shape == (TILE, TILE * 6, 3)  # one row of 6, five slots padded black
    tile = page[:, :TILE].astype(int)
    green = (tile[..., 1] > 150) & (tile[..., 2] < 100)
    red = (tile[..., 2] > 150) & (tile[..., 1] < 100)
    assert green.sum() > 50 and red.sum() > 50


def test_write_page_nothing_to_show_returns_none(tmp_path):
    from drone_viz import write_page

    assert write_page(tmp_path, [], {}, {}, tmp_path / "p.jpg", 0.25) is None


def test_make_visuals_without_clean_list_skips_clean_chart(tmp_path):
    from drone_viz import make_visuals

    for split in ("val",):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "images" / split / "c_0000.jpg"),
                    np.full((480, 640, 3), 128, np.uint8))
        (tmp_path / "labels" / split / "c_0000.txt").write_text("0 0.5 0.5 0.05 0.05\n")
    drone = Box(304, 228, 336, 252)
    models = {"m": {"val/c_0000": [Pred(drone, 0.9)]}}
    series = make_visuals(tmp_path, models, tmp_path / "out", "fake", clean_list=None)
    # label box = 32 x 24 px -> sqrt(area) ~ 28 px -> "small"
    assert series == {"m val": {"small": (1, 1), "medium": (0, 0), "large": (0, 0)}}
    assert (tmp_path / "out" / "chart_recall_by_size.png").exists()
    assert not (tmp_path / "out" / "chart_val_vs_clean.png").exists()
    assert (tmp_path / "out" / "m_hits_small.jpg").exists()
