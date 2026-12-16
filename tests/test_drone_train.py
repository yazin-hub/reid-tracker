"""Tests for the pure parts of drone_train.py and drone_data.link_subset (no GPU)."""

import pytest

from drone_data import link_subset
from drone_train import estimate_run, write_data_yaml


def test_estimate_run_scales_quarter_epoch_to_full_epochs():
    # a quarter of train took 60 s -> a full epoch of training = 240 s, plus 60 s validation
    hours, dollars = estimate_run(train_s=60, fraction=0.25, val_s=60, epochs=10,
                                  dollars_per_hour=1.0)
    assert hours == pytest.approx(10 * 300 / 3600)
    assert dollars == pytest.approx(hours * 1.0)


def test_estimate_run_rejects_bad_fraction():
    with pytest.raises(ValueError, match="fraction"):
        estimate_run(train_s=60, fraction=0, val_s=0, epochs=1, dollars_per_hour=1.0)


def test_write_data_yaml_points_to_given_root(tmp_path):
    path = write_data_yaml(tmp_path)
    text = path.read_text()
    assert path == tmp_path / "data.yaml"
    assert f"path: {tmp_path}" in text and "0: UAV" in text


def test_link_subset_takes_first_n_images_with_labels(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    for split in ("train", "val"):
        for i in range(5):
            for kind, ext in (("images", "jpg"), ("labels", "txt")):
                path = src / kind / split / f"{i:05d}.{ext}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"{split}{i}")
    n = link_subset(src, dst, {"train": 3, "val": 2})
    assert n == 5
    assert sorted(p.name for p in (dst / "images" / "train").iterdir()) == [
        "00000.jpg", "00001.jpg", "00002.jpg"]
    assert (dst / "labels" / "val" / "00001.txt").read_text() == "val1"
    assert (dst / "images" / "train" / "00000.jpg").stat().st_ino == (
        src / "images" / "train" / "00000.jpg").stat().st_ino  # hard link: no extra disk


def test_link_subset_fails_when_label_missing(tmp_path):
    src = tmp_path / "src"
    (src / "images" / "train").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    (src / "images" / "train" / "00000.jpg").write_text("x")
    with pytest.raises(FileNotFoundError, match="00000"):
        link_subset(src, tmp_path / "dst", {"train": 1})


# ---------- step 1 training: the balanced stop-signal val set ----------


def test_spread_pick_takes_evenly_spaced_items():
    from drone_train import spread_pick

    assert spread_pick(list(range(25)), 5) == [0, 5, 10, 15, 20]
    assert spread_pick([1, 2], 5) == [1, 2]  # fewer than n: all


def test_stop_val_paths_mixes_clean_dut_and_spread_antiuav(tmp_path):
    from drone_train import stop_val_paths

    dut, au = tmp_path / "dut-yolo", tmp_path / "antiuav-yolo"
    stems = [f"clipA_{i * 40:04d}" for i in range(10)] + [f"clipB_{i * 40:04d}" for i in range(3)]
    paths = stop_val_paths(dut, "./images/val/00001.jpg\n./images/val/00007.jpg\n", au, stems,
                           per_clip=2)
    assert paths == [
        f"{au}/images/val/clipA_0000.jpg", f"{au}/images/val/clipA_0200.jpg",
        f"{au}/images/val/clipB_0000.jpg", f"{au}/images/val/clipB_0040.jpg",
        f"{dut}/images/val/00001.jpg", f"{dut}/images/val/00007.jpg"]


def test_write_train_yaml_points_to_train_folder_and_val_list(tmp_path):
    from drone_train import write_train_yaml

    path = write_train_yaml(tmp_path, tmp_path / "dut-yolo" / "images" / "train",
                            ["/x/images/val/a.jpg", "/y/images/val/b.jpg"])
    text = path.read_text()
    assert (tmp_path / "val_stop.txt").read_text() == "/x/images/val/a.jpg\n/y/images/val/b.jpg\n"
    assert f"train: {tmp_path}/dut-yolo/images/train" in text
    assert f"val: {tmp_path}/val_stop.txt" in text and "0: UAV" in text


def test_summarize_results_finds_best_epoch():
    from drone_train import summarize_results

    csv_text = ("epoch, metrics/mAP50(B), metrics/mAP50-95(B)\n"
                "1, 0.10, 0.05\n2, 0.40, 0.20\n3, 0.35, 0.22\n")
    s = summarize_results(csv_text)
    assert s == {"epochs_run": 3, "best_epoch_map50": 2, "best_map50": 0.40,
                 "best_epoch_map50_95": 3, "best_map50_95": 0.22}


# ---------- experiments after step 1 (1280, RT-DETR AdamW) ----------


def test_train_args_applies_experiment_overrides():
    from drone_train import train_args

    cfg = {"max_epochs": 60, "patience": 20, "imgsz": 640, "batch": 16, "workers": 8,
           "save_period": 5, "seed": 0}
    args = train_args(cfg, "yolo26s.pt", {"imgsz": 1280, "batch": 8, "name": "yolo26s-1280"})
    assert args["imgsz"] == 1280 and args["batch"] == 8 and args["name"] == "yolo26s-1280"
    assert args["epochs"] == 60 and args["patience"] == 20
    assert "optimizer" not in args  # only set when an experiment asks for it


def test_train_args_default_name_is_weights_stem():
    from drone_train import train_args

    cfg = {"max_epochs": 1, "patience": 1, "imgsz": 64, "batch": 1, "workers": 0,
           "save_period": 1, "seed": 0}
    args = train_args(cfg, "rtdetr-l.pt", {"optimizer": "AdamW", "lr0": 0.0001})
    assert args["name"] == "rtdetr-l" and args["optimizer"] == "AdamW" and args["lr0"] == 0.0001


def test_check_stop_file_raises_only_when_file_exists(tmp_path):
    from drone_train import StopRequested, check_stop_file

    check_stop_file(tmp_path / "STOP_x")  # no file: nothing happens
    (tmp_path / "STOP_x").write_text("")
    with pytest.raises(StopRequested):
        check_stop_file(tmp_path / "STOP_x")


# ---------- resume after a Modal restart ----------

def _run(tmp_path, epochs_logged, last=True):
    run = tmp_path / "nano"
    (run / "weights").mkdir(parents=True)
    if last:
        (run / "weights" / "last.pt").write_bytes(b"x")
    rows = "".join(f"{i},1\n" for i in range(1, epochs_logged + 1))
    (run / "results.csv").write_text("epoch,time\n" + rows)
    return run


def test_resume_weights_unfinished_run_continues_from_last(tmp_path):
    from drone_train import resume_weights

    run = _run(tmp_path, 12)
    assert resume_weights(run, max_epochs=60) == run / "weights" / "last.pt"


def test_resume_weights_finished_or_empty_run_starts_fresh(tmp_path):
    from drone_train import resume_weights

    assert resume_weights(_run(tmp_path / "a", 60), max_epochs=60) is None
    assert resume_weights(_run(tmp_path / "b", 3, last=False), max_epochs=60) is None
    assert resume_weights(tmp_path / "never-started", max_epochs=60) is None


# ---------- step 2: lighter data (every 2nd kept frame per video) ----------

def test_thin_per_clip_keeps_every_second_frame_of_every_video():
    from drone_train import thin_per_clip

    stems = ["b_0060", "a_0000", "a_0040", "a_0080", "a_0120", "b_0000", "b_0030", "c_0000"]
    # every video keeps its first frame (short videos never vanish), then every 2nd
    assert thin_per_clip(stems, every=2) == ["a_0000", "a_0080", "b_0000", "b_0060", "c_0000"]


def test_train_list_paths_absolute_images_per_source(tmp_path):
    from drone_train import train_list_paths

    paths = train_list_paths([(tmp_path / "dut", ["00001"]), (tmp_path / "au", ["x_0000"])])
    assert paths == [f"{tmp_path}/dut/images/train/00001.jpg", f"{tmp_path}/au/images/train/x_0000.jpg"]


def test_train_args_step2_can_switch_off_val_and_patience():
    from drone_train import train_args

    cfg = {"max_epochs": 60, "patience": 20, "imgsz": 640, "batch": 16, "workers": 8,
           "save_period": 5, "seed": 0}
    args = train_args(cfg, "yolo26n.pt", {"imgsz": 1280, "val": False, "patience": 1000})
    assert args["val"] is False and args["patience"] == 1000 and args["epochs"] == 60
