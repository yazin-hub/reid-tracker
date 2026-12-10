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
