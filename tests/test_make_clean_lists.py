"""Tests for make_clean_lists.py (drone step D2c: leak-free val/test image lists)."""

from pathlib import Path

import pytest

from make_clean_lists import clean_stems, read_leakage, write_list

HEADER = "split,stem,hash,brightness,dist,train_stem\n"


def _csv(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "leakage_val.csv"
    path.write_text(HEADER + "".join(r + "\n" for r in rows))
    return path


def test_read_leakage_returns_stem_and_distance(tmp_path):
    path = _csv(tmp_path, ["val,00001,123,150.0,13,00223", "val,00002,456,90.5,3,00005"])
    assert read_leakage(path) == [("00001", 13), ("00002", 3)]


def test_read_leakage_rejects_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("split,stem\nval,00001\n")
    with pytest.raises(ValueError, match="dist"):
        read_leakage(path)


def test_clean_stems_keeps_only_far_images():
    rows = [("00003", 11), ("00001", 13), ("00002", 10), ("00004", 2)]
    # 10 bits is NOT clean (the rule is "more than 10"); result is sorted.
    assert clean_stems(rows, min_dist=10) == ["00001", "00003"]


def test_clean_stems_empty_input():
    assert clean_stems([], min_dist=10) == []


def test_write_list_writes_relative_paths(tmp_path):
    for stem in ("00001", "00003"):
        (tmp_path / "images" / "val").mkdir(parents=True, exist_ok=True)
        (tmp_path / "images" / "val" / f"{stem}.jpg").write_bytes(b"x")
    out = write_list(["00001", "00003"], "val", tmp_path)
    assert out == tmp_path / "val_clean.txt"
    assert out.read_text() == "./images/val/00001.jpg\n./images/val/00003.jpg\n"


def test_write_list_fails_on_missing_image(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="00009"):
        write_list(["00009"], "val", tmp_path)
