"""Tests for drone_data.py (helpers to rebuild DUT on Modal and prove it is identical)."""

from pathlib import Path

import pytest

from drone_data import count_files, find_voc_split, label_fingerprint


def _labels(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / "labels" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_fingerprint_same_content_same_result_in_any_write_order(tmp_path):
    a = _labels(tmp_path / "a", {"train/1.txt": "0 0.5 0.5 0.1 0.1\n", "val/2.txt": ""})
    b = _labels(tmp_path / "b", {"val/2.txt": "", "train/1.txt": "0 0.5 0.5 0.1 0.1\n"})
    assert label_fingerprint(a) == label_fingerprint(b)


def test_fingerprint_changes_when_one_number_changes(tmp_path):
    a = _labels(tmp_path / "a", {"train/1.txt": "0 0.5 0.5 0.1 0.1\n"})
    b = _labels(tmp_path / "b", {"train/1.txt": "0 0.5 0.5 0.1 0.2\n"})
    assert label_fingerprint(a) != label_fingerprint(b)


def test_fingerprint_changes_when_a_file_moves_split(tmp_path):
    a = _labels(tmp_path / "a", {"train/1.txt": "x"})
    b = _labels(tmp_path / "b", {"val/1.txt": "x"})
    assert label_fingerprint(a) != label_fingerprint(b)


def test_fingerprint_fails_without_labels(tmp_path):
    with pytest.raises(FileNotFoundError):
        label_fingerprint(tmp_path)


def test_count_files_per_split(tmp_path):
    for rel in ("images/train/1.jpg", "images/train/2.jpg", "labels/train/1.txt"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x")
    counts = count_files(tmp_path, splits=("train", "val"))
    assert counts == {"train": (2, 1), "val": (0, 0)}


@pytest.mark.parametrize("nesting", ["", "train_unzipped/", "a/b/"])
def test_find_voc_split_finds_nested_folder(tmp_path, nesting):
    split_dir = tmp_path / nesting / "train"
    (split_dir / "img").mkdir(parents=True)
    (split_dir / "xml").mkdir()
    assert find_voc_split(tmp_path, "train") == split_dir


def test_find_voc_split_accepts_img_xml_without_split_folder(tmp_path):
    # Each zip is unpacked into its own folder, so img/ + xml/ alone is unambiguous.
    (tmp_path / "x" / "img").mkdir(parents=True)
    (tmp_path / "x" / "xml").mkdir()
    assert find_voc_split(tmp_path, "train") == tmp_path / "x"


def test_find_voc_split_rejects_two_candidates(tmp_path):
    for name in ("p", "q"):
        (tmp_path / name / "img").mkdir(parents=True)
        (tmp_path / name / "xml").mkdir()
    with pytest.raises(ValueError, match="2"):
        find_voc_split(tmp_path, "train")


def test_find_voc_split_fails_clearly_when_missing(tmp_path):
    (tmp_path / "train" / "img").mkdir(parents=True)  # no xml folder
    with pytest.raises(FileNotFoundError, match="train"):
        find_voc_split(tmp_path, "train")


def test_copy_parallel_copies_only_requested_folders(tmp_path):
    from drone_data import copy_parallel

    src, dst = tmp_path / "src", tmp_path / "dst"
    for rel in ("images/val/1.jpg", "images/val/2.jpg", "labels/val/1.txt",
                "images/train/9.jpg", "val_clean.txt"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(rel)
    n = copy_parallel(src, dst, ["images/val", "labels/val", "val_clean.txt"], workers=4)
    assert n == 4
    assert (dst / "images/val/2.jpg").read_text() == "images/val/2.jpg"
    assert (dst / "val_clean.txt").exists()
    assert not (dst / "images/train").exists()  # train is not needed for the baseline


def test_copy_parallel_fails_on_missing_source(tmp_path):
    from drone_data import copy_parallel

    with pytest.raises(FileNotFoundError, match="nope"):
        copy_parallel(tmp_path, tmp_path / "dst", ["nope"])


def test_summarize_names_counts_folders_and_file_types():
    from drone_data import summarize_names

    names = ["Anti/train/seq1/visible.mp4", "Anti/train/seq1/visible.json",
             "Anti/train/seq2/visible.mp4", "Anti/val/seq3/visible.mp4",
             "Anti/val/seq3/infrared.mp4", "Anti/"]
    s = summarize_names(names)
    assert s["extensions"] == {".json": 1, ".mp4": 4}
    assert s["folders_per_level"][1] == {"train": 3, "val": 2}
    assert s["leaf_folders"] == 3  # seq1, seq2, seq3
