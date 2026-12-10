"""Tests for the pure parts of drone_baseline.py (no Ultralytics, no GPU)."""

from pathlib import Path

from drone_baseline import chunks, image_sets


def test_chunks_cuts_into_fixed_size_pieces_with_short_last_piece():
    assert list(chunks(list(range(7)), 3)) == [[0, 1, 2], [3, 4, 5], [6]]


def test_chunks_never_returns_one_giant_batch():
    # regression: Ultralytics took a 4,800-path list as ONE batch (22 GB GPU memory)
    pieces = list(chunks([f"{i}.jpg" for i in range(4800)], 32))
    assert max(len(p) for p in pieces) == 32
    assert sum(len(p) for p in pieces) == 4800


def _dataset(root: Path) -> Path:
    for rel in ("images/val/00001.jpg", "images/val/00002.jpg", "images/test/00001.jpg"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")
    (root / "val_clean.txt").write_text("./images/val/00002.jpg\n")
    return root


def test_image_sets_keeps_val_and_test_apart_and_clean_is_a_subset(tmp_path):
    cfg = {"splits": ["val", "test"], "subsets": {"val_clean": "val_clean.txt"}}
    paths, sets = image_sets(cfg, _dataset(tmp_path), limit=None)
    assert len(paths) == 3
    assert sets == {"val": {"val/00001", "val/00002"}, "test": {"test/00001"},
                    "val_clean": {"val/00002"}}


def test_image_sets_limit_trims_clean_subset_too(tmp_path):
    cfg = {"splits": ["val"], "subsets": {"val_clean": "val_clean.txt"}}
    _, sets = image_sets(cfg, _dataset(tmp_path), limit=1)
    assert sets["val"] == {"val/00001"}
    assert sets["val_clean"] == set()  # 00002 was not predicted, so it cannot be scored
