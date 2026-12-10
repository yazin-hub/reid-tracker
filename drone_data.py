"""drone_data.py - small helpers to rebuild the DUT YOLO dataset elsewhere (Modal) and PROVE
it is identical to the one on the Mac.

    label_fingerprint(dataset)  one SHA-256 over every label file (its split/name AND its text).
                                Same fingerprint on Mac and Modal = same boxes, same split.
    count_files(dataset)        (images, labels) per split, for a quick eye check.
    find_voc_split(root, split) where a downloaded zip put its img/ + xml/ folders.

Plain Python only (no Modal, no Ultralytics), so it is unit-tested on the Mac and in CI.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

SPLITS = ("train", "val", "test")


def label_fingerprint(dataset: Path) -> str:
    """SHA-256 over all labels/**/*.txt, in sorted path order, path + content each."""
    labels = dataset / "labels"
    if not labels.is_dir():
        raise FileNotFoundError(f"no labels folder in {dataset}")
    digest = hashlib.sha256()
    for path in sorted(labels.rglob("*.txt")):
        digest.update(path.relative_to(labels).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def count_files(dataset: Path, splits: tuple[str, ...] = SPLITS) -> dict[str, tuple[int, int]]:
    """{split: (number of .jpg images, number of .txt labels)}; a missing folder counts 0."""
    return {
        split: (
            sum(1 for _ in (dataset / "images" / split).glob("*.jpg")),
            sum(1 for _ in (dataset / "labels" / split).glob("*.txt")),
        )
        for split in splits
    }


def _has_voc(folder: Path) -> bool:
    return (folder / "img").is_dir() and (folder / "xml").is_dir()


def find_voc_split(root: Path, split: str) -> Path:
    """The folder holding img/ + xml/ for one split, wherever the zip nested it.

    Prefers a folder named like the split; otherwise accepts exactly one img/+xml/ folder
    (each zip is unpacked into its own root, so that is unambiguous). Never guesses between two.
    """
    candidates = sorted(p for p in [root, *root.rglob("*")] if p.is_dir() and _has_voc(p))
    named = [p for p in candidates if p.name == split]
    if len(named) == 1:
        return named[0]
    if not candidates:
        raise FileNotFoundError(f"no img/ + xml/ folders for '{split}' under {root}")
    if len(candidates) > 1:
        raise ValueError(f"{len(candidates)} img/+xml/ folders for '{split}': {candidates}")
    return candidates[0]
