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


def copy_parallel(src: Path, dst: Path, parts: list[str], workers: int = 64) -> int:
    """Copy the listed files/folders (relative to src) to dst with many reads at once.

    A Modal Volume fetches each file over the network (~0.25 s each, ~4 files/s one by one);
    64 reads in parallel overlap that waiting. Returns the number of files copied.
    """
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    files: list[Path] = []
    for part in parts:
        path = src / part
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files += [p for p in path.rglob("*") if p.is_file()]
        else:
            raise FileNotFoundError(f"not found: {path}")
    for folder in {(dst / f.relative_to(src)).parent for f in files}:
        folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda f: shutil.copyfile(f, dst / f.relative_to(src)), files))
    return len(files)


def link_subset(src: Path, dst: Path, per_split: dict[str, int]) -> int:
    """Tiny copy of a YOLO dataset for free smoke tests: the first n images per split (+ their
    labels), as HARD LINKS (no extra disk). Returns the number of images linked."""
    import os

    count = 0
    for split, n in per_split.items():
        for kind in ("images", "labels"):
            (dst / kind / split).mkdir(parents=True, exist_ok=True)
        for image in sorted((src / "images" / split).glob("*.jpg"))[:n]:
            label = src / "labels" / split / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"no label for {image}")
            for source, target in ((image, dst / "images" / split / image.name),
                                   (label, dst / "labels" / split / label.name)):
                if not target.exists():
                    os.link(source, target)
            count += 1
    return count


def summarize_names(names: list[str], levels: int = 3) -> dict:
    """What is inside an archive, from its file names only: file types, how many files sit
    under each folder name at the first `levels` depths, and how many folders hold files."""
    from collections import Counter

    files = [n for n in names if not n.endswith("/")]
    per_level: dict[int, Counter[str]] = {i: Counter() for i in range(levels)}
    for name in files:
        for depth, part in enumerate(name.split("/")[:-1][:levels]):
            per_level[depth][part] += 1
    return {
        "files": len(files),
        "extensions": dict(sorted(Counter(Path(n).suffix.lower() for n in files).items())),
        "folders_per_level": {d: dict(c.most_common(12)) for d, c in per_level.items()},
        "leaf_folders": len({n.rsplit("/", 1)[0] for n in files if "/" in n}),
    }
