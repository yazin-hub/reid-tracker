"""make_clean_lists.py - Drone step D2c: leak-free val/test image lists for DUT.

WHY
    dataset_report.py found that most DUT val/test images have a near-twin in train
    (same scene a few frames apart). A model can score well on those by memory.
    "Clean" images are more than MIN_DIST dHash bits away from EVERY train image.

WHAT IT WRITES
    <dataset>/val_clean.txt and <dataset>/test_clean.txt, one line per image:
        ./images/val/00001.jpg
    YOLO reads a .txt of image paths like a folder; "./" is resolved from the list
    file's own folder, so the same lists work on the Mac and on the Modal volume.
    No images are copied or moved.

USAGE
    .venv/bin/python make_clean_lists.py \
        --report ~/Desktop/omokai/drone/experiments/dut-report \
        --dataset ~/Desktop/omokai/drone/data/dut-yolo
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

MIN_DIST = 10  # bits; <= 5 = same scene (eye-checked), ~6 can be plain sky
SPLITS = ("val", "test")


def read_leakage(csv_path: Path) -> list[tuple[str, int]]:
    """Return (stem, distance to nearest train image) for each row of a leakage CSV."""
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = {"stem", "dist"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing column(s): {sorted(missing)}")
        return [(row["stem"], int(row["dist"])) for row in reader]


def clean_stems(rows: list[tuple[str, int]], min_dist: int = MIN_DIST) -> list[str]:
    """Stems whose nearest train twin is MORE than min_dist bits away, sorted."""
    return sorted(stem for stem, dist in rows if dist > min_dist)


def write_list(stems: list[str], split: str, dataset: Path) -> Path:
    """Write <dataset>/<split>_clean.txt; every listed image must exist."""
    lines = []
    for stem in stems:
        rel = Path("images") / split / f"{stem}.jpg"
        if not (dataset / rel).is_file():
            raise FileNotFoundError(f"listed image not found: {dataset / rel}")
        lines.append(f"./{rel.as_posix()}\n")
    out = dataset / f"{split}_clean.txt"
    out.write_text("".join(lines))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, required=True, help="dut-report folder")
    parser.add_argument("--dataset", type=Path, required=True, help="dut-yolo folder")
    parser.add_argument("--min-dist", type=int, default=MIN_DIST)
    args = parser.parse_args()

    for split in SPLITS:
        rows = read_leakage(args.report.expanduser() / f"leakage_{split}.csv")
        stems = clean_stems(rows, args.min_dist)
        out = write_list(stems, split, args.dataset.expanduser())
        print(f"{split}: {len(stems)} clean of {len(rows)} -> {out}")


if __name__ == "__main__":
    main()
