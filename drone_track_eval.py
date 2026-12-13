"""drone_track_eval.py - D7: score the tracking result against per-frame labels (Anti-UAV).

WHAT IT DOES
    drone_live.py saves boxes.csv (every box, which one is the TARGET). Anti-UAV gives
    visible.json (is the drone there, where). Each frame gets ONE verdict:
        correct    drone there, our target box is on it (IoU >= HIT_IOU)
        wrong      our target box is on something else, or there is no drone
        missed     drone there, no target box (LOST / SEARCHING / CONFIRMING)
        empty_ok   no drone, no target box
    plus detector_found: frames where ANY box (target or not) was on the drone, so the
    tracking layer can be compared with the bare detector.

    .venv/bin/python drone_track_eval.py <results folder> <visible.json>

WHY IoU 0.1 (not 0.5)
    Tracking asks "is the box on the right drone?", not "is the box tight?". Anti-UAV
    boxes are hand-drawn and a little loose; 0.1 still rejects boxes on other objects.

WHAT TO CHECK IF IT BREAKS
    - Everything "missed": wrong visible.json for this video (names must match).
    - Fewer frames than labels: the video was cut with --max-frames; only the frames
      that were processed are scored.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

HIT_IOU = 0.1
VERDICTS = ("correct", "wrong", "missed", "empty_ok")


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Overlap of two x1, y1, x2, y2 boxes (0 = apart, 1 = identical)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def _truth(label: dict, frame: int) -> tuple[float, float, float, float] | None:
    """The labelled drone box as x1, y1, x2, y2, or None if no drone in this frame."""
    if not label["exist"][frame] or not label["gt_rect"][frame]:
        return None
    x, y, w, h = label["gt_rect"][frame][:4]
    return (x, y, x + w, y + h)


def _row_box(row: dict) -> tuple[float, float, float, float]:
    return (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))


def frame_verdicts(label: dict, rows: list[dict], n_frames: int | None = None) -> list[str]:
    """One verdict per frame (see the module text)."""
    total = len(label["exist"]) if n_frames is None else n_frames
    targets = {int(r["frame"]): _row_box(r) for r in rows if r["is_target"] == "True"}
    verdicts = []
    for frame in range(total):
        truth, ours = _truth(label, frame), targets.get(frame)
        if ours is None:
            verdicts.append("missed" if truth else "empty_ok")
        elif truth and _iou(ours, truth) >= HIT_IOU:
            verdicts.append("correct")
        else:
            verdicts.append("wrong")
    return verdicts


def detector_found(label: dict, rows: list[dict], n_frames: int | None = None) -> int:
    """Frames where ANY box was on the drone (what the bare detector achieves)."""
    total = len(label["exist"]) if n_frames is None else n_frames
    hit_frames = set()
    for r in rows:
        frame = int(r["frame"])
        truth = _truth(label, frame) if frame < total else None
        if truth and _iou(_row_box(r), truth) >= HIT_IOU:
            hit_frames.add(frame)
    return len(hit_frames)


def summarize(verdicts: list[str]) -> dict:
    """Share of ALL frames per verdict (rounded), plus the frame count."""
    counts = Counter(verdicts)
    total = len(verdicts)
    return {**{v: round(counts[v] / total, 3) if total else 0.0 for v in VERDICTS},
            "frames": total}


def score_folder(folder: Path, label_path: Path) -> dict:
    """Score one drone_live.py results folder against its visible.json."""
    label = json.loads(label_path.read_text())
    with open(folder / "boxes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(folder / "frames.csv", newline="") as f:
        n_frames = min(sum(1 for _ in csv.DictReader(f)), len(label["exist"]))
    summary = summarize(frame_verdicts(label, rows, n_frames))
    drone_frames = sum(1 for i in range(n_frames) if _truth(label, i))
    found = detector_found(label, rows, n_frames)
    return {**summary, "drone_frames": drone_frames,
            "detector_found": round(found / drone_frames, 3) if drone_frames else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score drone tracking with Anti-UAV labels.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("label", type=Path)
    args = parser.parse_args()
    print(json.dumps(score_folder(args.folder, args.label), indent=1))
