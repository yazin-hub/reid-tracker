"""convert_antiuav.py - Anti-UAV300 RGB videos -> YOLO images + labels (val/test for evaluation).

WHAT IT DOES
    Each clip folder has visible.mp4 (1920x1080, 20 fps, ~1000 frames) and visible.json:
        {"exist": [1, 1, 0, ...], "gt_rect": [[x, y, w, h], ...]}   one entry per frame, pixels
    We keep every STEP-th frame (40 = one frame per 2 s): neighbouring frames are near copies.
      - exist = 0 or no box          -> empty .txt (background frame: "no drone here")
      - box past the image edge      -> clamped
      - zero-size box                -> dropped (empty label), counted
      - label list shorter than video -> stop at the label end, reported
    Output names: <clip>_<frame:04d>.jpg in images/<split>/ (+ the same .txt in labels/<split>/).

WHY ONLY val/test
    Experiment 1 trains on DUT only; Anti-UAV is the "new places" check. Its official TEST shares
    no recording session with train/val (checked 2026-12-11); its VAL shares all sessions with
    its train, which matters only if we ever train on Anti-UAV train (experiment 2).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

STEP = 40  # frames between kept frames: 40 at 20 fps = one frame every 2 s


@dataclass(frozen=True)
class ClipReport:
    clip: str
    frames: list[int] = field(default_factory=list)  # frame numbers kept (the recipe)
    boxes: int = 0
    empty: int = 0
    dropped_zero_size: int = 0
    length_mismatch: tuple[int, int] | None = None  # (video frames, label entries)


def sample_frames(n_frames: int, step: int = STEP) -> list[int]:
    """Frame numbers to keep: 0, step, 2*step, ... below n_frames."""
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    return list(range(0, n_frames, step))


def rect_to_yolo(rect: list[float], exist: int, width: int, height: int) -> str | None:
    """[x, y, w, h] pixels -> 'class xc yc w h' fractions; None when there is no usable box."""
    if not exist or len(rect) != 4:
        return None
    x, y, w, h = rect
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return (f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")


def open_sampled(video: Path, n_labels: int, step: int = STEP
                 ) -> tuple[int, Iterator[tuple[int, np.ndarray]]]:
    """(frames in the video, iterator of (frame number, image)) for every step-th frame,
    stopping at the shorter of video and labels. Skipped frames are grabbed, not decoded."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    keep = set(sample_frames(min(n_video, n_labels), step))

    def frames() -> Iterator[tuple[int, np.ndarray]]:
        try:
            for index in range(max(keep, default=-1) + 1):
                if index not in keep:
                    cap.grab()
                    continue
                ok, frame = cap.read()
                if not ok:
                    return
                yield index, frame
        finally:
            cap.release()

    return n_video, frames()


def convert_clip(clip_dir: Path, out: Path, split: str, step: int = STEP) -> ClipReport:
    """Write the kept frames of one clip as jpg + YOLO label into out/{images,labels}/split."""
    labels = json.loads((clip_dir / "visible.json").read_text())
    exist, rects = labels["exist"], labels["gt_rect"]
    n_label = min(len(exist), len(rects))
    n_video, frames = open_sampled(clip_dir / "visible.mp4", n_label, step)
    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    kept: list[int] = []
    boxes = empty = dropped = 0
    for index, frame in frames:
        height, width = frame.shape[:2]
        line = rect_to_yolo(rects[index], exist[index], width, height)
        dropped += bool(exist[index] and line is None)
        name = f"{clip_dir.name}_{index:04d}"
        cv2.imwrite(str(img_dir / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (lbl_dir / f"{name}.txt").write_text(f"{line}\n" if line else "")
        boxes, empty = boxes + bool(line), empty + (not line)
        kept.append(index)
    mismatch = (n_video, n_label) if n_video != n_label else None
    return ClipReport(clip_dir.name, kept, boxes, empty, dropped, mismatch)
