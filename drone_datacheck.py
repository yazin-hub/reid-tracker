"""drone_datacheck.py - two checks on Anti-UAV before it becomes the training stop signal.

1. TWINS: does any Anti-UAV val/test frame look like a DUT train image? (same dHash method as
   dataset_report.py; <= 5 of 64 bits = same scene, ~6-10 on plain sky can fool it -> eye check)
2. LABELS: are the Anti-UAV labels trustworthy?
   a) label_jumps: in the full per-frame labels, a box that jumps far in ONE frame (at 20 fps a
      real drone cannot) is a labelling glitch.
   b) models_disagree_with_label: on our sampled frames, all three untrained models confidently
      agree on a box that does NOT touch the label (or the label says "no drone"). Either the
      models share a mistake, or the label is wrong: a human looks at the page.
Code flags, eyes decide.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np

from dataset_report import dhash
from drone_eval import Box, Pred, iou

JUMP_FACTOR = 5.0   # centre moved more than 5x the box size in one frame -> glitch
AGREE_IOU = 0.3     # model boxes this similar count as "the same object"
DISAGREE_CONF = 0.5  # only confident boxes count


def label_jumps(rects: Sequence[Sequence[float]], exist: Sequence[int],
                factor: float = JUMP_FACTOR) -> list[int]:
    """Frame numbers whose box centre is far from the previous frame's centre."""
    flagged = []
    for i in range(1, min(len(rects), len(exist))):
        a, b = rects[i - 1], rects[i]
        if not (exist[i - 1] and exist[i] and len(a) == 4 and len(b) == 4):
            continue
        jump = np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2)
        if jump > factor * max(a[2], a[3], b[2], b[3], 1):
            flagged.append(i)
    return flagged


def models_disagree_with_label(gts: Sequence[Box], preds: Mapping[str, Sequence[Pred]],
                               conf: float = DISAGREE_CONF) -> bool:
    """True when every model's most confident box is confident, the models agree with each
    other, and none of those boxes touches any label box."""
    tops = []
    for boxes in preds.values():
        strong = [p for p in boxes if p.conf >= conf]
        if not strong:
            return False
        tops.append(max(strong, key=lambda p: p.conf).box)
    agree = all(iou(a, b) >= AGREE_IOU for i, a in enumerate(tops) for b in tops[i + 1:])
    touches = any(iou(t, g) > 0 for t in tops for g in gts)
    return agree and not touches


def hash_folder(folder: Path) -> tuple[list[str], np.ndarray]:
    """dHash of every jpg in a folder (decoded at 1/8 size: fast)."""
    stems, hashes = [], []
    for path in sorted(folder.glob("*.jpg")):
        gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if gray is None:
            raise ValueError(f"cannot read {path}")
        stems.append(path.stem)
        hashes.append(dhash(gray))
    return stems, np.array(hashes, dtype=np.uint64)
