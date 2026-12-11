"""convert_halmstad.py - Halmstad drone dataset (visible videos) -> YOLO images + labels.

DATA (Svanstrom et al., Data in Brief 2021, CC0): Data/Video_V/V_<CLASS>_<nnn>.mp4 + _LABELS.mat,
640x512, 30 fps, ~10 s. CLASS = DRONE | BIRD | AIRPLANE | HELICOPTER. Labels are read with
mcos-decoder (outside this file): one (x, y, w, h) or None per frame.

WHAT IT WRITES (every STEP-th frame, 30 = one per second)
    images/<split>/<video>_<frame>.jpg
    labels/<split>/<same>.txt        DRONE -> "0 xc yc w h"; bird/plane/heli/absent -> empty
                                     (= "no drone here": a negative example)
    labels_other/<split>/<same>.txt  bird/plane/heli box as "<CLASS> xc yc w h", kept ASIDE so a
                                     false alarm can be checked: was it on the bird?

SPLIT v2 (no session column in the description sheet): per class x distance group, sort by
number, the last ~20% go to test (at least one per group). Neighbours were likely filmed together,
so they stay on the same side, and every class is tested at every distance.
v1 (blocks of 5, every 5th -> test) ignored distance: only 2 distant drone videos in test.
LIMIT: few fixed recording sites -> backgrounds repeat across videos (twin check flags many);
Halmstad test = "same places, new flights": use it for false alarms and distance, not new places.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from convert_antiuav import open_sampled, rect_to_yolo

STEP = 30            # 30 fps -> one frame per second
BLOCK, EVERY = 5, 5  # v1 split (kept for the record)
TEST_FRAC = 0.2      # v2 split: last 20% of each class x distance group
NAME = re.compile(r"^V_([A-Z]+)_(\d+)$")

Box = tuple[float, float, float, float] | None


@dataclass(frozen=True)
class VideoReport:
    video: str
    cls: str
    frames: list[int] = field(default_factory=list)
    boxes: int = 0                       # drone boxes written
    length_mismatch: tuple[int, int] | None = None


def parse_video_name(stem: str) -> tuple[str, int]:
    """'V_DRONE_017' -> ('DRONE', 17). Visible videos only."""
    match = NAME.match(stem)
    if not match:
        raise ValueError(f"not a visible Halmstad video name: {stem}")
    return match.group(1), int(match.group(2))


def block_split(numbers: Sequence[int], block: int = BLOCK, every: int = EVERY) -> set[int]:
    """Video numbers that go to TEST: every `every`-th block of `block` neighbours."""
    ordered = sorted(numbers)
    return {n for i, n in enumerate(ordered) if (i // block) % every == every - 1}


def group_tail_split(videos: Mapping[tuple[str, int], str], frac: float = TEST_FRAC
                     ) -> set[tuple[str, int]]:
    """(class, number) -> distance. In every class x distance group, the last `frac` of the
    videos by number go to TEST (at least one), so neighbours stay together and every group
    is tested."""
    groups: dict[tuple[str, str], list[int]] = {}
    for (cls, num), dist in videos.items():
        groups.setdefault((cls, dist), []).append(num)
    test = set()
    for (cls, _), nums in groups.items():
        n_test = max(1, round(len(nums) * frac))
        test |= {(cls, n) for n in sorted(nums)[-n_test:]}
    return test


def convert_video(video: Path, boxes: Sequence[Box], cls: str, out: Path, split: str,
                  step: int = STEP) -> VideoReport:
    """Kept frames of one video -> jpg + YOLO label (+ the distractor box kept aside)."""
    n_video, frames = open_sampled(video, len(boxes), step)
    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    other_dir = out / "labels_other" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    kept, n_boxes = [], 0
    for index, frame in frames:
        height, width = frame.shape[:2]
        box = boxes[index]
        line = rect_to_yolo(list(box), 1, width, height) if box is not None else None
        name = f"{video.stem}_{index:04d}"
        cv2.imwrite(str(img_dir / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        is_drone = cls == "DRONE" and line is not None
        (lbl_dir / f"{name}.txt").write_text(f"{line}\n" if is_drone else "")
        if cls != "DRONE" and line is not None:
            other_dir.mkdir(parents=True, exist_ok=True)
            (other_dir / f"{name}.txt").write_text(f"{cls} {line.split(' ', 1)[1]}\n")
        n_boxes += is_drone
        kept.append(index)
    mismatch = (n_video, len(boxes)) if n_video != len(boxes) else None
    return VideoReport(video.stem, cls, kept, n_boxes, mismatch)
