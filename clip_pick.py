"""clip_pick.py - choose HARD tracking test clips from Anti-UAV labels (no hand picking).

WHAT IT DOES
    Every Anti-UAV video has a label per frame: exist (is the drone visible, 0/1) and
    gt_rect ([x, y, w, h] in pixels). From those (plus the video's brightness, measured
    on Modal) each clip gets four numbers, and the most extreme clips per category win:
        night           darkest videos (only the drone's lights are visible)
        camera_jump     the drone's centre jumps > min_px between (almost) neighbouring
                        frames: the motorised camera mount snapping back to the drone
        tiny            smallest median drone box (the detector's weak spot)
        leaves_returns  the drone is gone for >= min_gap frames, then comes back
    A clip is used in one category only, and a category with no real case stays empty.

INPUTS
    One label dict per clip: {"exist": [...], "gt_rect": [[x, y, w, h], ...]}.
OUTPUTS
    ClipStats per clip; pick() -> {category: [clip names]}.

WHAT TO CHECK IF IT BREAKS
    - "same length" error: the label file is damaged; exist and gt_rect must match.
    - No camera_jump clips: lower JUMP_PX, or the videos really have no jumps.
"""

import math
import re
from dataclasses import dataclass
from statistics import median

JUMP_PX = 150            # a centre move this big between frames = camera jump
JUMP_MAX_GAP = 2         # frames without label allowed between the two compared frames
RETURN_MIN_GAP = 10      # frames gone before "comes back" counts (0.5 s at 20 fps)
NIGHT_MAX_BRIGHTNESS = 40.0   # mean grey value 0-255: darker than this = night
TINY_MAX_AREA = 400.0         # px^2 (20 x 20): smaller median box = tiny drone
CATEGORIES = ("night", "camera_jump", "tiny", "leaves_returns")


@dataclass(frozen=True)
class ClipStats:
    name: str
    brightness: float    # mean grey value of sampled frames (0 = black)
    jumps: int
    median_area: float   # px^2, inf if the drone is never visible
    returns: int


def _check(label: dict) -> tuple[list[int], list[list[float]]]:
    exist, rects = label["exist"], label["gt_rect"]
    if len(exist) != len(rects):
        raise ValueError(f"exist ({len(exist)}) and gt_rect ({len(rects)}) must be the same length")
    return exist, rects


def _centre(rect: list[float]) -> tuple[float, float]:
    x, y, w, h = rect[:4]
    return (x + w / 2, y + h / 2)


def count_jumps(label: dict, min_px: float = JUMP_PX, max_gap: int = JUMP_MAX_GAP) -> int:
    """How often the drone's centre moves more than min_px between nearby labelled frames."""
    exist, rects = _check(label)
    jumps = 0
    last_seen = -max_gap - 2  # "never seen": too far back to compare with
    for i, present in enumerate(exist):
        if not present:
            continue
        close_in_time = i - last_seen - 1 <= max_gap
        if close_in_time and math.dist(_centre(rects[last_seen]), _centre(rects[i])) > min_px:
            jumps += 1
        last_seen = i
    return jumps


def count_returns(exist: list[int], min_gap: int = RETURN_MIN_GAP) -> int:
    """How often the drone is gone for >= min_gap frames and then visible again."""
    returns, seen_before, gap = 0, False, 0
    for present in exist:
        if present:
            if seen_before and gap >= min_gap:
                returns += 1
            seen_before, gap = True, 0
        else:
            gap += 1
    return returns


def median_area(label: dict) -> float:
    """Median box area over the frames where the drone is visible (inf if never)."""
    exist, rects = _check(label)
    areas = [r[2] * r[3] for present, r in zip(exist, rects, strict=True) if present]
    return float(median(areas)) if areas else float("inf")


def clip_stats(name: str, label: dict, brightness: float) -> ClipStats:
    return ClipStats(name, brightness, count_jumps(label), median_area(label),
                     count_returns(label["exist"]))


def pick(clips: list[ClipStats], per_category: int = 2) -> dict[str, list[str]]:
    """The most extreme REAL cases per category; each clip used once."""
    ranked = {
        "night": sorted((c for c in clips if c.brightness < NIGHT_MAX_BRIGHTNESS),
                        key=lambda c: c.brightness),
        "camera_jump": sorted((c for c in clips if c.jumps > 0), key=lambda c: -c.jumps),
        "tiny": sorted((c for c in clips if c.median_area < TINY_MAX_AREA),
                       key=lambda c: c.median_area),
        "leaves_returns": sorted((c for c in clips if c.returns > 0), key=lambda c: -c.returns),
    }
    used: set[str] = set()
    picked: dict[str, list[str]] = {}
    for category in CATEGORIES:
        chosen = [c.name for c in ranked[category] if c.name not in used][:per_category]
        used.update(chosen)
        picked[category] = chosen
    return picked


def label_from_boxes(boxes: list[tuple[float, float, float, float] | None]) -> dict:
    """Halmstad labels (one (x, y, w, h) or None per frame) -> the Anti-UAV label format,
    so drone_track_eval.py scores both datasets the same way."""
    return {"exist": [0 if b is None else 1 for b in boxes],
            "gt_rect": [[] if b is None else [float(v) for v in b] for b in boxes]}


def smallest(areas: dict[str, float], count: int) -> list[str]:
    """Names of the `count` clips with the smallest median drone box."""
    return sorted(areas, key=lambda name: areas[name])[:count]


def frame_order(name: str) -> tuple:
    """Sort key: numbers in a file name count as numbers, so 2.jpg comes before 10.jpg."""
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(name)))


def label_from_dut(text: str) -> dict:
    """DUT tracking ground truth ("x y w h" per line, one line per frame) -> the Anti-UAV
    label format. An all-zero box means no drone in that frame."""
    boxes: list[tuple[float, float, float, float] | None] = []
    for number, line in enumerate(text.strip().splitlines(), start=1):
        values = [float(v) for v in line.replace(",", " ").split()]
        if len(values) != 4:
            raise ValueError(f"DUT label line {number}: expected 4 numbers, got {line!r}")
        boxes.append(None if values[2] <= 0 or values[3] <= 0 else
                     (values[0], values[1], values[2], values[3]))
    return label_from_boxes(boxes)
