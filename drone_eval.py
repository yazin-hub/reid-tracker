"""drone_eval.py - our OWN drone scoring, the same ruler for every "before" and "after" number.

WHY OUR OWN
    Untrained COCO models have no "drone" class; they may call a drone "bird" or "airplane".
    We score CLASS-AGNOSTIC: any box on the drone counts. Ultralytics' built-in metrics are
    class-aware, so they would score the baseline unfairly low. Small-drone recall (the hard
    part of this dataset) is not built in either.

RULES
    hit           a predicted box with IoU >= 0.5 against a real drone (standard threshold)
    one per drone the highest-confidence box claims a drone first; a second box on the same
                  drone is a false alarm (so duplicates cannot inflate the score)
    small drone   sqrt(box area) < 32 px in the ORIGINAL image (same rule as dataset_report.py
                  and COCO "small")
    precision     hits / boxes kept at the confidence threshold (how many alarms are real)
    recall        hits / real drones (how many drones were found)
    AP50          area under the precision-recall curve over ALL boxes sorted by confidence
                  (threshold-free; all-point interpolation, IoU 0.5)

Plain Python, no Ultralytics: unit-tested on the Mac, imported on Modal.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

IOU_HIT = 0.5
SMALL_PX = 32
LARGE_PX = 96  # COCO "large" line
SIZE_BUCKETS = ("small", "medium", "large")
DEFAULT_CONF = 0.25  # Ultralytics' default prediction threshold


@dataclass(frozen=True)
class Box:
    """Pixel corners: (x1, y1) top-left, (x2, y2) bottom-right."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class Pred:
    box: Box
    conf: float


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    small_recall: float | None  # None when the set has no small drones
    ap50: float
    n_gt: int
    n_small: int
    n_pred: int  # boxes kept at the confidence threshold
    tp: int


Image = tuple[Sequence[Box], Sequence[Pred]]  # (real drones, predicted boxes) for one image


def iou(a: Box, b: Box) -> float:
    """Overlap area / area covered by both boxes together (0 = apart, 1 = identical)."""
    inter = Box(max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)).area
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def yolo_line_to_box(line: str, width: int, height: int) -> Box:
    """'class xc yc w h' (fractions) -> pixel Box on a width x height image."""
    fields = line.split()
    if len(fields) != 5:
        raise ValueError(f"YOLO label needs 5 fields, got {len(fields)}: {line!r}")
    xc, yc, w, h = (float(v) for v in fields[1:])
    return Box((xc - w / 2) * width, (yc - h / 2) * height,
               (xc + w / 2) * width, (yc + h / 2) * height)


def is_small(box: Box) -> bool:
    return math.sqrt(box.area) < SMALL_PX


def size_bucket(box: Box) -> str:
    """COCO size groups by sqrt(area): small < 32 px <= medium < 96 px <= large."""
    side = math.sqrt(box.area)
    return "small" if side < SMALL_PX else "medium" if side < LARGE_PX else "large"


def recall_by_size(images: Sequence[Image], conf: float = DEFAULT_CONF,
                   iou_hit: float = IOU_HIT) -> dict[str, tuple[int, int]]:
    """{size group: (drones found, drones in total)} using boxes with confidence >= conf."""
    counts = {name: [0, 0] for name in SIZE_BUCKETS}
    for gts, preds in images:
        _, found = match_pairs(gts, [p for p in preds if p.conf >= conf], iou_hit)
        for gt, was_found in zip(gts, found, strict=True):
            counts[size_bucket(gt)][0] += was_found
            counts[size_bucket(gt)][1] += 1
    return {name: (f, n) for name, (f, n) in counts.items()}


def match_pairs(gts: Sequence[Box], preds: Sequence[Pred],
                iou_hit: float = IOU_HIT) -> tuple[list[tuple[Pred, bool]], list[bool]]:
    """Greedy matching, highest confidence first.

    Returns ([(prediction, is_hit) by falling confidence], [found? per real drone]).
    """
    found = [False] * len(gts)
    pairs: list[tuple[Pred, bool]] = []
    for pred in sorted(preds, key=lambda p: p.conf, reverse=True):
        free = [(iou(pred.box, gt), i) for i, gt in enumerate(gts) if not found[i]]
        best_iou, best_i = max(free, default=(0.0, -1))
        is_hit = best_iou >= iou_hit
        if is_hit:
            found[best_i] = True
        pairs.append((pred, is_hit))
    return pairs, found


def match_image(gts: Sequence[Box], preds: Sequence[Pred],
                iou_hit: float = IOU_HIT) -> tuple[list[tuple[float, bool]], list[bool]]:
    """Like match_pairs, but only (conf, is_hit) per prediction (what AP and P/R need)."""
    pairs, found = match_pairs(gts, preds, iou_hit)
    return [(p.conf, hit) for p, hit in pairs], found


def average_precision(hits: list[tuple[float, bool]], n_gt: int) -> float:
    """Area under the precision-recall curve (all-point interpolation)."""
    if n_gt == 0:
        return 0.0
    tp = fp = 0
    recalls, precisions = [0.0], [1.0]
    for _, is_hit in sorted(hits, key=lambda h: h[0], reverse=True):
        tp, fp = tp + is_hit, fp + (not is_hit)
        recalls.append(tp / n_gt)
        precisions.append(tp / (tp + fp))
    for i in range(len(precisions) - 2, -1, -1):  # make precision never rise to the left
        precisions[i] = max(precisions[i], precisions[i + 1])
    return sum((recalls[i] - recalls[i - 1]) * precisions[i] for i in range(1, len(recalls)))


def label_text_to_boxes(text: str, width: int, height: int) -> list[Box]:
    """A whole YOLO label file -> pixel boxes (empty file = background image = [])."""
    return [yolo_line_to_box(line, width, height) for line in text.splitlines() if line.strip()]


def image_key(path: str) -> str:
    """'.../images/val/00001.jpg' -> 'val/00001'. The split is part of the key because
    val and test BOTH contain an 00001.jpg."""
    split, name = path.strip().rsplit("/", 2)[-2:]
    return f"{split}/{name.rsplit('.', 1)[0]}"


def image_keys_from_list(text: str) -> set[str]:
    """Keys of the images in a YOLO list file (one './images/<split>/<stem>.jpg' per line)."""
    return {image_key(line) for line in text.splitlines() if line.strip()}


def score_sets(gts: Mapping[str, Sequence[Box]], preds: Mapping[str, Sequence[Pred]],
               sets: Mapping[str, set[str]], conf: float = DEFAULT_CONF,
               iou_hit: float = IOU_HIT) -> dict[str, Scores]:
    """Scores per named subset of images (e.g. val / val_clean) from ONE set of predictions.

    An image with no entry in `preds` had no boxes; an unknown stem is an error (never skip).
    """
    out = {}
    for name, stems in sets.items():
        unknown = stems - gts.keys()
        if unknown:
            raise KeyError(f"{name}: no labels for {sorted(unknown)[:5]}")
        out[name] = evaluate([(gts[s], preds.get(s, [])) for s in sorted(stems)], conf, iou_hit)
    return out


def evaluate(images: Sequence[Image], conf: float = DEFAULT_CONF,
             iou_hit: float = IOU_HIT) -> Scores:
    """Scores for a whole set. P/R/small-R use boxes with conf >= `conf`; AP50 uses all boxes."""
    all_hits: list[tuple[float, bool]] = []
    tp = n_pred = n_gt = n_small = small_found = 0
    for gts, preds in images:
        all_hits += match_image(gts, preds, iou_hit)[0]
        kept = [p for p in preds if p.conf >= conf]
        hits, found = match_image(gts, kept, iou_hit)
        tp, n_pred, n_gt = tp + sum(h for _, h in hits), n_pred + len(kept), n_gt + len(gts)
        small = [f for gt, f in zip(gts, found, strict=True) if is_small(gt)]
        n_small, small_found = n_small + len(small), small_found + sum(small)
    return Scores(
        precision=tp / n_pred if n_pred else 0.0,
        recall=tp / n_gt if n_gt else 0.0,
        small_recall=small_found / n_small if n_small else None,
        ap50=average_precision(all_hits, n_gt),
        n_gt=n_gt, n_small=n_small, n_pred=n_pred, tp=tp,
    )


def scores_table(results: Mapping[str, Mapping[str, Mapping[str, float | int | None]]]) -> str:
    """Markdown table: one row per (model, set). Input = {model: {set: Scores as a dict}}."""

    def fmt(v: float | None) -> str:
        return "-" if v is None else f"{v:.3f}"

    rows = ["| model | set | AP50 | precision | recall | small recall | drones | small |",
            "|---|---|---|---|---|---|---|---|"]
    for model, sets in results.items():
        for name, s in sets.items():
            rows.append(f"| {model} | {name} | {fmt(s['ap50'])} | {fmt(s['precision'])} | "
                        f"{fmt(s['recall'])} | {fmt(s['small_recall'])} | {s['n_gt']} | "
                        f"{s['n_small']} |")
    return "\n".join(rows) + "\n"
