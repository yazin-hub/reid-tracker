"""drone_viz.py - SEE the drone results: example image pages (A) and charts (B).

(A) Pages of zoomed-in tiles per model: GREEN = real drone, RED = model box (conf >= 0.25).
    missed_small / missed_big   drones the model did not find (even spread over the set)
    false_alarms                the model's MOST confident wrong boxes (most informative)
    hits_small                  tiny drones it did find
    Each tile is a square crop ~4x the box (at least 128 px) so a 10 px drone is visible.
(B) Charts: recall per size group per model (val), and val vs val_clean per size group
    (the fair way to compare full vs clean, because clean has mostly big drones).

Inputs are the saved boxes from the baseline (or later the trained models) + the dataset
on the Mac. Outputs go OUTSIDE git.

USAGE
    RUN=~/Desktop/omokai/reid-experiments/drone-results/01-baseline-2026-12-11
    .venv/bin/python drone_viz.py --dataset ~/Desktop/omokai/dut-yolo \
        --boxes $RUN/boxes --out $RUN/visuals
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from drone_eval import (
    DEFAULT_CONF,
    IOU_HIT,
    SIZE_BUCKETS,
    Box,
    Pred,
    image_keys_from_list,
    label_text_to_boxes,
    match_pairs,
    recall_by_size,
    size_bucket,
)

TILE = 256          # pixels per tile in a page
COLS = 6            # tiles per row
PER_PAGE = 24       # tiles per page
GREEN, RED = (0, 200, 0), (0, 0, 255)  # OpenCV colours are BGR


@dataclass(frozen=True)
class Example:
    key: str            # 'val/00001'
    kind: str           # 'hit' | 'miss' | 'false_alarm'
    box: Box            # the drone (miss) or the model's box (hit, false alarm)
    conf: float | None  # None for a miss
    bucket: str         # small | medium | large


def load_preds(path: Path) -> dict[str, list[Pred]]:
    """Saved baseline boxes: {key: [[x1, y1, x2, y2, conf], ...]}."""
    raw = json.loads(path.read_text())
    return {k: [Pred(Box(*row[:4]), row[4]) for row in rows] for k, rows in raw.items()}


def load_gts(dataset: Path, keys: Iterable[str]) -> dict[str, list[Box]]:
    """Real drone boxes in pixels; the image size comes from the jpg header (fast)."""
    from PIL import Image

    gts = {}
    for key in keys:
        split, stem = key.split("/")
        with Image.open(dataset / "images" / split / f"{stem}.jpg") as im:
            width, height = im.size
        label = (dataset / "labels" / split / f"{stem}.txt").read_text()
        gts[key] = label_text_to_boxes(label, width, height)
    return gts


def outcomes(gts: Mapping[str, Sequence[Box]], preds: Mapping[str, Sequence[Pred]],
             conf: float = DEFAULT_CONF, iou_hit: float = IOU_HIT) -> list[Example]:
    """Every hit, miss and false alarm in the set, at one confidence threshold."""
    out: list[Example] = []
    for key, boxes in gts.items():
        kept = [p for p in preds.get(key, []) if p.conf >= conf]
        pairs, found = match_pairs(boxes, kept, iou_hit)
        out += [Example(key, "hit" if hit else "false_alarm", p.box, p.conf, size_bucket(p.box))
                for p, hit in pairs]
        out += [Example(key, "miss", gt, None, size_bucket(gt))
                for gt, was_found in zip(boxes, found, strict=True) if not was_found]
    return out


def pick(examples: Sequence[Example], kind: str, buckets: set[str] | None,
         n: int) -> list[Example]:
    """n examples of one kind: false alarms most confident first, others evenly spread."""
    chosen = [e for e in examples if e.kind == kind and (buckets is None or e.bucket in buckets)]
    if kind == "false_alarm":
        return sorted(chosen, key=lambda e: -(e.conf or 0.0))[:n]
    chosen.sort(key=lambda e: e.key)
    if len(chosen) <= n:
        return chosen
    return [chosen[i * len(chosen) // n] for i in range(n)]


def crop_window(box: Box, width: int, height: int, scale: float = 4.0,
                min_side: int = 128) -> tuple[int, int, int, int]:
    """Square-ish crop around the box, `scale` x its size, kept inside the image."""
    side = max(min_side, scale * max(box.x2 - box.x1, box.y2 - box.y1))
    side_x, side_y = min(side, width), min(side, height)
    cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    x1 = int(min(max(round(cx - side_x / 2), 0), width - side_x))
    y1 = int(min(max(round(cy - side_y / 2), 0), height - side_y))
    return x1, y1, int(x1 + side_x), int(y1 + side_y)


def draw_tile(image: np.ndarray, ex: Example, gts: Sequence[Box],
              kept: Sequence[Pred]) -> np.ndarray:
    """One TILE x TILE picture: crop around the example, all real (green) and model (red)
    boxes drawn, caption with the image name, drone size and confidence."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = crop_window(ex.box, width, height)
    crop = cv2.resize(image[y1:y2, x1:x2], (TILE, TILE), interpolation=cv2.INTER_NEAREST)
    sx, sy = TILE / (x2 - x1), TILE / (y2 - y1)

    def rect(b: Box, colour: tuple[int, int, int]) -> None:
        p1 = (int((b.x1 - x1) * sx), int((b.y1 - y1) * sy))
        p2 = (int((b.x2 - x1) * sx), int((b.y2 - y1) * sy))
        cv2.rectangle(crop, p1, p2, colour, 2)

    for gt in gts:
        rect(gt, GREEN)
    for p in kept:
        rect(p.box, RED)
    side = int(((ex.box.x2 - ex.box.x1) * (ex.box.y2 - ex.box.y1)) ** 0.5)
    caption = f"{ex.key} {side}px" + ("" if ex.conf is None else f" c{ex.conf:.2f}")
    cv2.rectangle(crop, (0, 0), (TILE, 18), (0, 0, 0), -1)
    cv2.putText(crop, caption, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return crop


def make_grid(tiles: Sequence[np.ndarray], cols: int = COLS) -> np.ndarray:
    """Tiles in rows of `cols`; the last row is padded with black."""
    if not tiles:
        raise ValueError("no tiles to put in a grid")
    blank = np.zeros_like(tiles[0])
    padded = list(tiles) + [blank] * (-len(tiles) % cols)
    rows = [np.hstack(padded[i:i + cols]) for i in range(0, len(padded), cols)]
    return np.vstack(rows)


def recall_chart(data: Mapping[str, Mapping[str, tuple[int, int]]], title: str,
                 out: Path) -> Path:
    """Grouped bars: one group per size, one bar per series; the drone count on each bar."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / max(len(data), 1)
    for i, (series, groups) in enumerate(data.items()):
        xs = [g + i * width for g in range(len(SIZE_BUCKETS))]
        vals = [groups[b][0] / groups[b][1] if groups[b][1] else 0.0 for b in SIZE_BUCKETS]
        bars = ax.bar(xs, vals, width, label=series)
        for bar, b in zip(bars, SIZE_BUCKETS, strict=True):
            ax.annotate(f"n={groups[b][1]}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks([g + width * (len(data) - 1) / 2 for g in range(len(SIZE_BUCKETS))],
                  [f"{b}\n({'<32' if b == 'small' else '32-96' if b == 'medium' else '>=96'} px)"
                   for b in SIZE_BUCKETS])
    ax.set(ylim=(0, 1.05), ylabel="recall (share of drones found)", title=title)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def write_page(dataset: Path, examples: Sequence[Example], gts: Mapping[str, Sequence[Box]],
               preds: Mapping[str, Sequence[Pred]], out: Path, conf: float) -> Path | None:
    """Draw the examples as one grid jpg; None if there is nothing to show."""
    tiles = []
    for ex in examples:
        split, stem = ex.key.split("/")
        image = cv2.imread(str(dataset / "images" / split / f"{stem}.jpg"))
        if image is None:
            raise FileNotFoundError(f"cannot read image {ex.key}")
        kept = [p for p in preds.get(ex.key, []) if p.conf >= conf]
        tiles.append(draw_tile(image, ex, gts[ex.key], kept))
    if not tiles:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), make_grid(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


PAGES = {  # page name -> (kind, size groups or None for all)
    "missed_small": ("miss", {"small"}),
    "missed_big": ("miss", {"medium", "large"}),
    "false_alarms": ("false_alarm", None),
    "hits_small": ("hit", {"small"}),
}


def make_visuals(dataset: Path, models: Mapping[str, Mapping[str, Sequence[Pred]]], out: Path,
                 label: str, split: str = "val", clean_list: str | None = "val_clean.txt",
                 conf: float = DEFAULT_CONF) -> dict:
    """Pages + charts for one split. The clean chart only if the clean list exists.
    Returns {series: recall_by_size} so the numbers can be printed and saved."""
    keys = sorted(k for k in next(iter(models.values())) if k.startswith(f"{split}/"))
    gts = load_gts(dataset, keys)
    clean_path = dataset / clean_list if clean_list else None
    clean = (image_keys_from_list(clean_path.read_text())
             if clean_path and clean_path.exists() else None)
    by_model, series = {}, {}
    for name, preds in models.items():
        by_model[name] = recall_by_size([(gts[k], preds.get(k, [])) for k in keys], conf)
        series[f"{name} {split}"] = by_model[name]
        if clean is not None:
            series[f"{name} {split}_clean"] = recall_by_size(
                [(gts[k], preds.get(k, [])) for k in keys if k in clean], conf)
        exs = outcomes({k: gts[k] for k in keys}, preds, conf)
        for page, (kind, buckets) in PAGES.items():
            path = write_page(dataset, pick(exs, kind, buckets, PER_PAGE), gts, preds,
                              out / f"{name}_{page}.jpg", conf)
            print(f"wrote {path}" if path else f"{name}_{page}: nothing to show", flush=True)
    recall_chart(by_model, f"Untrained models: recall by drone size ({label})",
                 out / "chart_recall_by_size.png")
    if clean is not None:
        recall_chart(series, f"Full {split} vs clean {split}, per drone size",
                     out / "chart_val_vs_clean.png")
    return series


def main() -> None:
    parser = argparse.ArgumentParser(description="Example pages + charts for drone results")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True, help="folder of <model>.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="DUT val", help="dataset name for chart titles")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    args = parser.parse_args()
    models = {p.stem: load_preds(p) for p in sorted(args.boxes.expanduser().glob("*.json"))}
    if not models:
        raise SystemExit(f"no <model>.json files in {args.boxes}")
    series = make_visuals(args.dataset.expanduser(), models, args.out.expanduser(), args.label,
                          conf=args.conf)
    print(json.dumps(series))


if __name__ == "__main__":
    main()
