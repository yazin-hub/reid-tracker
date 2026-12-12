"""drone_baseline.py - the "BEFORE" measurement: untrained models predict, drone_eval scores.

Works on ANY dataset folder with the dut-yolo layout, so the same code runs
    - on the Mac on a few images (free smoke test before paying for a GPU), and
    - on Modal on the full Volume (modal_drone.py::baseline).

Each model predicts ONCE on the listed splits (val + test); the clean subsets are scored
from those same boxes, which saves GPU time. Raw boxes are saved as JSON for later
failure analysis (which drones were missed, which false alarms).

USAGE (Mac smoke test, a few images per split, CPU)
    .venv/bin/python drone_baseline.py --dataset ~/Desktop/omokai/drone/data/dut-yolo --limit 3 \
        --out /tmp/baseline-smoke --models yolo26n.pt
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path

from drone_eval import (
    Box,
    Pred,
    image_key,
    image_keys_from_list,
    label_text_to_boxes,
    score_sets,
    scores_table,
)

CONFIG_PATH = Path(__file__).with_name("drone_config.yaml")
BATCH = 32  # images per predict call. Ultralytics took a 4,800-path list as ONE batch
#            (22 GB GPU memory, 2026-12-11), so we cut the list into chunks ourselves.
PROGRESS_EVERY = 25  # print a progress line every N batches


def chunks(items: list[str], size: int) -> Iterator[list[str]]:
    """Fixed-size pieces of a list; the last piece may be shorter."""
    for start in range(0, len(items), size):
        yield items[start:start + size]


def image_sets(cfg_b: dict, dataset: Path, limit: int | None) -> tuple[list[Path], dict]:
    """Image paths to predict on, and {set name: image keys} to score (clean = subset)."""
    paths = [p for split in cfg_b["splits"]
             for p in sorted((dataset / "images" / split).glob("*.jpg"))[:limit]]
    keys = {image_key(str(p)) for p in paths}
    sets = {s: {image_key(str(p)) for p in paths if p.parent.name == s} for s in cfg_b["splits"]}
    for name, list_file in cfg_b["subsets"].items():
        sets[name] = image_keys_from_list((dataset / list_file).read_text()) & keys
    return paths, sets


def predict_boxes(weights: str, paths: list[Path], cfg_b: dict, dataset: Path,
                  gts: dict[str, list[Box]]) -> dict[str, list[Pred]]:
    """One model over all paths. Fills `gts` (labels need the real image size) on the way."""
    from ultralytics import RTDETR, YOLO

    model = (RTDETR if "rtdetr" in Path(weights).as_posix() else YOLO)(weights)
    preds: dict[str, list[Pred]] = {}
    pieces = list(chunks([str(p) for p in paths], BATCH))
    for i, piece in enumerate(pieces, 1):
        if i % PROGRESS_EVERY == 0 or i == len(pieces):
            print(f"  {weights}: batch {i}/{len(pieces)}", flush=True)
        results = model.predict(source=piece, imgsz=cfg_b["imgsz"], conf=cfg_b["predict_conf"],
                                max_det=cfg_b["max_det"], agnostic_nms=cfg_b["agnostic_nms"],
                                batch=len(piece), verbose=False)
        _collect(results, weights, dataset, gts, preds)
    return preds


def _collect(results: Iterable[object], weights: str, dataset: Path, gts: dict[str, list[Box]],
             preds: dict[str, list[Pred]]) -> None:
    """Ultralytics Results -> our Pred boxes; labels read once with the real image size."""
    from ultralytics.engine.results import Results

    for r in results:
        if not isinstance(r, Results) or r.boxes is None:
            raise TypeError(f"{weights}: expected detection Results with boxes, got {type(r)}")
        key = image_key(r.path)
        if key not in gts:
            height, width = r.orig_shape
            split, stem = key.split("/")
            label = dataset / "labels" / split / f"{stem}.txt"
            gts[key] = label_text_to_boxes(label.read_text(), width, height)
        boxes = r.boxes.cpu()
        preds[key] = [Pred(Box(*xy), c)
                      for xy, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True)]


def run_models(cfg_b: dict, dataset: Path, out_dir: Path, limit: int | None = None) -> dict:
    """{model: {set: Scores dict, '_speed': {...}}}; raw boxes -> out_dir/<model>.json."""
    paths, sets = image_sets(cfg_b, dataset, limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    gts: dict[str, list[Box]] = {}
    results: dict[str, dict] = {}
    for weights in cfg_b["models"]:
        start = time.perf_counter()
        preds = predict_boxes(weights, paths, cfg_b, dataset, gts)
        seconds = time.perf_counter() - start
        scores = score_sets(gts, preds, sets, cfg_b["score_conf"], cfg_b["iou_hit"])
        results[weights] = {name: asdict(s) for name, s in scores.items()}
        results[weights]["_speed"] = {"images": len(paths), "seconds": round(seconds, 1)}
        raw = {k: [[round(p.box.x1, 1), round(p.box.y1, 1), round(p.box.x2, 1),
                    round(p.box.y2, 1), round(p.conf, 4)] for p in v] for k, v in preds.items()}
        (out_dir / f"{Path(weights).stem}.json").write_text(json.dumps(raw))
        print(f"{weights}: {len(paths)} images in {seconds:.1f} s", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline smoke test on the Mac")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3, help="images per split")
    parser.add_argument("--models", nargs="+", help="override the models in the config")
    args = parser.parse_args()
    import yaml  # type: ignore[import-untyped]  # Mac only: not installed on Modal

    cfg_b = yaml.safe_load(CONFIG_PATH.read_text())["baseline"]
    if args.models:
        cfg_b = {**cfg_b, "models": args.models}
    results = run_models(cfg_b, args.dataset.expanduser(), args.out, args.limit)
    print(scores_table({m: {k: v for k, v in r.items() if k != "_speed"}
                        for m, r in results.items()}))


if __name__ == "__main__":
    main()
