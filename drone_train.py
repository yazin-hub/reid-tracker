"""drone_train.py - training the drone detectors (Ultralytics), kept small and testable.

quick_check  1 epoch on a FRACTION of train per model, then a timed validation on full val.
             Measures seconds and GPU memory, so a full run's time and cost can be
             estimated BEFORE paying for it (estimate_run).
train_full   step 1: one model on DUT train. Early stopping + best.pt are decided by the
             STOP-SIGNAL val set = DUT clean val + ~5 spread frames per Anti-UAV val clip
             (both honest: no twins in DUT train; balanced so Anti-UAV's big drones do not
             dominate). A copy every save_period epochs for the per-size check afterwards.

Runs on the Mac (free smoke test on a tiny linked subset, CPU) and on Modal
(modal_drone.py::quickcheck, data staged on the container's local disk).

USAGE (Mac smoke test)
    .venv/bin/python drone_train.py --dataset /tmp/dut-tiny --out /tmp/qc --imgsz 160 \
        --models yolo26n.pt --device cpu
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from convert_voc import data_yaml

CONFIG_PATH = Path(__file__).with_name("drone_config.yaml")


def write_data_yaml(root: Path) -> Path:
    """data.yaml whose `path:` is `root` (the copy the trainer reads, e.g. local disk)."""
    path = root / "data.yaml"
    path.write_text(data_yaml(root))
    return path


def spread_pick(items: list, n: int) -> list:
    """n evenly spaced items starting with the first (all of them if fewer than n)."""
    if len(items) <= n:
        return list(items)
    return [items[i * len(items) // n] for i in range(n)]


def stop_val_paths(dut_root: Path, dut_clean_list: str, antiuav_root: Path,
                   antiuav_val_stems: list[str], per_clip: int) -> list[str]:
    """Absolute image paths of the stop-signal val set (absolute: no './' ambiguity)."""
    by_clip: dict[str, list[str]] = {}
    for stem in sorted(antiuav_val_stems):
        by_clip.setdefault(stem.rsplit("_", 1)[0], []).append(stem)
    au = [f"{antiuav_root}/images/val/{s}.jpg"
          for clip in sorted(by_clip) for s in spread_pick(by_clip[clip], per_clip)]
    dut = [f"{dut_root}/{line.strip().removeprefix('./')}"
           for line in dut_clean_list.splitlines() if line.strip()]
    return au + dut


def thin_per_clip(stems: list[str], every: int) -> list[str]:
    """Keep every `every`-th kept frame of each video (first frame always kept), so every video
    and scene stays in training with fewer near-identical frames. Stem = <clip>_<frame>."""
    by_clip: dict[str, list[str]] = {}
    for stem in stems:
        by_clip.setdefault(stem.rsplit("_", 1)[0], []).append(stem)
    return [s for clip in sorted(by_clip)
            for s in sorted(by_clip[clip], key=lambda x: int(x.rsplit("_", 1)[1]))[::every]]


def train_list_paths(sources: list[tuple[Path, list[str]]]) -> list[str]:
    """Absolute train image paths from several YOLO folders (labels sit in labels/train)."""
    return [f"{root}/images/train/{stem}.jpg" for root, stems in sources for stem in stems]


def write_train_yaml(root: Path, train_dir: Path, val_paths: list[str]) -> Path:
    """val_stop.txt (one image path per line) + train.yaml pointing at it."""
    val_list = root / "val_stop.txt"
    val_list.write_text("".join(f"{p}\n" for p in val_paths))
    path = root / "train.yaml"
    path.write_text(f"path: {root}\ntrain: {train_dir}\nval: {val_list}\nnames:\n  0: UAV\n")
    return path


def summarize_results(csv_text: str) -> dict:
    """Best epochs from Ultralytics results.csv (column names have stray spaces)."""
    import csv
    import io

    rows = [{k.strip(): v.strip() for k, v in r.items()}
            for r in csv.DictReader(io.StringIO(csv_text))]
    if not rows:
        return {"epochs_run": 0}
    b50 = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))
    b95 = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return {"epochs_run": len(rows),
            "best_epoch_map50": int(float(b50["epoch"])),
            "best_map50": float(b50["metrics/mAP50(B)"]),
            "best_epoch_map50_95": int(float(b95["epoch"])),
            "best_map50_95": float(b95["metrics/mAP50-95(B)"])}


class StopRequested(RuntimeError):
    """Raised between epochs when a STOP file exists: a clean, NON-retried stop on Modal
    (stopping the container makes Modal re-run the job; a Python exception does not)."""


def check_stop_file(path: Path) -> None:
    if path.exists():
        raise StopRequested(f"stop requested by {path}")


TRAIN_KEYS = ("imgsz", "batch", "optimizer", "lr0", "name", "val", "patience")  # what an experiment may change


def train_args(cfg_t: dict, weights: str, overrides: dict | None = None) -> dict:
    """Ultralytics train() arguments: the locked config plus an experiment's overrides."""
    extra = {k: v for k, v in (overrides or {}).items() if k in TRAIN_KEYS}
    return {"epochs": cfg_t["max_epochs"], "patience": cfg_t["patience"],
            "imgsz": cfg_t["imgsz"], "batch": cfg_t["batch"], "workers": cfg_t["workers"],
            "save_period": cfg_t["save_period"], "seed": cfg_t["seed"],
            "name": Path(weights).stem, **extra}


def resume_weights(run_dir: Path, max_epochs: int) -> Path | None:
    """last.pt of an UNFINISHED run (Modal restarted the job), else None = start fresh.
    Limit: an early-stopped run also logs fewer epochs; use a new run name for a new run."""
    last, csv = run_dir / "weights" / "last.pt", run_dir / "results.csv"
    if not (last.exists() and csv.exists()):
        return None
    done = len(csv.read_text().strip().splitlines()) - 1  # minus the header
    return last if done < max_epochs else None


def train_full(cfg_t: dict, data: Path, weights: str, project: Path, device: str | None = None,
               on_epoch_end=None, overrides: dict | None = None) -> dict:
    """Train ONE model; returns the results summary. `on_epoch_end` (optional) runs after every
    epoch, e.g. to save progress to the Modal Volume and check for a STOP file."""
    from ultralytics import RTDETR, YOLO

    args = train_args(cfg_t, weights, overrides)
    resume = resume_weights(project / args["name"], args["epochs"])
    model = (RTDETR if weights.startswith("rtdetr") else YOLO)(str(resume or weights))
    if on_epoch_end is not None:
        model.add_callback("on_fit_epoch_end", lambda trainer: on_epoch_end())
    if resume is not None:  # continue where the restarted job stopped (same args, from last.pt)
        print(f"resuming {args['name']} from {resume}", flush=True)
        model.train(resume=True)
    else:
        model.train(data=str(data), project=str(project), exist_ok=True, device=device,
                    verbose=False, **args)
    return summarize_results((project / args["name"] / "results.csv").read_text())


def estimate_run(train_s: float, fraction: float, val_s: float, epochs: int,
                 dollars_per_hour: float) -> tuple[float, float]:
    """(hours, dollars) for `epochs` full epochs, each = train on all data + one validation."""
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    hours = epochs * (train_s / fraction + val_s) / 3600
    return hours, hours * dollars_per_hour


def quick_check(cfg_t: dict, data: Path, out: Path, device: str | None = None) -> dict:
    """Per model: seconds for 1 epoch on cfg_t['quick_fraction'] of train, seconds for one
    validation, peak GPU memory, and AP50 after that short training (a sanity check only)."""
    import torch
    from ultralytics import RTDETR, YOLO

    results = {}
    for weights in cfg_t["models"]:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model = (RTDETR if weights.startswith("rtdetr") else YOLO)(weights)
        start = time.perf_counter()
        model.train(data=str(data), epochs=1, fraction=cfg_t["quick_fraction"],
                    imgsz=cfg_t["imgsz"], batch=cfg_t["batch"], workers=cfg_t["workers"],
                    val=False, plots=False, project=str(out), name=Path(weights).stem,
                    exist_ok=True, device=device, verbose=False)
        train_s = time.perf_counter() - start
        start = time.perf_counter()
        metrics = model.val(data=str(data), imgsz=cfg_t["imgsz"], batch=cfg_t["batch"],
                            device=device, plots=False, verbose=False)
        val_s = time.perf_counter() - start
        gpu_gb = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
        results[weights] = {"train_s": round(train_s, 1), "val_s": round(val_s, 1),
                            "gpu_gb": round(gpu_gb, 2),
                            "ap50_after_quick": round(float(metrics.box.map50), 4)}
        print(f"{weights}: {results[weights]}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick training check (smoke test)")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, help="override (e.g. 160 on a Mac CPU)")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    import yaml  # type: ignore[import-untyped]  # Mac only: not installed on Modal

    cfg_t = yaml.safe_load(CONFIG_PATH.read_text())["train"]
    cfg_t = {**cfg_t, "quick_fraction": 1.0, "workers": 0,
             **({"imgsz": args.imgsz} if args.imgsz else {}),
             **({"models": args.models} if args.models else {})}
    data = write_data_yaml(args.dataset.expanduser())
    print(json.dumps(quick_check(cfg_t, data, args.out.expanduser(), args.device), indent=2))


if __name__ == "__main__":
    main()
