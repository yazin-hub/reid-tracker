"""drone_train.py - training the drone detectors (Ultralytics), kept small and testable.

quick_check  1 epoch on a FRACTION of train per model, then a timed validation on full val.
             Measures seconds and GPU memory, so a full run's time and cost can be
             estimated BEFORE paying for it (estimate_run).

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
