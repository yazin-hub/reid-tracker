"""drone_leakage.py - how much of a trained model's DUT val score comes from leaked twins.

CONTROL-GROUP IDEA
    The untrained baseline never saw DUT train, so it CANNOT have memorised twins. Its gap
    between full val and clean val (per drone size) is pure image difficulty. After training,
    the same gap minus the baseline gap = the leakage effect (extra points full val gets
    because its twins were in train). Per size, because clean val is mostly big drones.

USAGE
    .venv/bin/python drone_leakage.py --dataset ~/Desktop/omokai/drone/data/dut-yolo \
        --baseline <01-baseline>/boxes/yolo26s.json --trained <09-eval-val>/yolo26s/boxes-dut/yolo26s.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from drone_eval import DEFAULT_CONF, image_keys_from_list, recall_by_size

Counts = Mapping[str, tuple[int, int]]  # size group -> (found, total)


def rate(found_total: tuple[int, int]) -> float | None:
    found, total = found_total
    return found / total if total else None


def leakage_effect(base: Mapping[str, Counts], trained: Mapping[str, Counts]) -> dict:
    """Per size group: baseline gap, trained gap (full - clean recall) and their difference."""
    out: dict[str, dict[str, float | None]] = {}
    for group in base["full"]:
        rates = [rate(x[k][group]) for x in (base, trained) for k in ("full", "clean")]
        if any(r is None for r in rates):
            out[group] = {"baseline_gap": None, "trained_gap": None, "leakage_effect": None}
            continue
        bf, bc, tf, tc = (float(r) for r in rates if r is not None)
        out[group] = {"baseline_gap": bf - bc, "trained_gap": tf - tc,
                      "leakage_effect": (tf - tc) - (bf - bc)}
    return out


def full_and_clean(dataset: Path, boxes: Path, conf: float) -> dict[str, dict]:
    """Recall by size on full DUT val and on the clean subset, from saved boxes."""
    from drone_viz import load_gts, load_preds

    preds = load_preds(boxes)
    keys = sorted(k for k in preds if k.startswith("val/"))
    gts = load_gts(dataset, keys)
    clean = image_keys_from_list((dataset / "val_clean.txt").read_text())
    return {"full": recall_by_size([(gts[k], preds[k]) for k in keys], conf),
            "clean": recall_by_size([(gts[k], preds[k]) for k in keys if k in clean], conf)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage effect per drone size (control group)")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    args = parser.parse_args()
    dataset = args.dataset.expanduser()
    base = full_and_clean(dataset, args.baseline.expanduser(), args.conf)
    trained = full_and_clean(dataset, args.trained.expanduser(), args.conf)
    print(json.dumps({"baseline": base, "trained": trained,
                      "effect": leakage_effect(base, trained)}, indent=2))


if __name__ == "__main__":
    main()
