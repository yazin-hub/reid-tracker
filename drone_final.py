"""drone_final.py - merge the FINAL TEST results into one before/after table + chart.

Input: the DUT/Anti-UAV job ({"dut": {weights: {set: Scores}}, "antiuav": {...}}) and the
Halmstad job ({run name: {"drones_by_distance": ..., "lookalike_alarms": ...}}).
Output: {model label: {measure: value}}, models in the order of `labels` (untrained -> step 1 ->
step 2), so the table reads left to right as "before -> after".
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

Row = dict[str, float | None]
LOOKALIKES = ("BIRD", "AIRPLANE", "HELICOPTER")
DISTANCES = ("CLOSE", "MEDIUM", "DISTANT")


def run_name(weights: str) -> str:
    """runs/<run>/weights/best.pt -> <run>; plain COCO weights -> their stem."""
    path = Path(weights)
    return path.parent.parent.name if path.name in ("best.pt", "last.pt") else path.stem


def combine_runs(*runs: Mapping) -> dict[str, dict]:
    """Join DUT/Anti-UAV results of several jobs (one job per image size) into one."""
    out: dict[str, dict] = {"dut": {}, "antiuav": {}}
    for run in runs:
        for d in ("dut", "antiuav"):
            if set(out[d]) & set(run[d]):
                raise ValueError(f"model scored twice in {d}: {set(out[d]) & set(run[d])}")
            out[d] = {**out[d], **run[d]}
    return out


def merge_final(dut_au: Mapping, halm: Mapping, labels: Mapping[str, str]) -> dict[str, Row]:
    """One flat row per model. A model missing from any result is an error (never blank)."""
    rows: dict[str, Row] = {}
    for weights, label in labels.items():
        dut, au, h = dut_au["dut"][weights], dut_au["antiuav"][weights], halm[run_name(weights)]
        row: Row = {
            "DUT test AP50": dut["test"]["ap50"],
            "DUT test recall": dut["test"]["recall"],
            "DUT test precision": dut["test"]["precision"],
            "DUT test tiny recall": dut["test"]["small_recall"],
            "DUT clean test AP50": dut["test_clean"]["ap50"],
            "DUT clean test recall": dut["test_clean"]["recall"],
            "Anti-UAV test AP50": au["test"]["ap50"],
            "Anti-UAV test recall": au["test"]["recall"],
            "Anti-UAV test precision": au["test"]["precision"],
        }
        by_dist = h["drones_by_distance"]
        for d in (*DISTANCES, "all"):
            if d in by_dist:
                row[f"Halmstad {d} recall"] = by_dist[d]["recall"]
        for d, s in h.get("drones_by_distance_iou01", {}).items():
            row[f"Halmstad {d} recall (IoU 0.1)"] = s["recall"]
        if "all" in by_dist:
            row["Halmstad drone precision"] = by_dist["all"]["precision"]
        for cls in LOOKALIKES:
            alarms = h["lookalike_alarms"].get(cls)
            if alarms:
                row[f"Halmstad {cls.lower()} frames with alarm"] = alarms["share"]
        rows[label] = row
    return rows


def final_table(rows: Mapping[str, Row]) -> str:
    """Markdown, one column per model (before -> after), one line per measure."""
    models = list(rows)
    measures = list(dict.fromkeys(m for r in rows.values() for m in r))
    lines = ["| measure | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for m in measures:
        cells = ["-" if rows[k].get(m) is None else f"{rows[k][m]:.3f}" for k in models]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def final_chart(rows: Mapping[str, Row], out: Path) -> Path:
    """Grouped bars: higher-is-better measures (alarm shares drawn separately, lower = better)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    measures = list(dict.fromkeys(m for r in rows.values() for m in r))
    good = [m for m in measures if "alarm" not in m]
    bad = [m for m in measures if "alarm" in m]
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.5), gridspec_kw={"width_ratios": [4, 1]})
    for ax, group, title in ((axes[0], good, "Final test (higher = better)"),
                             (axes[1], bad, "Look-alike alarms (lower = better)")):
        x, w = np.arange(len(group)), 0.8 / max(len(rows), 1)
        for i, (label, row) in enumerate(rows.items()):
            vals = [row.get(m) or 0.0 for m in group]
            bars = ax.bar(x + (i - (len(rows) - 1) / 2) * w, vals, w, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=6)
        ax.set_xticks(x, [m.replace(" test", "\ntest").replace("Halmstad ", "Halmstad\n")
                          for m in group], fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
