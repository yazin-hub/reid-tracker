"""dataset_report.py - Drone step D2b: look at the WHOLE DUT dataset with code before training.

WHAT IT DOES
    Code summarises all 10,000 images and flags what a human should look at:
      - drone sizes per split (histogram) and where drones sit in the frame (heatmap)
      - odd box shapes (thinner than 1:5 or wider than 5:1): likely label mistakes
      - image brightness per split (day / dusk / fog)
      - LEAKAGE: for every val/test image, its most similar train image. DUT comes from
        videos; if near-identical frames sit in train AND test, the test score is inflated.
    Similarity = dHash fingerprint: shrink to 9x8 grey, 64 answers to "is this pixel brighter
    than its right neighbour?", count differing answers (0-5 = almost the same picture).
    Plain-sky images can look alike without being the same scene, so flagged pairs are SAVED
    SIDE BY SIDE for a human check: code flags, eyes decide.

INPUTS
    --src ~/Desktop/omokai/drone/data/dut-dataset (train|val|test / img + xml)

OUTPUTS
    --out ~/Desktop/omokai/drone/experiments/dut-report/ : report.md, *.png, pairs_*.jpg
    (outside git: it shows dataset images)

WHAT TO CHECK IF IT BREAKS
    - Thousands of "duplicates": the limit is too loose for plain skies; look at the pairs.
    - Slow: reading 10,000 images; IMREAD_REDUCED_GRAYSCALE_8 decodes at 1/8 size to help.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd  # type: ignore[import-untyped]  # no pandas-stubs installed

import convert_voc  # D2: parse_voc, clamp_box

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt

SPLITS = ("train", "val", "test")
LIMITS = (2, 5, 10)        # fingerprint differences (of 64) counted as near-duplicate
ODD_ASPECT = 5.0           # boxes thinner than 1:5 or wider than 5:1 get flagged
SMALL_PX = 32              # "small drone" line used in the whole drone plan


# ---- fingerprints -------------------------------------------------------------------------

def dhash(gray: np.ndarray) -> int:
    """64-bit difference hash: robust to size and brightness, not to mirroring or new scenes."""
    tiny = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (tiny[:, 1:] > tiny[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How many of the 64 answers differ (works element-wise / with broadcasting)."""
    return np.bitwise_count(np.bitwise_xor(a, b)).astype(np.int64)


def nearest(query: np.ndarray, pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each query fingerprint: distance to, and index of, the closest pool fingerprint."""
    dist = np.empty(len(query), np.int64)
    idx = np.empty(len(query), np.int64)
    for i, q in enumerate(query):  # one row at a time: 2,600 x 5,200 stays small in memory
        row = hamming(pool, q)
        idx[i] = int(np.argmin(row))
        dist[i] = row[idx[i]]
    return dist, idx


def leakage_counts(dist: np.ndarray, limits: tuple[int, ...]) -> dict[int, int]:
    return {limit: int((dist <= limit).sum()) for limit in limits}


# ---- tables -------------------------------------------------------------------------------

def box_table(src: Path, splits: tuple[str, ...]) -> pd.DataFrame:
    """One row per usable drone box (zero-size boxes skipped, edges clamped like D2)."""
    rows = []
    for split in splits:
        for xml_path in sorted((src / split / "xml").glob("*.xml")):
            label = convert_voc.parse_voc(xml_path.read_text())
            for raw in label.boxes:
                b = convert_voc.clamp_box(raw, label.width, label.height)
                w, h = b.x2 - b.x1, b.y2 - b.y1
                if w <= 0 or h <= 0:
                    continue
                rows.append({"split": split, "stem": xml_path.stem, "width": label.width,
                             "height": label.height, "side": (w * h) ** 0.5, "aspect": w / h,
                             "xc": (b.x1 + b.x2) / 2 / label.width,
                             "yc": (b.y1 + b.y2) / 2 / label.height})
    return pd.DataFrame(rows)


def odd_shapes(table: pd.DataFrame) -> pd.DataFrame:
    return table[(table["aspect"] > ODD_ASPECT) | (table["aspect"] < 1 / ODD_ASPECT)]


def image_table(src: Path, split: str) -> pd.DataFrame:
    """Fingerprint + mean brightness per image (decoded at 1/8 size: fast)."""
    rows = []
    for path in sorted((src / split / "img").glob("*.jpg")):
        gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if gray is None:
            raise ValueError(f"cannot read {path}")
        rows.append({"split": split, "stem": path.stem, "hash": dhash(gray),
                     "brightness": float(gray.mean())})
    return pd.DataFrame(rows)


# ---- pictures -----------------------------------------------------------------------------

def save_charts(boxes: pd.DataFrame, images: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.logspace(np.log10(4), np.log10(2000), 40).tolist()  # log-spaced: 4 px .. 2000 px
    for split in SPLITS:
        ax.hist(boxes.loc[boxes["split"] == split, "side"], bins=bins, histtype="step",
                density=True, label=split, linewidth=2)
    ax.axvline(SMALL_PX, color="grey", linestyle="--", label=f"{SMALL_PX} px")
    ax.set(xscale="log", xlabel="drone size (sqrt of box area, px)", ylabel="share",
           title="Drone sizes per split")
    ax.legend()
    fig.savefig(out / "sizes.png", dpi=120, bbox_inches="tight")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, split in zip(axes, SPLITS, strict=True):
        part = boxes[boxes["split"] == split]
        ax.hist2d(part["xc"], part["yc"], bins=24, range=[[0, 1], [0, 1]], cmap="magma")
        ax.set(title=f"{split}: drone centres", xlabel="x (fraction)", ylabel="y (fraction)")
        ax.invert_yaxis()  # top of the image at the top
    fig.savefig(out / "positions.png", dpi=120, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8, 4))
    for split in SPLITS:
        ax.hist(images.loc[images["split"] == split, "brightness"], bins=40, range=(0, 255),
                histtype="step", density=True, label=split, linewidth=2)
    ax.set(xlabel="mean brightness (0 black - 255 white)", ylabel="share",
           title="Image brightness per split")
    ax.legend()
    fig.savefig(out / "brightness.png", dpi=120, bbox_inches="tight")
    plt.close("all")


def save_pairs(src: Path, pairs: pd.DataFrame, path: Path) -> None:
    """Flagged pairs side by side (query left, closest train image right) for an eye check."""
    tiles = []
    for row in pairs.itertuples():
        left = cv2.imread(str(src / row.split / "img" / f"{row.stem}.jpg"))
        right = cv2.imread(str(src / "train" / "img" / f"{row.train_stem}.jpg"))
        pair = np.hstack([cv2.resize(left, (400, 225)), cv2.resize(right, (400, 225))])
        cv2.putText(pair, f"{row.split}/{row.stem} vs train/{row.train_stem}  diff {row.dist}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(pair)
    if tiles:
        cv2.imwrite(str(path), np.vstack(tiles))


# ---- report -------------------------------------------------------------------------------

def leakage(images: pd.DataFrame, split: str, pool: str = "train") -> pd.DataFrame:
    """Each `split` image + its closest image in `pool` (train_stem = that image's name)."""
    base = images[images["split"] == pool].reset_index(drop=True)
    query = images[images["split"] == split].reset_index(drop=True)
    dist, idx = nearest(query["hash"].to_numpy(np.uint64), base["hash"].to_numpy(np.uint64))
    return query.assign(dist=dist, train_stem=base.loc[idx, "stem"].to_numpy())


def size_lines(boxes: pd.DataFrame) -> list[str]:
    lines = ["| split | boxes | median px | < 16 px | < 32 px | < 64 px |", "|---|---|---|---|---|---|"]
    for split in SPLITS:
        side = boxes.loc[boxes["split"] == split, "side"]
        lines.append(f"| {split} | {len(side)} | {side.median():.0f} | {(side < 16).mean():.0%} "
                     f"| {(side < 32).mean():.0%} | {(side < 64).mean():.0%} |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Whole-dataset report for DUT Anti-UAV")
    parser.add_argument("--src", type=Path, default=Path("~/Desktop/omokai/drone/data/dut-dataset"))
    parser.add_argument("--out", type=Path,
                        default=Path("~/Desktop/omokai/drone/experiments/dut-report"))
    args = parser.parse_args()
    src, out = args.src.expanduser(), args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    boxes = box_table(src, SPLITS)
    images = pd.concat([image_table(src, s) for s in SPLITS], ignore_index=True)
    save_charts(boxes, images, out)
    odd = odd_shapes(boxes)
    report = ["# DUT Anti-UAV dataset report (D2b)", "", "## Drone sizes", *size_lines(boxes),
              "", f"## Odd box shapes (aspect > {ODD_ASPECT:.0f}:1): {len(odd)}",
              *[f"- {r.split}/{r.stem}: aspect {r.aspect:.2f}, {r.side:.0f} px"
                for r in odd.itertuples()],
              "", "## Brightness (mean 0-255)",
              *[f"- {s}: median {images.loc[images['split'] == s, 'brightness'].median():.0f}"
                for s in SPLITS],
              "", "## Leakage: closest train image (fingerprint differences of 64)"]
    for split in ("val", "test"):
        near = leakage(images, split)
        counts = leakage_counts(near["dist"].to_numpy(), LIMITS)
        report.append(f"- {split} ({len(near)} images): " + ", ".join(
            f"<= {k}: {v} ({v / len(near):.0%})" for k, v in counts.items()))
        flagged = near.sort_values("dist")
        save_pairs(src, flagged.head(8), out / f"pairs_{split}_closest.jpg")
        middle = flagged[flagged["dist"].between(LIMITS[1] + 1, LIMITS[2])]
        save_pairs(src, middle.head(8), out / f"pairs_{split}_borderline.jpg")
        near.to_csv(out / f"leakage_{split}.csv", index=False)
    vt = leakage(images, "test", pool="val")  # do the choosing set and the exam share scenes?
    counts = leakage_counts(vt["dist"].to_numpy(), LIMITS)
    report.append(f"- test vs VAL ({len(vt)} images): " + ", ".join(
        f"<= {k}: {v} ({v / len(vt):.0%})" for k, v in counts.items()))
    clean = {s: leakage(images, s) for s in ("val", "test")}
    report.append(f"- clean (> {LIMITS[2]} from every train image): " + ", ".join(
        f"{s} {int((d['dist'] > LIMITS[2]).sum())}" for s, d in clean.items()))
    (out / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
