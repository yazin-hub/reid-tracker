"""convert_voc.py - Drone step D2: DUT Anti-UAV Pascal VOC XML labels -> YOLO txt labels.

WHAT IT DOES
    DUT gives one XML per image with box corners in pixels (xmin ymin xmax ymax).
    Ultralytics YOLO / RT-DETR read one .txt per image, one line per object:
        class x_centre y_centre width height      (all fractions of the image, 0-1)
    Fractions stay right at any training size (640 or 1280).
      - box 1 px past the edge (721 on a 720 image)  -> clamped to the edge
      - zero-size box (one in val)                    -> skipped, reported
      - image with no drone                           -> EMPTY .txt ("nothing here")
      - unknown class name                            -> stop (never guess)
    The raw dataset is never changed: images are HARD-LINKED into YOLO's folder layout
    (same file, no extra disk, uploads like a normal file), labels are new small files.

INPUTS
    --src ~/Desktop/omokai/drone/data/dut-dataset   (train|val|test / img/*.jpg + xml/*.xml)
    --out ~/Desktop/omokai/drone/data/dut-yolo

OUTPUTS
    out/images/<split>/*.jpg  out/labels/<split>/*.txt  out/data.yaml  + a printed report

WHAT TO CHECK IF IT BREAKS
    - Boxes off the drone when drawn back: x/y or width/height swapped, or the wrong W/H.
    - YOLO finds no labels: folders must be images/ and labels/ (YOLO swaps the names).
    - "Invalid cross-device link": --out must be on the same disk as --src (hard links).
"""

import argparse
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

CLASSES = {"UAV": 0}  # DUT has one class
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class VocBox:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class VocLabel:
    width: int
    height: int
    boxes: tuple[VocBox, ...]


@dataclass(frozen=True)
class SplitReport:
    split: str
    images: int                       # images with a label written
    lines: int                        # drone lines written
    clamped: int                      # boxes pulled back inside the image
    empty: int                        # images with no drone (empty .txt)
    skipped: tuple[str, ...]          # xml files that had a zero-size box dropped
    missing_images: tuple[str, ...]   # label without its image


# ---- one file -----------------------------------------------------------------------------

def parse_voc(xml_text: str) -> VocLabel:
    root = ET.fromstring(xml_text)

    def number(node: ET.Element, tag: str) -> float:
        value = node.findtext(tag)
        if value is None:
            raise ValueError(f"missing <{tag}>")
        return float(value)

    size = root.find("size")
    if size is None:
        raise ValueError("missing <size>")
    boxes = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            raise ValueError("object without <bndbox>")
        boxes.append(VocBox(obj.findtext("name", default=""), number(box, "xmin"),
                            number(box, "ymin"), number(box, "xmax"), number(box, "ymax")))
    return VocLabel(int(number(size, "width")), int(number(size, "height")), tuple(boxes))


def clamp_box(box: VocBox, width: int, height: int) -> VocBox:
    return replace(box, x1=min(max(box.x1, 0), width), y1=min(max(box.y1, 0), height),
                   x2=min(max(box.x2, 0), width), y2=min(max(box.y2, 0), height))


def was_clamped(box: VocBox, width: int, height: int) -> bool:
    return clamp_box(box, width, height) != box


def to_yolo_line(box: VocBox, width: int, height: int) -> str | None:
    """'class xc yc w h' as fractions; None for a box with no area."""
    if box.name not in CLASSES:
        raise ValueError(f"unknown class {box.name!r} (known: {sorted(CLASSES)})")
    b = clamp_box(box, width, height)
    w, h = b.x2 - b.x1, b.y2 - b.y1
    if w <= 0 or h <= 0:
        return None
    xc, yc = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
    return (f"{CLASSES[box.name]} {xc / width:.6f} {yc / height:.6f} "
            f"{w / width:.6f} {h / height:.6f}")


# ---- a whole split ------------------------------------------------------------------------

def convert_split(src: Path, out: Path, split: str) -> SplitReport:
    img_dir = src / split / "img"
    img_out, lbl_out = out / "images" / split, out / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    images = lines = clamped = empty = 0
    skipped: list[str] = []
    missing: list[str] = []
    for xml_path in sorted((src / split / "xml").glob("*.xml")):
        image = img_dir / f"{xml_path.stem}.jpg"
        if not image.exists():
            missing.append(image.name)
            continue
        label = parse_voc(xml_path.read_text())
        written = [to_yolo_line(b, label.width, label.height) for b in label.boxes]
        kept = [line for line in written if line is not None]
        if len(kept) < len(written):
            skipped.append(xml_path.name)
        clamped += sum(was_clamped(b, label.width, label.height) for b in label.boxes)
        (lbl_out / f"{xml_path.stem}.txt").write_text("".join(f"{x}\n" for x in kept))
        target = img_out / image.name
        if not target.exists():
            os.link(image, target)
        images, lines, empty = images + 1, lines + len(kept), empty + (not label.boxes)
    return SplitReport(split, images, lines, clamped, empty, tuple(skipped), tuple(missing))


def data_yaml(out: Path) -> str:
    """The file YOLO reads: where the splits are and what class 0 means."""
    return (f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: UAV\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="DUT Anti-UAV VOC XML -> YOLO labels")
    parser.add_argument("--src", type=Path, default=Path("~/Desktop/omokai/drone/data/dut-dataset"))
    parser.add_argument("--out", type=Path, default=Path("~/Desktop/omokai/drone/data/dut-yolo"))
    args = parser.parse_args()
    src, out = args.src.expanduser(), args.out.expanduser()
    for split in SPLITS:
        r = convert_split(src, out, split)
        print(f"{split:5s}  images {r.images}  lines {r.lines}  clamped {r.clamped}  "
              f"empty {r.empty}  zero-size dropped in {list(r.skipped)}  "
              f"missing images {list(r.missing_images)}")
    (out / "data.yaml").write_text(data_yaml(out))
    print(f"wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
