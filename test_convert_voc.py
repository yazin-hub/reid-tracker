"""Tests for convert_voc.py (drone step D2): DUT Pascal VOC XML -> YOLO txt.
Hand-calculated numbers on fake XML; a tiny fake dataset in a temp folder (no real images)."""

from pathlib import Path

import pytest

import convert_voc


def voc(width: int, height: int, *boxes: tuple[str, int, int, int, int]) -> str:
    objects = "".join(
        f"<object><name>{name}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
        f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
        for name, x1, y1, x2, y2 in boxes)
    return (f"<annotation><size><width>{width}</width><height>{height}</height>"
            f"<depth>3</depth></size>{objects}</annotation>")


EXAMPLE = voc(550, 412, ("UAV", 228, 155, 353, 245))  # the real train/xml/00001.xml


# ---- one box -> one line -------------------------------------------------------------------

def test_real_example_gives_the_hand_calculated_line() -> None:
    label = convert_voc.parse_voc(EXAMPLE)
    assert (label.width, label.height) == (550, 412)
    # x = (228+353)/2/550, y = (155+245)/2/412, w = 125/550, h = 90/412
    assert convert_voc.to_yolo_line(label.boxes[0], 550, 412) == \
        "0 0.528182 0.485437 0.227273 0.218447"


def test_box_one_pixel_past_the_edge_is_clamped() -> None:
    # real train/xml/00155.xml: ymax 513 on a 512-high image
    box = convert_voc.parse_voc(voc(1280, 512, ("UAV", 1124, 425, 1245, 513))).boxes[0]
    assert convert_voc.was_clamped(box, 1280, 512)
    assert convert_voc.to_yolo_line(box, 1280, 512) == \
        "0 0.925391 0.915039 0.094531 0.169922"  # y2 = 512: y = 468.5/512, h = 87/512


def test_box_inside_the_image_is_not_clamped() -> None:
    box = convert_voc.parse_voc(EXAMPLE).boxes[0]
    assert not convert_voc.was_clamped(box, 550, 412)


def test_zero_size_box_gives_no_line() -> None:
    box = convert_voc.parse_voc(voc(1920, 1080, ("UAV", 500, 300, 500, 340))).boxes[0]
    assert convert_voc.to_yolo_line(box, 1920, 1080) is None


def test_unknown_class_stops_instead_of_guessing() -> None:
    box = convert_voc.parse_voc(voc(640, 360, ("bird", 1, 1, 10, 10))).boxes[0]
    with pytest.raises(ValueError, match="bird"):
        convert_voc.to_yolo_line(box, 640, 360)


def test_image_without_drone_and_image_with_several() -> None:
    assert convert_voc.parse_voc(voc(640, 360)).boxes == ()
    two = convert_voc.parse_voc(voc(640, 360, ("UAV", 1, 1, 10, 10), ("UAV", 50, 50, 60, 60)))
    assert len(two.boxes) == 2


# ---- a whole split ---------------------------------------------------------------------------

@pytest.fixture
def fake_dut(tmp_path: Path) -> Path:
    """src/train/{img,xml}: normal, empty, zero-size + clamped, and a label without image."""
    src = tmp_path / "dut"
    (src / "train" / "img").mkdir(parents=True)
    (src / "train" / "xml").mkdir()
    labels = {"00001": EXAMPLE,
              "00002": voc(640, 360),
              "00003": voc(1280, 720, ("UAV", 0, 0, 0, 0), ("UAV", 600, 700, 640, 721)),
              "00004": EXAMPLE}
    for stem, text in labels.items():
        (src / "train" / "xml" / f"{stem}.xml").write_text(text)
        if stem != "00004":  # 00004 has a label but no image
            (src / "train" / "img" / f"{stem}.jpg").write_bytes(b"fake jpg " + stem.encode())
    return src


def test_split_writes_one_txt_per_image_in_yolo_folders(fake_dut: Path, tmp_path: Path) -> None:
    out = tmp_path / "yolo"
    report = convert_voc.convert_split(fake_dut, out, "train")
    labels = out / "labels" / "train"
    assert sorted(p.name for p in labels.iterdir()) == ["00001.txt", "00002.txt", "00003.txt"]
    assert (labels / "00001.txt").read_text() == "0 0.528182 0.485437 0.227273 0.218447\n"
    assert (labels / "00002.txt").read_text() == ""          # no drone: empty file
    assert len((labels / "00003.txt").read_text().splitlines()) == 1  # zero-size box dropped
    assert (report.images, report.lines, report.clamped, report.empty) == (3, 2, 1, 1)
    assert report.skipped == ("00003.xml",)
    assert report.missing_images == ("00004.jpg",)


def test_images_are_hard_links_and_the_raw_data_is_untouched(fake_dut: Path,
                                                             tmp_path: Path) -> None:
    out = tmp_path / "yolo"
    before = sorted(p.relative_to(fake_dut) for p in fake_dut.rglob("*"))
    convert_voc.convert_split(fake_dut, out, "train")
    raw = fake_dut / "train" / "img" / "00001.jpg"
    assert (out / "images" / "train" / "00001.jpg").samefile(raw)  # same file, no copy
    assert sorted(p.relative_to(fake_dut) for p in fake_dut.rglob("*")) == before


def test_running_twice_gives_the_same_result(fake_dut: Path, tmp_path: Path) -> None:
    out = tmp_path / "yolo"
    first = convert_voc.convert_split(fake_dut, out, "train")
    assert convert_voc.convert_split(fake_dut, out, "train") == first


def test_data_yaml_points_yolo_at_the_three_splits(tmp_path: Path) -> None:
    text = convert_voc.data_yaml(tmp_path)
    assert f"path: {tmp_path}" in text
    for line in ("train: images/train", "val: images/val", "test: images/test", "0: UAV"):
        assert line in text
