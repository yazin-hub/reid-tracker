"""Tests for dataset_report.py (drone step D2b): fingerprints, near-duplicates, box table.
Synthetic images and a tiny fake dataset; no real DUT files."""

from pathlib import Path

import numpy as np
import pytest

import dataset_report

GRADIENT = np.tile(np.linspace(0, 200, 320, dtype=np.uint8), (240, 1))  # dark -> bright
PATTERN = (np.indices((240, 320)).sum(axis=0) % 64 * 3).astype(np.uint8)  # diagonal stripes


def distance(a: int, b: int) -> int:
    return int(dataset_report.hamming(np.array([a], np.uint64), np.array([b], np.uint64))[0])


# ---- fingerprints ----------------------------------------------------------------------------

def test_same_image_gives_the_same_fingerprint() -> None:
    assert dataset_report.dhash(PATTERN) == dataset_report.dhash(PATTERN.copy())


def test_brighter_copy_is_still_a_near_duplicate() -> None:
    brighter = (PATTERN.astype(int) + 30).clip(0, 255).astype(np.uint8)
    assert distance(dataset_report.dhash(PATTERN), dataset_report.dhash(brighter)) <= 5


def test_mirrored_image_is_far_away() -> None:
    # dHash compares each pixel with its right neighbour: mirroring flips every answer
    assert distance(dataset_report.dhash(GRADIENT),
                    dataset_report.dhash(GRADIENT[:, ::-1])) > 50


def test_nearest_finds_the_closest_pool_image() -> None:
    pool = np.array([0b1111, 0b0000, 0b0111], dtype=np.uint64)
    query = np.array([0b0110], dtype=np.uint64)
    dist, idx = dataset_report.nearest(query, pool)
    assert (int(dist[0]), int(idx[0])) == (1, 2)  # 0110 vs 0111: one bit differs


def test_leakage_counts_test_images_under_each_limit() -> None:
    dist = np.array([0, 3, 5, 9, 30])
    assert dataset_report.leakage_counts(dist, (2, 5, 10)) == {2: 1, 5: 3, 10: 4}


# ---- box table -------------------------------------------------------------------------------

def voc(width: int, height: int, *boxes: tuple[int, int, int, int]) -> str:
    objects = "".join(f"<object><name>UAV</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin>"
                      f"<xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
                      for a, b, c, d in boxes)
    return (f"<annotation><size><width>{width}</width><height>{height}</height></size>"
            f"{objects}</annotation>")


@pytest.fixture
def fake_dut(tmp_path: Path) -> Path:
    xml = tmp_path / "train" / "xml"
    xml.mkdir(parents=True)
    (xml / "00001.xml").write_text(voc(1000, 500, (100, 100, 140, 120)))   # 40 x 20 drone
    (xml / "00002.xml").write_text(voc(1000, 500, (10, 10, 18, 74)))       # 8 x 64: odd shape
    (xml / "00003.xml").write_text(voc(1000, 500, (5, 5, 5, 9)))           # zero width: dropped
    return tmp_path


def test_box_table_has_one_row_per_usable_box(fake_dut: Path) -> None:
    table = dataset_report.box_table(fake_dut, ("train",))
    assert list(table["stem"]) == ["00001", "00002"]
    first = table.iloc[0]
    assert first["side"] == pytest.approx((40 * 20) ** 0.5)  # sqrt of the box area
    assert first["aspect"] == pytest.approx(2.0)             # width / height
    assert (first["xc"], first["yc"]) == (pytest.approx(0.12), pytest.approx(0.22))


def test_odd_shaped_boxes_are_flagged(fake_dut: Path) -> None:
    table = dataset_report.box_table(fake_dut, ("train",))
    assert list(dataset_report.odd_shapes(table)["stem"]) == ["00002"]  # 1:8 is too thin
