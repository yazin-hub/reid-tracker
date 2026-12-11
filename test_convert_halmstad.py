"""Tests for convert_halmstad.py (fake tiny videos, no real data)."""

import cv2
import numpy as np
import pytest

from convert_halmstad import block_split, convert_video, parse_video_name


def test_parse_video_name():
    assert parse_video_name("V_DRONE_017") == ("DRONE", 17)
    assert parse_video_name("V_HELICOPTER_052") == ("HELICOPTER", 52)


def test_parse_video_name_rejects_ir_and_garbage():
    with pytest.raises(ValueError):
        parse_video_name("IR_DRONE_001")
    with pytest.raises(ValueError):
        parse_video_name("Demo_V_DRONE_017")


def test_block_split_every_fifth_block_of_neighbours_is_test():
    test = block_split(list(range(1, 51)), block=5, every=5)
    assert test == set(range(21, 26)) | set(range(46, 51))  # blocks 5 and 10, neighbours together


def test_block_split_uses_sorted_order_not_input_order():
    assert block_split([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], block=2, every=5) == {9, 10}


def test_group_tail_split_last_fifth_of_each_class_and_distance():
    from convert_halmstad import group_tail_split

    videos = {("DRONE", n): "DISTANT" for n in range(1, 11)}
    videos |= {("DRONE", n): "CLOSE" for n in range(11, 16)}
    test = group_tail_split(videos, frac=0.2)
    # 10 distant -> last 2 (neighbours stay together); 5 close -> last 1
    assert test == {("DRONE", 9), ("DRONE", 10), ("DRONE", 15)}


def test_group_tail_split_every_group_gets_at_least_one_test_video():
    from convert_halmstad import group_tail_split

    videos = {("HELICOPTER", 3): "DISTANT", ("HELICOPTER", 1): "DISTANT", ("BIRD", 7): "CLOSE"}
    assert group_tail_split(videos, frac=0.2) == {("HELICOPTER", 3), ("BIRD", 7)}


def _video(path, n=40, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for _ in range(n):
        writer.write(np.full((size[1], size[0], 3), 100, np.uint8))
    writer.release()


def test_convert_video_drone_writes_yolo_labels(tmp_path):
    _video(tmp_path / "V_DRONE_001.mp4")
    boxes = [(10, 10, 8, 6)] * 40
    boxes[30] = None  # drone out of view
    r = convert_video(tmp_path / "V_DRONE_001.mp4", boxes, "DRONE", tmp_path / "out", "test",
                      step=15)
    lbl = tmp_path / "out" / "labels" / "test"
    assert r.frames == [0, 15, 30]
    assert (lbl / "V_DRONE_001_0000.txt").read_text().startswith("0 ")
    assert (lbl / "V_DRONE_001_0030.txt").read_text() == ""
    assert not (tmp_path / "out" / "labels_other").exists()


def test_convert_video_bird_is_a_negative_with_its_box_kept_aside(tmp_path):
    _video(tmp_path / "V_BIRD_003.mp4")
    r = convert_video(tmp_path / "V_BIRD_003.mp4", [(10, 10, 8, 6)] * 40, "BIRD",
                      tmp_path / "out", "train", step=20)
    assert r.frames == [0, 20]
    assert (tmp_path / "out" / "labels" / "train" / "V_BIRD_003_0000.txt").read_text() == ""
    other = (tmp_path / "out" / "labels_other" / "train" / "V_BIRD_003_0000.txt").read_text()
    assert other.startswith("BIRD ")  # where the bird is: lets us check if a false alarm hit it
