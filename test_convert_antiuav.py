"""Tests for convert_antiuav.py, using a tiny fake video made inside the test (no real data)."""

import json

import cv2
import numpy as np
import pytest

from convert_antiuav import convert_clip, rect_to_yolo, sample_frames

# ---------- which frames to keep ----------


def test_sample_frames_every_step_starting_at_zero():
    assert sample_frames(100, step=40) == [0, 40, 80]


def test_sample_frames_short_clip_keeps_first_frame():
    assert sample_frames(10, step=40) == [0]


def test_sample_frames_rejects_bad_step():
    with pytest.raises(ValueError):
        sample_frames(100, step=0)


# ---------- one label ----------


def test_rect_to_yolo_pixels_to_fractions():
    # your example: x 480 on a 1920 wide frame -> 0.25 (box 10 px wide, so centre 485)
    line = rect_to_yolo([480, 540, 10, 20], exist=1, width=1920, height=1080)
    assert line == "0 0.252604 0.509259 0.005208 0.018519"


def test_rect_to_yolo_absent_drone_is_none():
    assert rect_to_yolo([], exist=0, width=1920, height=1080) is None
    assert rect_to_yolo([10, 10, 5, 5], exist=0, width=1920, height=1080) is None


def test_rect_to_yolo_clamps_box_past_the_edge():
    line = rect_to_yolo([1910, 0, 20, 10], exist=1, width=1920, height=1080)
    assert line == "0 0.997396 0.004630 0.005208 0.009259"  # cut to x 1910-1920


def test_rect_to_yolo_zero_size_is_none():
    assert rect_to_yolo([100, 100, 0, 5], exist=1, width=1920, height=1080) is None


# ---------- a whole clip ----------


def _fake_clip(folder, n_frames=90, size=(64, 48)):
    folder.mkdir(parents=True)
    writer = cv2.VideoWriter(str(folder / "visible.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             20, size)
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), i * 2 % 255, np.uint8)  # brightness = frame no.
        writer.write(frame)
    writer.release()
    exist = [1] * n_frames
    exist[40] = 0  # drone out of view in frame 40
    rects = [[10, 10, 8, 6] if e else [] for e in exist]
    (folder / "visible.json").write_text(json.dumps({"exist": exist, "gt_rect": rects}))
    return folder


def test_convert_clip_writes_sampled_frames_and_labels(tmp_path):
    clip = _fake_clip(tmp_path / "val" / "20190925_000000_1_1")
    out = tmp_path / "yolo"
    report = convert_clip(clip, out, "val", step=40)
    names = sorted(p.name for p in (out / "images" / "val").iterdir())
    assert names == ["20190925_000000_1_1_0000.jpg", "20190925_000000_1_1_0040.jpg",
                     "20190925_000000_1_1_0080.jpg"]
    assert (out / "labels" / "val" / "20190925_000000_1_1_0000.txt").read_text().startswith("0 ")
    assert (out / "labels" / "val" / "20190925_000000_1_1_0040.txt").read_text() == ""
    assert report.frames == [0, 40, 80] and report.boxes == 2 and report.empty == 1


def test_convert_clip_saves_the_right_frame(tmp_path):
    clip = _fake_clip(tmp_path / "val" / "c")
    convert_clip(clip, tmp_path / "yolo", "val", step=40)
    img = cv2.imread(str(tmp_path / "yolo" / "images" / "val" / "c_0080.jpg"))
    assert abs(int(img.mean()) - 160) <= 6  # frame 80 had brightness 160 (mp4 is lossy)


def test_convert_clip_label_shorter_than_video_stops_at_label_end(tmp_path):
    clip = _fake_clip(tmp_path / "val" / "c", n_frames=90)
    labels = json.loads((clip / "visible.json").read_text())
    (clip / "visible.json").write_text(json.dumps({k: v[:50] for k, v in labels.items()}))
    report = convert_clip(clip, tmp_path / "yolo", "val", step=40)
    assert report.frames == [0, 40]
    assert report.length_mismatch == (90, 50)
