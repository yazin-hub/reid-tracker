"""test_clip_pick.py - tests for clip_pick.py (choose hard tracking clips from labels).

Anti-UAV labels per video: exist = [0/1 per frame], gt_rect = [[x, y, w, h] per frame].
No video needed: fake label lists.

Run:  .venv/bin/python -m pytest test_clip_pick.py -q
"""

import pytest

import clip_pick


def label(rects: list[list[float]], exist: list[int]) -> dict:
    return {"exist": exist, "gt_rect": rects}


def steady(n: int, x: float = 100.0, size: float = 20.0) -> list[list[float]]:
    return [[x, 100.0, size, size] for _ in range(n)]


# --- camera jumps -------------------------------------------------------------

def test_no_jump_when_the_drone_moves_smoothly():
    rects = [[100.0 + 5 * i, 100.0, 20.0, 20.0] for i in range(10)]
    assert clip_pick.count_jumps(label(rects, [1] * 10), min_px=150) == 0


def test_a_big_jump_between_frames_is_counted():
    rects = steady(5) + steady(5, x=400.0)  # centre jumps 300 px once
    assert clip_pick.count_jumps(label(rects, [1] * 10), min_px=150) == 1


def test_jump_across_a_one_frame_gap_still_counts():
    # The camera snaps during the blurred (unlabelled) frame: compare the frames around it.
    rects = steady(5) + [[0.0, 0.0, 0.0, 0.0]] + steady(4, x=400.0)
    exist = [1] * 5 + [0] + [1] * 4
    assert clip_pick.count_jumps(label(rects, exist), min_px=150) == 1


def test_reappearing_after_a_long_gap_is_not_a_jump():
    # Gone 20 frames, back elsewhere: that is "leaves and returns", not a camera jump.
    rects = steady(5) + [[0.0, 0.0, 0.0, 0.0]] * 20 + steady(5, x=400.0)
    exist = [1] * 5 + [0] * 20 + [1] * 5
    assert clip_pick.count_jumps(label(rects, exist), min_px=150, max_gap=2) == 0


# --- leaves and returns ---------------------------------------------------------

def test_long_absence_between_sightings_is_counted():
    exist = [1] * 5 + [0] * 12 + [1] * 5 + [0] * 3 + [1] * 5  # one long gap, one short
    assert clip_pick.count_returns(exist, min_gap=10) == 1


def test_absence_at_the_very_end_is_not_a_return():
    exist = [1] * 5 + [0] * 20
    assert clip_pick.count_returns(exist, min_gap=10) == 0


# --- tiny drones ----------------------------------------------------------------

def test_median_box_area_ignores_frames_without_the_drone():
    rects = steady(3, size=10.0) + [[0.0, 0.0, 0.0, 0.0]] * 5
    exist = [1, 1, 1, 0, 0, 0, 0, 0]
    assert clip_pick.median_area(label(rects, exist)) == 100.0


def test_median_box_area_without_any_drone_is_infinite():
    assert clip_pick.median_area(label([[0.0, 0.0, 0.0, 0.0]], [0])) == float("inf")


# --- picking ----------------------------------------------------------------------

def stats(name: str, brightness: float = 100, jumps: int = 0, area: float = 400,
          returns: int = 0) -> clip_pick.ClipStats:
    return clip_pick.ClipStats(name, brightness, jumps, area, returns)


def test_pick_takes_the_most_extreme_clips_per_category():
    clips = [
        stats("dark", brightness=10), stats("darker", brightness=5),
        stats("jumpy", jumps=9), stats("tiny", area=30), stats("comes-back", returns=4),
        stats("plain"),
    ]
    picked = clip_pick.pick(clips, per_category=1)
    assert picked == {"night": ["darker"], "camera_jump": ["jumpy"], "tiny": ["tiny"],
                      "leaves_returns": ["comes-back"]}


def test_a_clip_is_used_only_once_across_categories():
    # "both" is darkest AND jumpiest: night gets it, camera_jump takes the next one.
    clips = [stats("both", brightness=1, jumps=9), stats("jumpy2", jumps=5), stats("plain")]
    picked = clip_pick.pick(clips, per_category=1)
    assert picked["night"] == ["both"] and picked["camera_jump"] == ["jumpy2"]


def test_category_without_any_real_case_stays_empty():
    # No clip has a jump or a return: do not fill those categories with ordinary clips.
    picked = clip_pick.pick([stats("a"), stats("b", brightness=50)], per_category=1)
    assert picked["camera_jump"] == [] and picked["leaves_returns"] == []


def test_labels_with_different_lengths_are_a_clear_error():
    with pytest.raises(ValueError, match="same length"):
        clip_pick.count_jumps(label(steady(3), [1, 1]), min_px=150)


def test_clip_stats_puts_all_four_numbers_together():
    rects = steady(5) + [[0.0, 0.0, 0.0, 0.0]] * 12 + steady(5, x=400.0)
    exist = [1] * 5 + [0] * 12 + [1] * 5
    s = clip_pick.clip_stats("c1", label(rects, exist), brightness=12.5)
    assert s == clip_pick.ClipStats("c1", 12.5, 0, 400.0, 1)


# --- Halmstad labels -> Anti-UAV style ---------------------------------------------

def test_halmstad_boxes_become_exist_and_gt_rect():
    boxes = [(10.0, 20.0, 5.0, 4.0), None]
    assert clip_pick.label_from_boxes(boxes) == {
        "exist": [1, 0], "gt_rect": [[10.0, 20.0, 5.0, 4.0], []]}


def test_smallest_clips_are_picked_first():
    areas = {"V_DRONE_001": 400.0, "V_DRONE_002": 36.0, "V_DRONE_003": 90.0}
    assert clip_pick.smallest(areas, 2) == ["V_DRONE_002", "V_DRONE_003"]


# --- DUT tracking labels ("x y w h" per line, one line per frame) -------------------------

def test_dut_label_lines_become_exist_and_gt_rect():
    text = "929 559 243 142\n932 556 243 147\n"
    assert clip_pick.label_from_dut(text) == {
        "exist": [1, 1], "gt_rect": [[929.0, 559.0, 243.0, 142.0], [932.0, 556.0, 243.0, 147.0]]}


def test_dut_all_zero_line_means_no_drone():
    assert clip_pick.label_from_dut("0 0 0 0\n")["exist"] == [0]


def test_dut_broken_line_is_a_clear_error():
    with pytest.raises(ValueError, match="line 2"):
        clip_pick.label_from_dut("1 2 3 4\n1 2 3\n")


def test_frame_files_sort_by_number_not_by_letters():
    names = ["10.jpg", "2.jpg", "1.jpg"]
    assert sorted(names, key=clip_pick.frame_order) == ["1.jpg", "2.jpg", "10.jpg"]
