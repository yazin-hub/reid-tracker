"""test_drone_render.py - D6.4b tests for drone_render.py (trail + what to draw).

We test the DECISIONS (which box, which colour, which label), not the pixels.
Pixels are checked by eye on a saved frame; one smoke test checks that
drawing really puts red on the image.

Run:  .venv/bin/python -m pytest test_drone_render.py -q
"""

import numpy as np
import pytest

import drone_render
import drone_track
import tracker

RED = (0, 0, 255)       # BGR (OpenCV order)
YELLOW = (0, 255, 255)  # BGR

STYLE = drone_render.Style(
    target_color=RED,
    other_color=YELLOW,
    target_thickness=3,
    other_thickness=1,
    trail_length=30,     # ~1 s of flight path at 30 FPS
    show_ids=False,      # debug switch: off = no track numbers on screen
    crosshair=False,     # switch: thin lines across the screen through the target
    show_trail=True,     # switch: the fading flight-path line
)
VIDEO_FPS = 30.0

LOST_SETTINGS = drone_track.LostSettings(
    base_radius=30.0, min_growth=10.0, max_radius=200.0, max_lost_frames=60,
    speed_window=5, speed_decay_frames=10, grace_frames=3, reacquired_show_frames=30,
)


def drone_at(track_id: int, cx: float, cy: float) -> tracker.Track:
    """A fake 15 px drone box centered on (cx, cy)."""
    return tracker.Track(cx - 7.5, cy - 7.5, cx + 7.5, cy + 7.5, track_id, 0.9)


def seen_at(x: float, target_id: int = 1) -> drone_track.TargetMemory:
    """Target memory whose newest center is (x, 100), seen this frame."""
    return drone_track.TargetMemory(target_id, ((x - 10, 100.0), (x, 100.0)), 0)


# --- the flight TRAIL --------------------------------------------------------

def test_trail_adds_the_target_position_each_frame():
    trail: tuple = ()
    for x in (10.0, 20.0, 30.0):
        trail = drone_render.update_trail(trail, seen_at(x), reset=False, length=30)
    assert trail == ((10.0, 100.0), (20.0, 100.0), (30.0, 100.0))


def test_trail_keeps_only_the_last_positions():
    trail: tuple = ()
    for x in range(50):
        trail = drone_render.update_trail(trail, seen_at(float(x)), reset=False, length=30)
    assert len(trail) == 30 and trail[-1] == (49.0, 100.0)


def test_trail_gets_no_new_dots_while_the_target_is_lost():
    trail = ((10.0, 100.0), (20.0, 100.0))
    lost = drone_track.TargetMemory(1, ((20.0, 100.0),), frames_lost=2)
    assert drone_render.update_trail(trail, lost, reset=False, length=30) == trail


def test_trail_restarts_when_a_new_target_is_locked():
    # A click or a new auto-lock: the old path belongs to another drone.
    trail = ((10.0, 100.0), (20.0, 100.0))
    new = drone_render.update_trail(trail, seen_at(500.0, target_id=9), reset=True, length=30)
    assert new == ((500.0, 100.0),)


def test_trail_is_empty_without_a_target():
    trail = ((10.0, 100.0),)
    no_target = drone_track.TargetMemory()
    assert drone_render.update_trail(trail, no_target, reset=False, length=30) == ()


# --- WHAT to draw ------------------------------------------------------------

def plan(
    tracks: list[tracker.Track],
    confirmed: set[int],
    memory: drone_track.TargetMemory,
    style: drone_render.Style = STYLE,
) -> list[drone_render.Shape]:
    return drone_render.plan_shapes(tracks, confirmed, memory, LOST_SETTINGS, style, VIDEO_FPS)


def test_target_gets_red_brackets_with_a_data_tag():
    # Tag = what it is, its state, the detector's confidence.
    shapes = plan([drone_at(1, 50, 100)], {1}, seen_at(50))
    box = shapes[0]
    assert (box.color, box.thickness, box.label) == (RED, 3, "TGT  LOCK  0.90")


def test_reacquired_target_tag_says_re_acq():
    memory = drone_track.TargetMemory(1, ((40.0, 100.0), (50.0, 100.0)), 0, frames_since_return=0)
    box = plan([drone_at(1, 50, 100)], {1}, memory)[0]
    assert box.label == "TGT  RE-ACQ  0.90"


def test_other_confirmed_drone_gets_a_yellow_thin_box_without_label():
    shapes = plan([drone_at(1, 50, 100), drone_at(2, 300, 100)], {1, 2}, seen_at(50))
    other = next(s for s in shapes if s.color == YELLOW)
    assert (other.thickness, other.label) == (1, None)


def test_unconfirmed_box_is_not_drawn():
    shapes = plan([drone_at(1, 50, 100), drone_at(2, 300, 100)], {1}, seen_at(50))
    assert len(shapes) == 1


def test_lost_target_gets_a_red_dashed_search_circle_at_the_guess():
    # Moving 10 px/frame, last at x=50, lost 3 frames -> slowing guess x=75.9,
    # radius 30+10*3=60.
    memory = drone_track.TargetMemory(1, ((40.0, 100.0), (50.0, 100.0)), frames_lost=3)
    circle = plan([], set(), memory)[0]
    assert circle.center == (pytest.approx(75.92, abs=0.01), 100.0)
    assert (circle.radius, circle.color, circle.dashed, circle.label) == (
        60.0, RED, True, "TGT  LOST  0.1s",  # 3 frames at 30 FPS
    )


def test_short_miss_draws_nothing_extra():
    # 1 missed frame (< grace_frames): no circle, no flicker.
    memory = drone_track.TargetMemory(1, ((40.0, 100.0), (50.0, 100.0)), frames_lost=1)
    assert plan([], set(), memory) == []


def test_debug_switch_off_shows_no_numbers():
    shapes = plan([drone_at(1, 50, 100), drone_at(2, 300, 100)], {1, 2}, seen_at(50))
    assert [s.label for s in shapes] == ["TGT  LOCK  0.90", None]


def test_debug_switch_on_shows_bytetrack_numbers():
    debug = drone_render.Style(**{**STYLE.__dict__, "show_ids": True})
    shapes = plan([drone_at(1, 50, 100), drone_at(2, 300, 100)], {1, 2}, seen_at(50), debug)
    assert [s.label for s in shapes] == ["TGT #1  LOCK  0.90", "#2"]


# --- TOP BAR (HUD) and the trail near the target -----------------------------

def test_top_bar_shows_state_track_time_and_speed():
    text = drone_render.hud_text(drone_track.State.LOCKED, tracked_frames=180,
                                 video_fps=VIDEO_FPS, measured_fps=12.2)
    assert text == "STATE: LOCKED   TRACK 00:06.0   12 FPS"


def test_top_bar_without_target_shows_no_track_time():
    text = drone_render.hud_text(drone_track.State.SEARCHING, tracked_frames=0,
                                 video_fps=VIDEO_FPS, measured_fps=12.2)
    assert text == "STATE: SEARCHING   TRACK --:--.-   12 FPS"


def test_trail_stops_at_the_brackets_so_it_never_covers_the_drone():
    # Target box 42.5..57.5 (+ padding): points inside it are not drawn.
    trail = ((10.0, 100.0), (30.0, 100.0), (48.0, 100.0), (50.0, 100.0))
    box = drone_render.Box(42.5, 92.5, 57.5, 107.5, RED, 3, None)
    assert drone_render.trail_outside(trail, box) == ((10.0, 100.0), (30.0, 100.0))


# --- COLOUR picker (RGB hex) -> OpenCV (BGR) ---------------------------------

def test_hex_red_from_the_picker_becomes_bgr_red():
    assert drone_render.hex_to_bgr("#FF0000") == (0, 0, 255)


def test_hex_yellow_from_the_picker_becomes_bgr_yellow():
    assert drone_render.hex_to_bgr("#ffff00") == (0, 255, 255)


@pytest.mark.parametrize("bad", ["FF0000", "#FF00", "#GG0000", ""])
def test_bad_colour_text_is_a_clear_error(bad):
    with pytest.raises(ValueError, match="colour"):
        drone_render.hex_to_bgr(bad)


# --- smoke test: drawing really changes pixels -------------------------------

def test_drawing_the_target_puts_red_on_the_frame():
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    shapes = plan([drone_at(1, 50, 100)], {1}, seen_at(50))
    out = drone_render.draw(frame, shapes, trail=(), hud="STATE: LOCKED", style=STYLE)
    red_pixels = np.all(out == RED, axis=2).sum()
    assert red_pixels > 0 and frame.sum() == 0  # red drawn on a COPY; input frame untouched


def test_drawing_lost_circle_and_trail_also_paints_red():
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    memory = drone_track.TargetMemory(1, ((40.0, 150.0), (50.0, 150.0)), frames_lost=3)
    shapes = plan([], set(), memory)
    trail = ((20.0, 150.0), (30.0, 150.0))
    out = drone_render.draw(frame, shapes, trail, "STATE: LOST", STYLE)
    assert np.all(out == RED, axis=2).sum() > 0


def test_crosshair_switch_draws_lines_across_the_screen():
    # Far left on the target's row (x=5, y=100): red only when the switch is on.
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    shapes = plan([drone_at(1, 200, 100)], {1}, seen_at(200))
    on = drone_render.Style(**{**STYLE.__dict__, "crosshair": True})
    with_lines = drone_render.draw(frame, shapes, (), "STATE: LOCKED", on)
    without = drone_render.draw(frame, shapes, (), "STATE: LOCKED", STYLE)
    # Lines are anti-aliased (smooth edges), so a 1 px line is "mostly red", not exactly 255.
    def reddish(pixel: np.ndarray) -> bool:
        blue, green, red = (int(v) for v in pixel)
        return red > 150 and blue < 60 and green < 60
    assert reddish(with_lines[100, 5]) and not reddish(without[100, 5])


def test_trail_switch_off_draws_no_trail():
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    trail = ((20.0, 150.0), (120.0, 150.0))  # a long line far from any box
    off = drone_render.Style(**{**STYLE.__dict__, "show_trail": False})
    with_trail = drone_render.draw(frame, [], trail, "STATE: LOCKED", STYLE)
    without = drone_render.draw(frame, [], trail, "STATE: LOCKED", off)
    assert with_trail[150, 70].sum() > 0 and without[150, 70].sum() == 0


# --- debug switch: show where the zoom looked (fix 3) -----------------------------------

def test_zoom_windows_become_grey_zones():
    from drone_zoom import Window
    zones = drone_render.zoom_zones([Window(10, 20, 110, 120)])
    assert zones == [drone_render.Zone(10, 20, 110, 120, "ZOOM")]


def test_a_zone_is_drawn_as_a_thin_grey_full_rectangle():
    import numpy as np
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    style = drone_render.Style((0, 0, 255), (0, 255, 255), 2, 2, 30, False, False, False)
    out = drone_render.draw(frame, [drone_render.Zone(20, 60, 180, 180, "ZOOM")], (), "", style)
    side = out[120, 20]           # middle of the left side: a full rectangle, not brackets
    assert side[0] == side[1] == side[2] and side[0] > 100   # grey


# --- demo switch: magnifier corner (shows what the zoom sees) ---------------------------

def test_magnifier_enlarges_around_the_centre_from_the_clean_frame():
    import numpy as np
    clean = np.zeros((400, 600, 3), dtype=np.uint8)
    clean[105:115, 105:115] = 255                      # a white "drone" at the centre
    drawn = clean.copy()
    drawn[100:120, 100:120] = (0, 0, 255)              # our red drawing on top of it
    out = drone_render.add_magnifier(drawn, clean, (110.0, 110.0), side=150, factor=3)
    top = drone_render.HUD_HEIGHT + drone_render.MAGNIFIER_GAP
    inset = out[top:top + 150, 440:590]
    assert inset[75, 75].tolist() == [255, 255, 255]    # clean picture, not the red drawing
    assert inset[5, 5].tolist() == [0, 0, 0]            # 50 px piece x3: corner is black sky
    assert drawn[110, 110].tolist() == [0, 0, 255]      # inputs untouched


def test_magnifier_draws_the_target_box_inside_it_scaled():
    import numpy as np
    clean = np.zeros((400, 600, 3), dtype=np.uint8)
    out = drone_render.add_magnifier(clean, clean, (110.0, 110.0), side=150, factor=3,
                                     box=(100.0, 100.0, 120.0, 120.0))
    top = drone_render.HUD_HEIGHT + drone_render.MAGNIFIER_GAP
    inset = out[top:top + 150, 440:590]
    left_edge = inset[75, 45]                           # (100 - 85) x 3 = 45 px in
    assert left_edge[2] > 150 and left_edge[0] < 100    # red


def test_no_centre_means_no_magnifier():
    import numpy as np
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    assert (drone_render.add_magnifier(frame, frame, None, side=150, factor=3) == frame).all()


# --- when to show the magnifier: the whole time the target is tiny (steady, no flicker) ---

def tiny_track(size: float = 20.0) -> tracker.Track:
    return tracker.Track(100.0, 100.0, 100.0 + size, 100.0 + size, 1, 0.9)


def test_magnifier_follows_a_tiny_target_that_is_seen():
    memory = drone_track.TargetMemory(1, ((110.0, 110.0),), 0, size=20.0)
    view = drone_render.magnifier_view(memory, [tiny_track()], LOST_SETTINGS, tiny_px=40.0)
    assert view == ((110.0, 110.0), (100.0, 100.0, 120.0, 120.0))


def test_magnifier_stays_on_the_guess_while_a_tiny_target_is_lost():
    memory = drone_track.TargetMemory(1, ((110.0, 110.0),), 2, size=20.0)
    assert drone_render.magnifier_view(memory, [], LOST_SETTINGS, tiny_px=40.0) == ((110.0, 110.0), None)


def test_no_magnifier_for_a_normal_size_target_or_no_target():
    big = drone_track.TargetMemory(1, ((110.0, 110.0),), 0, size=60.0)
    assert drone_render.magnifier_view(big, [tiny_track(60)], LOST_SETTINGS, tiny_px=40.0) is None
    assert drone_render.magnifier_view(drone_track.TargetMemory(), [], LOST_SETTINGS, 40.0) is None
