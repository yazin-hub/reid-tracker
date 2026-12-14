"""Tests for drone_window.py: the live window's click and key handling (no real window needed)."""

import cv2
import numpy as np
import pytest

import drone_window

# --- show_scale: the picture is shrunk so it fits on the laptop screen ----------------------


def test_big_landscape_video_is_shrunk_to_the_screen_width():
    assert drone_window.show_scale(3840, 2160) == pytest.approx(1 / 3)


def test_tall_phone_video_is_shrunk_to_the_screen_height():
    assert drone_window.show_scale(1440, 2560) == pytest.approx(800 / 2560)


def test_small_video_is_never_enlarged():
    assert drone_window.show_scale(640, 480) == 1.0


# --- to_frame_xy: a click in the window -> the same spot in the full video frame ------------


def test_click_in_a_shrunk_window_maps_back_to_the_full_frame():
    assert drone_window.to_frame_xy((100, 50), 0.25) == (400.0, 200.0)


# --- ClickHolder: a click = press AND release in (almost) the same spot ---------------------
# macOS OpenCV repeats "button down" while the mouse moves; those must never count as clicks.

DOWN, UP, MOVE = cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP, cv2.EVENT_MOUSEMOVE


def press_release(holder, x, y):
    holder.on_mouse(DOWN, x, y, 0, None)
    holder.on_mouse(UP, x, y, 0, None)


def test_press_and_release_is_one_click_handed_out_once():
    holder = drone_window.ClickHolder()
    press_release(holder, 10, 20)
    assert holder.take() == (10, 20)
    assert holder.take() is None


def test_press_without_release_is_not_a_click():
    holder = drone_window.ClickHolder()
    holder.on_mouse(DOWN, 10, 20, 0, None)
    assert holder.take() is None


def test_repeated_down_reports_while_moving_give_no_click():
    holder = drone_window.ClickHolder()
    for x in range(10, 300, 10):
        holder.on_mouse(DOWN, x, 20, 0, None)
        holder.on_mouse(MOVE, x, 20, 0, None)
    assert holder.take() is None


def test_drag_then_release_far_away_is_not_a_click():
    holder = drone_window.ClickHolder()
    holder.on_mouse(DOWN, 10, 20, 0, None)
    holder.on_mouse(UP, 200, 20, 0, None)
    assert holder.take() is None


def test_small_hand_shake_during_a_click_still_counts():
    holder = drone_window.ClickHolder()
    holder.on_mouse(DOWN, 10, 20, 0, None)
    holder.on_mouse(UP, 14, 23, 0, None)
    assert holder.take() == (10, 20)


def test_moving_the_mouse_is_not_a_click():
    holder = drone_window.ClickHolder()
    holder.on_mouse(MOVE, 10, 20, 0, None)
    assert holder.take() is None


def test_the_newest_click_wins():
    holder = drone_window.ClickHolder()
    press_release(holder, 10, 20)
    press_release(holder, 30, 40)
    assert holder.take() == (30, 40)


# --- key_action: what a key press means ----------------------------------------------------


@pytest.mark.parametrize(
    ("key", "action"),
    [(ord("q"), "quit"), (27, "quit"), (ord(" "), "pause"), (-1, "none"), (ord("x"), "none")],
)
def test_keys(key, action):
    assert drone_window.key_action(key) == action


# --- LiveWindow: playing vs paused (OpenCV replaced by fakes, no real window) ---------------


def fake_window(monkeypatch, keys, clicks_at=None):
    """A LiveWindow fed with scripted key presses; clicks_at = {wait number: (x, y)}."""
    clicks_at = clicks_at or {}
    waits = []
    for name in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    window = drone_window.LiveWindow()

    def wait_key(_delay):
        number = len(waits)
        waits.append(number)
        if number in clicks_at:
            press_release(window.clicks, *clicks_at[number])
        return keys[number] if number < len(keys) else ord("q")

    monkeypatch.setattr(cv2, "waitKey", wait_key)
    return window, waits


PICTURE = np.zeros((1600, 2560, 3), np.uint8)  # shrunk by 0.5 in the window


def test_playing_goes_on_to_the_next_frame_by_itself(monkeypatch):
    window, waits = fake_window(monkeypatch, keys=[-1])
    assert window.show(PICTURE) is True
    assert len(waits) == 1


def test_click_while_playing_is_given_in_full_frame_pixels(monkeypatch):
    window, _ = fake_window(monkeypatch, keys=[-1], clicks_at={0: (100, 50)})
    window.show(PICTURE)
    assert window.take_click() == (200.0, 100.0)


def test_space_pauses_until_space_is_pressed_again(monkeypatch):
    window, waits = fake_window(monkeypatch, keys=[ord(" "), -1, -1, ord(" ")])
    assert window.show(PICTURE) is True
    assert len(waits) == 4


def test_click_while_paused_takes_effect_and_stays_paused(monkeypatch):
    window, waits = fake_window(
        monkeypatch, keys=[ord(" "), -1, -1, -1, ord(" ")], clicks_at={2: (100, 50)}
    )
    assert window.show(PICTURE) is True     # the click lets exactly one frame through
    assert window.take_click() == (200.0, 100.0)
    assert window.show(PICTURE) is True     # still paused: this waits for the next key
    assert len(waits) == 5


def test_q_quits_even_while_paused(monkeypatch):
    window, _ = fake_window(monkeypatch, keys=[ord(" "), ord("q")])
    assert window.show(PICTURE) is False
