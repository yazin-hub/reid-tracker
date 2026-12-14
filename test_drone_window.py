"""Tests for drone_window.py: the live window's click and key handling (no real window needed)."""

import threading
import time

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


# --- LiveLink: the mailbox between the worker thread and the window (main thread) -------------


def test_newest_picture_is_handed_out_once():
    link = drone_window.LiveLink()
    link.publish("picture 1")
    link.publish("picture 2")          # the window was busy: only the newest matters
    assert link.newest() == "picture 2"
    assert link.newest() is None


def test_click_goes_from_window_to_worker_once():
    link = drone_window.LiveLink()
    link.add_click((200.0, 100.0))
    assert link.take_click() == (200.0, 100.0)
    assert link.take_click() is None


def test_playing_worker_goes_on_at_once():
    link = drone_window.LiveLink()
    assert link.wait_for_go() is True


def test_paused_worker_waits_until_play():
    link = drone_window.LiveLink()
    link.toggle_pause()
    threading.Timer(0.05, link.toggle_pause).start()
    started = time.perf_counter()
    assert link.wait_for_go() is True
    assert time.perf_counter() - started >= 0.04


def test_click_while_paused_lets_one_frame_through_and_stays_paused():
    link = drone_window.LiveLink()
    link.toggle_pause()
    threading.Timer(0.05, lambda: link.add_click((1.0, 2.0))).start()
    assert link.wait_for_go() is True
    assert link.paused is True


def test_quit_wakes_a_paused_worker_and_says_stop():
    link = drone_window.LiveLink()
    link.toggle_pause()
    threading.Timer(0.05, link.stop).start()
    assert link.wait_for_go() is False


# --- run_window: the main thread keeps handling events while the worker is busy ----------


def fake_cv2(monkeypatch, keys, clicks_at=None):
    """Script waitKey: keys[i] is returned by the i-th call; clicks_at = {call number: (x, y)}."""
    clicks_at = clicks_at or {}
    shown, calls = [], []
    holder = {}
    for name in ("namedWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _name, fn: holder.update(fn=fn))
    monkeypatch.setattr(cv2, "imshow", lambda _name, image: shown.append(image.shape))

    def wait_key(_delay):
        number = len(calls)
        calls.append(number)
        if number in clicks_at:
            x, y = clicks_at[number]
            holder["fn"](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
            holder["fn"](cv2.EVENT_LBUTTONUP, x, y, 0, None)
        return keys[number] if number < len(keys) else -1

    monkeypatch.setattr(cv2, "waitKey", wait_key)
    return shown, calls


PICTURE = np.zeros((1600, 2560, 3), np.uint8)  # shrunk by 0.5 in the window


def alive_for(calls, n):
    return lambda: len(calls) < n


def test_window_shows_the_newest_picture_shrunk(monkeypatch):
    shown, calls = fake_cv2(monkeypatch, keys=[])
    link = drone_window.LiveLink()
    link.publish(PICTURE)
    drone_window.run_window(link, alive_for(calls, 3))
    assert shown == [(800, 1280, 3)]


def test_window_passes_a_click_in_full_frame_pixels(monkeypatch):
    _, calls = fake_cv2(monkeypatch, keys=[], clicks_at={1: (100, 50)})
    link = drone_window.LiveLink()
    link.publish(PICTURE)
    drone_window.run_window(link, alive_for(calls, 3))
    assert link.take_click() == (200.0, 100.0)


def test_window_handles_many_events_while_the_worker_is_busy(monkeypatch):
    # The worker publishes nothing new (busy detecting); the window still gets every click.
    _, calls = fake_cv2(monkeypatch, keys=[], clicks_at={i: (i, i) for i in range(10)})
    link = drone_window.LiveLink()
    events = drone_window.run_window(link, alive_for(calls, 10))
    assert events == 20  # 10 presses + 10 releases, none waiting for a frame


def test_space_toggles_pause_in_the_link(monkeypatch):
    _, calls = fake_cv2(monkeypatch, keys=[ord(" ")])
    link = drone_window.LiveLink()
    drone_window.run_window(link, alive_for(calls, 2))
    assert link.paused is True


def test_q_stops_the_worker(monkeypatch):
    _, calls = fake_cv2(monkeypatch, keys=[-1, ord("q")])
    link = drone_window.LiveLink()
    drone_window.run_window(link, alive_for(calls, 100))
    assert link.stopped is True
    assert len(calls) == 2


# --- a click belongs to the picture that was ON SCREEN, not the newest one ------


def test_a_click_remembers_the_picture_that_was_on_screen():
    link = drone_window.LiveLink()
    link.publish("picture A", "boxes A")
    link.newest()                          # the window shows A
    link.publish("picture B", "boxes B")   # the worker is already ahead
    link.add_click((5.0, 6.0))             # the user clicked what they saw: A
    assert link.take_click() == (5.0, 6.0)
    assert link.clicked_on() == "boxes A"
