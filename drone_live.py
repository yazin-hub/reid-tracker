"""drone_live.py - D6.5: run the whole drone system on a video file and save the result.

WHAT IT DOES
    For every frame: stage-2 YOLO finds drone boxes -> ByteTrack gives them IDs
    (tracker.py, module 3) -> drone_track.step (confirm, lock, lost, re-acquire)
    -> drone_render draws trail + boxes + state. Saves a video you can watch and
    a CSV with one row per frame (for debugging and for D7 numbers).

    .venv/bin/python drone_live.py <video> [--show-ids] [--crosshair] [--no-trail]
                                           [--max-frames N] [--window]

    <video> is a file, or a camera number (0 = webcam) for a live feed.
    --window shows the picture while it runs: click a drone to follow it (also while
    paused), space = pause, q = quit (drone_window.py).
    --realtime (video files only): when the computer is slower than the video, skip
    pages so it plays at true speed, like a camera does. CSV "frame" = the real page
    number, the saved video keeps the clip's length. OFF for measurements: which pages
    are skipped depends on how fast the Mac is at that moment (not repeatable).

INPUTS
    drone_config.yaml -> the `track:` section (all numbers and colours).
OUTPUTS (outside git, results never go on GitHub)
    ~/Desktop/omokai/drone/experiments/drone-results/19-tracking-<date>/<video name>/
        tracked.mp4   the drawn video (H.264 if this Mac's OpenCV can write it)
                      (tracked-crosshair.mp4 when --crosshair is on)
        frames.csv    frame, state, target_id, tracks, confirmed, frames_lost
        boxes.csv     one row per box: frame, track_id, x1..y2, conf, confirmed, is_target
        clicks.csv    one row per click: frame (the page on screen), x, y, aimed_id
                      (blank = empty sky)
    With --weights the files go in a sub-folder named after the weights file.

WHAT TO CHECK IF IT BREAKS
    - Nothing ever LOCKED: look at frames.csv "tracks" column. 0 = the detector
      finds nothing (check det_conf / weights); >0 but never confirmed = ByteTrack
      changes IDs every frame (tiny drones: IoU ~0), see bytetrack_iou.
    - Very slow: imgsz 1280 runs ~17 FPS on the M2; the saved video plays at the
      clip's own speed anyway.
    - Video will not play: the writer fell back to mp4v; open it in VLC.
"""

import argparse
import csv
import threading
import time
from collections.abc import Callable
from datetime import date
from functools import cache
from pathlib import Path

import cv2
import numpy as np
import yaml

import drone_render
import drone_track
import drone_window
import drone_zoom
import proposer
import tracker

CONFIG_PATH = Path(__file__).parent / "drone_config.yaml"
RESULTS = Path.home() / "Desktop/omokai/drone/experiments/drone-results"
SAVE_MAX = 1280      # longest side of the saved video (disk space)
FPS_FRAMES = 30      # the speed on screen = the last 30 frames
CAMERA_STALE_FRAMES = 5  # old frames a camera keeps waiting while we are paused
DRONE_CLASS = 0      # the fine-tuned model has one class: drone
CSV_FIELDS = ["frame", "state", "target_id", "tracks", "confirmed", "frames_lost"]
BOX_FIELDS = ["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "confirmed", "is_target"]
CLICK_FIELDS = ["frame", "x", "y", "aimed_id"]


clock = time.monotonic  # real-time switch: replaced by a fake clock in the tests
sleep = time.sleep

MAGNIFIER_SHARE = 0.35  # magnifier side = this share of the picture's shorter side
MAGNIFIER_FACTOR = 3    # how many times the magnifier enlarges


def settings_from_config(
    cfg: dict,
    show_ids: bool | None = None,
    crosshair: bool | None = None,
    show_trail: bool | None = None,
) -> tuple[drone_track.ConfirmSettings, drone_track.LostSettings, drone_render.Style]:
    """Turn the `track:` config section into the three settings objects.

    show_ids / crosshair / show_trail: None = use the config, True/False = switch wins.
    """
    confirm = drone_track.ConfirmSettings(
        need=int(cfg["confirm_need"]), window=int(cfg["confirm_window"]),
        click_margin=float(cfg["click_margin"]),
    )
    lost = drone_track.LostSettings(
        base_radius=float(cfg["base_radius"]), min_growth=float(cfg["min_growth"]),
        max_radius=float(cfg["max_radius"]), max_lost_frames=int(cfg["max_lost_frames"]),
        speed_window=int(cfg["speed_window"]),
        speed_decay_frames=float(cfg["speed_decay_frames"]),
        grace_frames=int(cfg["grace_frames"]),
        reacquired_show_frames=int(cfg["reacquired_show_frames"]),
        size_ratio=float(cfg.get("size_ratio", 0.0)),
        single_max_lost=int(cfg.get("single_max_lost", 0)),
    )
    style = drone_render.Style(
        target_color=drone_render.hex_to_bgr(cfg["target_color"]),
        other_color=drone_render.hex_to_bgr(cfg["other_color"]),
        target_thickness=int(cfg["target_thickness"]),
        other_thickness=int(cfg["other_thickness"]),
        trail_length=int(cfg["trail_length"]),
        show_ids=bool(cfg["show_ids"]) if show_ids is None else show_ids,
        crosshair=bool(cfg["crosshair"]) if crosshair is None else crosshair,
        show_trail=bool(cfg["show_trail"]) if show_trail is None else show_trail,
    )
    return confirm, lost, style


def next_tracked_frames(previous: int, has_target: bool, new_lock: bool, step: int = 1) -> int:
    """How long the current target has been tracked (video pages), for the top bar.

    step: video pages since the last looked-at page (more than 1 when pages were skipped).
    """
    if not has_target:
        return 0
    return 1 if new_lock else previous + step


def live_status(
    page: int, video_fps: float, state: drone_track.State, memory: drone_track.TargetMemory,
    tracks: list[tracker.Track], confirmed: set[int], trail: tuple[drone_track.Point, ...],
    max_lost: int, size: tuple[int, int],
) -> dict:
    """What the web page's Status and Map panels show for one page (map = 0..1 fractions)."""
    width, height = size

    def frac(x: float, y: float) -> list[float]:
        return [round(x / width, 3), round(y / height, 3)]

    boxes = []
    for t in tracks:
        if t.track_id in confirmed:
            x, y = frac((t.x1 + t.x2) / 2, (t.y1 + t.y2) / 2)
            boxes.append({"id": t.track_id, "x": x, "y": y,
                          "target": t.track_id == memory.target_id})
    return {
        "page": page, "seconds": round(page / video_fps, 1), "video_fps": video_fps,
        "state": state.value, "target_id": memory.target_id,
        "frames_lost": memory.frames_lost, "max_lost": max_lost,
        "drones": len(boxes), "boxes": boxes, "trail": [frac(*p) for p in trail],
    }


def use_realtime(realtime: bool, video: Path) -> bool:
    """Skipping only makes sense for files: a camera already gives the newest picture."""
    return realtime and not str(video).isdigit()


def realtime_plan(next_pos: int, anchor_pos: int, elapsed: float, fps: float) -> tuple[int, float]:
    """(pages to skip, seconds to wait) so page next_pos is shown at its true time.

    anchor_pos was shown `elapsed` seconds ago. Behind -> skip up to the page that is due;
    early (fast computer) -> wait, so the video never runs faster than real speed either.
    """
    due = anchor_pos + int(elapsed * fps + 1e-9)
    if next_pos <= due:
        return due - next_pos, 0.0
    return 0, (next_pos - anchor_pos) / fps - elapsed


def skip_pages(cap: cv2.VideoCapture, count: int) -> int:
    """Throw away `count` pages (grab = no picture made). Returns how many really existed."""
    for done in range(count):
        if not cap.grab():
            return done
    return count


def box_rows(
    frame_idx: int, tracks: list[tracker.Track], confirmed: set[int], target_id: int | None
) -> list[list]:
    """One CSV row per box, so false alarms can be counted with and without the confirm rule."""
    return [
        [frame_idx, t.track_id, t.x1, t.y1, t.x2, t.y2, t.conf,
         t.track_id in confirmed, t.track_id == target_id]
        for t in tracks
    ]


def click_report(
    frame_idx: int,
    click: tuple[float, float],
    tracks: list[tracker.Track],
    confirmed: set[int],
    before: int | None,
    after: int | None,
) -> str:
    """Evidence for one click: how far it was from each box (video pixels) and what changed."""
    x, y = click
    boxes = []
    for t in tracks:
        gap = float(np.hypot(max(t.x1 - x, 0, x - t.x2), max(t.y1 - y, 0, y - t.y2)))
        note = "" if t.track_id in confirmed else " unconfirmed"
        boxes.append(f"#{t.track_id} {gap:.0f}px{note}")
    return " | ".join(
        [f"frame {frame_idx}: click ({x:.0f},{y:.0f})", *boxes, f"target {before} -> {after}"]
    )


def to_detections(xyxy: np.ndarray, conf: np.ndarray) -> list[proposer.Detection]:
    """The detector's raw arrays -> Detection boxes for ByteTrack."""
    return [
        proposer.Detection(float(x1), float(y1), float(x2), float(y2), float(c), DRONE_CLASS)
        for (x1, y1, x2, y2), c in zip(xyxy, conf, strict=True)
    ]


def pick_device(has_mps: bool, has_cuda: bool) -> str:
    """Which chip the detector runs on: Apple (mps), else NVIDIA (cuda), else cpu."""
    if has_mps:
        return "mps"
    return "cuda" if has_cuda else "cpu"


@cache
def this_computer_device() -> str:
    """pick_device for the computer we are on (asked once, then remembered)."""
    import torch  # heavy: loaded only when the detector really runs

    return pick_device(torch.backends.mps.is_available(), torch.cuda.is_available())


def detect(model: object, frame: np.ndarray, cfg: dict) -> list[proposer.Detection]:
    """Run the YOLO detector on one frame (full resolution in, boxes in frame pixels)."""
    results = model.predict(  # type: ignore[attr-defined]
        frame, imgsz=int(cfg["imgsz"]), conf=float(cfg["det_conf"]),
        device=this_computer_device(), verbose=False,
    )
    boxes = results[0].boxes
    if boxes is None:
        return []
    return to_detections(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())


def zoom_from_config(cfg: dict) -> drone_zoom.ZoomSettings | None:
    """Fix 3 settings from the `track:` config, or None when zoom is switched off."""
    if not cfg.get("zoom", False):
        return None
    return drone_zoom.ZoomSettings(
        window=int(cfg["zoom_window"]), scan_rows=int(cfg["zoom_scan_rows"]),
        scan_cols=int(cfg["zoom_scan_cols"]), scan_overlap=float(cfg["zoom_scan_overlap"]),
        scan_every=int(cfg["zoom_scan_every"]), dup_iou=float(cfg["zoom_dup_iou"]),
        tiny_px=float(cfg.get("zoom_tiny_px", 0.0)),
        scan=bool(cfg.get("zoom_scan", True)),
    )


def detect_with_zoom(
    look: Callable[[np.ndarray], list[proposer.Detection]],
    frame: np.ndarray,
    windows: list[drone_zoom.Window],
    dup_iou: float,
    tiny_px: float = 0.0,
) -> list[proposer.Detection]:
    """Full-picture detections + extra ones found in zoomed windows (fix 3).

    look: the detector for one image (crops get upscaled to imgsz by YOLO itself = the zoom).
    """
    full = look(frame)
    extra = [
        drone_zoom.shift_back(d, w)
        for w in windows
        for d in look(frame[w.y1:w.y2, w.x1:w.x2])
    ]
    extra = drone_zoom.keep_tiny(extra, tiny_px)
    return drone_zoom.merge(full, extra, dup_iou)


def capture_source(video: Path) -> int | str:
    """A number means a live camera (0 = webcam); anything else is a video file."""
    return int(str(video)) if str(video).isdigit() else str(video)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """H.264 ('avc1') plays in QuickTime; fall back to mp4v if this OpenCV lacks it."""
    for code in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*code), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f"cannot write video {path}")


def recent_fps(times: list[float], last: int = FPS_FRAMES) -> float:
    """Speed from the middle (median) time of the last `last` frames. 0 = not measurable."""
    recent = times[-last:]
    middle = float(np.median(recent)) if recent else 0.0
    return 1 / middle if middle > 0 else 0.0


def click_row(
    page: int, click: tuple[float, float], aimed: drone_track.PendingClick | None
) -> list:
    """One clicks.csv row: where the user clicked and which drone was under it ("" = sky)."""
    return [page, float(click[0]), float(click[1]), "" if aimed is None else aimed.track_id]


def write_csvs(out_dir: Path, rows: list, boxes: list, clicks: list | None = None) -> None:
    """clicks.csv is always written (maybe empty), so one from an older run never stays."""
    for name, fields, data in (("frames.csv", CSV_FIELDS, rows), ("boxes.csv", BOX_FIELDS, boxes),
                               ("clicks.csv", CLICK_FIELDS, clicks or [])):
        with open(out_dir / name, "w", newline="") as f:
            csv.writer(f).writerows([fields, *data])


def drop_stale_frames(cap: cv2.VideoCapture, video: Path, was_paused: bool) -> None:
    """A camera keeps a few old frames while we pause; skip them. Video files keep all."""
    if was_paused and str(video).isdigit():
        for _ in range(CAMERA_STALE_FRAMES):
            cap.grab()


def check_name(name: str) -> str:
    """A results folder name must stay inside the results folder."""
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError(f"--name must be a plain folder name, got {name!r}")
    return name


def run(
    video: Path,
    cfg: dict,
    switches: dict[str, bool | None],
    max_frames: int | None,
    weights: Path | None = None,
    name: str | None = None,
    link: drone_window.LiveLink | None = None,
    realtime: bool = False,
) -> Path:
    """switches: show_ids / crosshair / show_trail (None = use the config).

    weights: another model file (e.g. stage 1) instead of the config's; results go to a
    sub-folder named after it, so runs never overwrite each other.
    name: results folder name (default: the video's file name; Anti-UAV clips are all
    called visible.mp4, so they pass their clip name).
    link: set when a window is shown (run_live): this loop then runs in a worker thread,
    publishes each drawn picture, takes clicks from it and waits while paused.
    realtime: skip pages when slower than the video (files only, see the top of the file).
    """
    from ultralytics import YOLO  # heavy import: only when a video is really run

    confirm, lost, style = settings_from_config(cfg, **switches)
    zoom = zoom_from_config(cfg)
    hold = int(cfg.get("zoom_hold", 0))  # sticky zoom frames (0 = off)
    model_path = weights or Path(cfg["weights"]).expanduser()
    model = YOLO(str(model_path))
    byte = tracker.ByteTrackTracker(
        int(cfg["bytetrack_buffer"]), float(cfg["bytetrack_iou"]), float(cfg["det_conf"]),
        asso_func=str(cfg["bytetrack_match"]),
        centroid_max_distance=float(cfg["bytetrack_max_distance"]),
    )
    default = f"camera-{video}" if str(video).isdigit() else video.stem
    out_dir = RESULTS / f"19-tracking-{date.today()}" / check_name(name or default)
    if weights is not None:
        out_dir = out_dir / weights.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(capture_source(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    video_name = "tracked-crosshair.mp4" if style.crosshair else "tracked.mp4"
    if link is not None:
        link.output = out_dir / video_name  # known before any crash (web page finds the CSVs)
    tracking = drone_track.Tracking()
    trail: tuple[drone_track.Point, ...] = ()
    writer, rows, boxes, times, clicks = None, [], [], [], []
    frame_idx, tracked_frames, hold_left = 0, 0, 0
    realtime = use_realtime(realtime, video)
    page = -1  # the real video page number of the frame being worked on
    anchor: tuple[int, float] | None = None  # (page, clock) that real time counts from
    click_hold = int(cfg.get("click_hold_frames", 10))
    pending: drone_track.PendingClick | None = None
    try:
        while max_frames is None or frame_idx < max_frames:
            step = 1
            if realtime and anchor is not None:
                skip, wait = realtime_plan(page + 1, anchor[0], clock() - anchor[1], fps_in)
                if wait > 0:
                    sleep(wait)
                step += skip_pages(cap, skip)
            ok, frame = cap.read()
            if not ok:
                break
            page += step
            click = None if link is None else link.take_click()
            if link is not None and click is not None:  # judged on the picture the user SAW (not the next one)
                seen_idx, shown, shown_confirmed = link.clicked_on() or (0, [], set())
                pending = drone_track.aim_click(shown, click, confirm.click_margin, click_hold)
                clicks.append(click_row(seen_idx, click, pending))  # the page on screen
                print(click_report(seen_idx, click, shown, shown_confirmed,
                                   tracking.memory.target_id,
                                   None if pending is None else pending.track_id), flush=True)
            start = time.perf_counter()
            windows = [] if zoom is None else drone_zoom.plan_windows(
                tracking.memory, frame_idx, frame.shape[1], frame.shape[0], lost, zoom,
                holding=hold_left > 0)
            detections = detect_with_zoom(lambda image: detect(model, image, cfg), frame,
                                          windows, zoom.dup_iou if zoom else 0.0,
                                          zoom.tiny_px if zoom else 0.0)
            tracks = byte.update(detections, frame)
            point, pending = drone_track.settle_click(pending, tracks, confirm.click_margin)
            tracking = drone_track.step(tracking, tracks, point, confirm, lost)
            hold_left = drone_zoom.next_hold(
                hold_left, hold > 0 and drone_zoom.zoom_needed(tracking.memory), hold)
            times.append(time.perf_counter() - start)
            if point is not None:
                print(f"frame {frame_idx}: now following #{tracking.memory.target_id}",
                      flush=True)
            trail = drone_render.update_trail(trail, tracking.memory, tracking.new_lock,
                                              style.trail_length)
            state = drone_track.track_state(tracking.memory, tracking.history, lost)
            tracked_frames = next_tracked_frames(
                tracked_frames, tracking.memory.target_id is not None, tracking.new_lock, step
            )
            shapes = drone_render.plan_shapes(tracks, set(tracking.confirmed), tracking.memory,
                                              lost, style, fps_in)
            if cfg.get("show_zoom", False):
                shapes = [*shapes, *drone_render.zoom_zones(windows)]
            hud = drone_render.hud_text(state, tracked_frames, fps_in,
                                        recent_fps(times))
            drawn = drone_render.draw(frame, shapes, trail, hud, style)
            if cfg.get("magnifier", False):
                view = drone_render.magnifier_view(tracking.memory, tracks, lost,
                                                   zoom.tiny_px if zoom else 0.0)
                if view is not None:
                    side = round(min(frame.shape[:2]) * MAGNIFIER_SHARE)
                    drawn = drone_render.add_magnifier(drawn, frame, view[0], side,
                                                       MAGNIFIER_FACTOR, view[1])
            scale = min(1.0, SAVE_MAX / max(drawn.shape[:2]))
            small = cv2.resize(drawn, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if writer is None:
                writer = open_writer(out_dir / video_name, fps_in,
                                     (small.shape[1], small.shape[0]))
            for _ in range(step):  # skipped pages repeat the last picture: same length
                writer.write(small)
            boxes += box_rows(page, tracks, set(tracking.confirmed),
                              tracking.memory.target_id)
            rows.append([page, state.value, tracking.memory.target_id, len(tracks),
                         len(tracking.confirmed), tracking.memory.frames_lost])
            frame_idx += 1
            if anchor is None:
                anchor = (page, clock())  # after the first page: model warm-up is not "late"
            if link is not None:
                status = live_status(page, fps_in, state, tracking.memory, tracks,
                                     set(tracking.confirmed), trail, lost.max_lost_frames,
                                     (frame.shape[1], frame.shape[0]))
                link.publish(drawn, (page, tracks, set(tracking.confirmed)), status)
                was_paused = link.paused
                if not link.wait_for_go():
                    break
                drop_stale_frames(cap, video, was_paused)
                if was_paused:
                    anchor = (page, clock())  # time stood still while paused
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if rows:  # in `finally`: a crash or Ctrl-C keeps what was tracked so far
            write_csvs(out_dir, rows, boxes, clicks)

    fps = recent_fps(times, len(times))  # the whole run, for the report
    print(f"{frame_idx} frames, {fps:.1f} FPS on this Mac -> {out_dir}")
    return out_dir / video_name


def run_live(work: Callable[[drone_window.LiveLink], Path]) -> Path:
    """Run `work` (the video loop) in a worker thread and the window on the MAIN thread.

    macOS only allows OpenCV windows on the main thread. A crash in the worker is raised
    here again, after the window closes, so it is never silently lost.
    """
    link = drone_window.LiveLink()
    result: list[Path] = []
    errors: list[BaseException] = []

    def worker() -> None:
        # BaseException, not Exception: SystemExit ("cannot open video") is not an
        # Exception, and a thread drops it silently -> the main thread never saw why.
        try:
            result.append(work(link))
        except BaseException as error:  # noqa: BLE001 - raised again in the main thread below
            errors.append(error)

    thread = threading.Thread(target=worker, name="drone-worker", daemon=True)
    started = time.perf_counter()
    thread.start()
    try:
        events = drone_window.run_window(link, thread.is_alive)
    finally:
        link.stop()    # also on Ctrl-C or a window error: the worker must finish
        thread.join()  # and be waited for, so the video and CSVs are saved
    if errors:
        raise errors[0]
    seconds = max(time.perf_counter() - started, 1e-6)
    print(f"window handled {events} mouse events ({events / seconds:.0f} per second)")
    return result[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run drone detection + tracking on a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--show-ids", action="store_true", help="debug: show ByteTrack numbers")
    parser.add_argument("--crosshair", action="store_true", help="lines across the screen")
    parser.add_argument("--no-trail", action="store_true", help="hide the flight-path line")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--weights", type=Path, default=None,
                        help="another model file instead of the config's (e.g. stage 1)")
    parser.add_argument("--name", default=None, help="results folder name (default: file name)")
    parser.add_argument("--no-zoom", action="store_true", help="fix 3 off (before/after check)")
    parser.add_argument("--no-zoom-scan", action="store_true",
                        help="whole-picture zoom scan off, lost-target zoom kept (finding F)")
    parser.add_argument("--magnifier", action="store_true",
                        help="demo: show the zoomed piece enlarged in the top-right corner")
    parser.add_argument("--show-zoom", action="store_true",
                        help="debug: draw where the zoom looked (thin grey squares)")
    parser.add_argument("--realtime", action="store_true",
                        help="video files: skip pages when slower than the video (demo, "
                             "not for measurements)")
    parser.add_argument("--window", action="store_true",
                        help="show the video live: click = follow, space = pause, q = quit")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    track_cfg = yaml.safe_load(CONFIG_PATH.read_text())["track"]
    switches = {
        "show_ids": True if args.show_ids else None,
        "crosshair": True if args.crosshair else None,
        "show_trail": False if args.no_trail else None,
    }
    if args.magnifier:
        track_cfg = {**track_cfg, "magnifier": True}
    if args.show_zoom:
        track_cfg = {**track_cfg, "show_zoom": True}
    if args.no_zoom:
        track_cfg = {**track_cfg, "zoom": False}
    if args.no_zoom_scan:
        track_cfg = {**track_cfg, "zoom_scan": False}
    if args.window:
        run_live(lambda link: run(args.video, track_cfg, switches, args.max_frames,
                                  args.weights, args.name, link, args.realtime))
    else:
        run(args.video, track_cfg, switches, args.max_frames, args.weights, args.name,
            realtime=args.realtime)
