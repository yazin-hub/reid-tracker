"""drone_replay.py - D7 helper: re-run ONLY the tracking rules on boxes saved by an earlier run.

WHAT IT DOES (simple words)
    The detector is the slow part (~2 min per clip) and it gives the same boxes whatever
    tracking rule we use. drone_live already saved every box (boxes.csv, with ByteTrack
    numbers). This tool feeds those saved boxes through drone_track.step again, with
    settings you change, in about a second. Like re-scoring a recorded match with a new rule.

    .venv/bin/python drone_replay.py <results folder> [--set name=value ...] [--name NAME]
                                     [--video original.mp4]

    --set   change a `track:` setting, e.g. --set max_lost_frames=30 (repeat for more)
    --video also draw the new result on the original video (tracked.mp4) to watch it

OUTPUTS (outside git)
    ~/Desktop/omokai/drone/experiments/drone-results/20-replay-<date>/<NAME>/
        frames.csv, boxes.csv   same format as drone_live -> drone_track_eval.py scores them
        tracked.mp4             only with --video

HONEST LIMIT
    Zoom (fix 3) looks near the TARGET, so its extra boxes depend on the rules; replay cannot
    make new zoom boxes. A winning setting must be confirmed with one real drone_live run.

WHAT TO CHECK IF IT BREAKS
    - Replay with NO --set must match the original run's frames.csv target_id column; if not,
      the original was made with different code or config (compare the run date + git log).
"""

import argparse
import csv
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import yaml

import drone_live
import drone_render
import drone_track
import tracker

REPLAY_RESULTS = drone_live.RESULTS
TracksByFrame = dict[int, list[tracker.Track]]


def load_run(folder: Path) -> tuple[TracksByFrame, int]:
    """Every saved box of a drone_live run, grouped by frame, and the number of frames."""
    tracks: TracksByFrame = {}
    with open(folder / "boxes.csv", newline="") as f:
        for r in csv.DictReader(f):
            box = tracker.Track(float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]),
                                int(r["track_id"]), float(r["conf"]))
            tracks.setdefault(int(r["frame"]), []).append(box)
    with open(folder / "frames.csv", newline="") as f:
        n_frames = sum(1 for _ in csv.DictReader(f))
    return tracks, n_frames


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """A NEW config with some settings changed ("name=value"); unknown names are refused."""
    changed = dict(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"use name=value, got {item!r}")
        name, text = item.split("=", 1)
        if name not in cfg:
            raise ValueError(f"unknown setting {name!r} (not in the track: config)")
        changed[name] = yaml.safe_load(text)  # "30" -> 30, "1.5" -> 1.5, "true" -> True
    return changed


def replay(tracks: TracksByFrame, n_frames: int, cfg: dict) -> list[drone_track.Tracking]:
    """Run the tracking rules frame by frame on the saved boxes (no clicks)."""
    confirm, lost, _ = drone_live.settings_from_config(cfg)
    tracking = drone_track.Tracking()
    results = []
    for frame_idx in range(n_frames):
        tracking = drone_track.step(tracking, tracks.get(frame_idx, []), None, confirm, lost)
        results.append(tracking)
    return results


def save(folder: Path, tracks: TracksByFrame, results: list[drone_track.Tracking],
         cfg: dict) -> None:
    """frames.csv + boxes.csv in drone_live's format (so drone_track_eval can score them)."""
    _, lost, _ = drone_live.settings_from_config(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    frames, boxes = [], []
    for i, tracking in enumerate(results):
        seen = tracks.get(i, [])
        state = drone_track.track_state(tracking.memory, tracking.history, lost)
        frames.append([i, state.value, tracking.memory.target_id, len(seen),
                       len(tracking.confirmed), tracking.memory.frames_lost])
        boxes += drone_live.box_rows(i, seen, set(tracking.confirmed), tracking.memory.target_id)
    with open(folder / "frames.csv", "w", newline="") as f:
        csv.writer(f).writerows([drone_live.CSV_FIELDS, *frames])
    with open(folder / "boxes.csv", "w", newline="") as f:
        csv.writer(f).writerows([drone_live.BOX_FIELDS, *boxes])


def draw_video(video: Path, out: Path, tracks: TracksByFrame,
               results: list[drone_track.Tracking], cfg: dict) -> None:
    """Draw the replayed result on the original video, like drone_live does (no detector)."""
    _, lost, style = drone_live.settings_from_config(cfg)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    trail: tuple[drone_track.Point, ...] = ()
    writer, tracked_frames = None, 0
    try:
        for i, tracking in enumerate(results):
            ok, frame = cap.read()
            if not ok:
                break
            seen = tracks.get(i, [])
            trail = drone_render.update_trail(trail, tracking.memory, tracking.new_lock,
                                              style.trail_length)
            state = drone_track.track_state(tracking.memory, tracking.history, lost)
            tracked_frames = drone_live.next_tracked_frames(
                tracked_frames, tracking.memory.target_id is not None, tracking.new_lock)
            shapes = drone_render.plan_shapes(seen, set(tracking.confirmed), tracking.memory,
                                              lost, style, fps)
            hud = drone_render.hud_text(state, tracked_frames, fps, fps)
            drawn = drone_render.draw(frame, shapes, trail, hud, style)
            scale = min(1.0, drone_live.SAVE_MAX / max(drawn.shape[:2]))
            small = cv2.resize(drawn, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if writer is None:
                writer = drone_live.open_writer(out, fps, (small.shape[1], small.shape[0]))
            writer.write(np.ascontiguousarray(small))
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-run the tracking rules on saved boxes.")
    parser.add_argument("folder", type=Path, help="a drone_live results folder")
    parser.add_argument("--set", action="append", default=[], metavar="name=value",
                        help="change a track: setting (repeat for more)")
    parser.add_argument("--name", default=None, help="output folder name")
    parser.add_argument("--video", type=Path, default=None,
                        help="original video: also draw the new result (tracked.mp4)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    base = yaml.safe_load(drone_live.CONFIG_PATH.read_text())["track"]
    cfg = apply_overrides(base, args.set)
    saved, count = load_run(args.folder)
    replayed = replay(saved, count, cfg)
    suffix = "-".join(s.replace("=", "") for s in args.set) or "same"
    out_dir = REPLAY_RESULTS / f"20-replay-{date.today()}" / (
        drone_live.check_name(args.name or f"{args.folder.name}-{suffix}"))
    save(out_dir, saved, replayed, cfg)
    if args.video is not None:
        draw_video(args.video, out_dir / "tracked.mp4", saved, replayed, cfg)
    print(f"{count} frames replayed -> {out_dir}")
