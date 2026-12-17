"""pipeline.py - the whole loop so far (modules 1-7), on a clip or the webcam.

WHAT IT DOES
    Every frame:  YuNet faces -> ByteTrack IDs -> one of two paths:
      TRACKING (target ID on screen): verifier.py checks the target box.
          OK      -> clean face goes into the gallery (+ other faces as negatives)
          RISKY   -> faces overlap: gallery frozen, no judgement
          SUSPECT -> ID switch: purge gallery since the crossing, drop the ID, search
      otherwise (LOST / SEARCHING / CONFIRMING): every face is scored against the
          gallery and state.py votes; RE-LOCKED moves the target to the new ID.
    The gallery only grows while TRACKING + OK, so a search can never pollute it.
    Prints every state change (event log) and a timeline row every 15 frames.
    Module 8: the window is drawn by render.py; --log writes one CSV row per frame,
    --snapshots saves a picture on LOST / RE-LOCKED / SUSPECT.
    Web page (face preview): with `link`, every drawn picture + web_status() goes to the
    browser instead of an OpenCV window; clicks, pause and stop come back through it.

INPUTS
    config.yaml (all thresholds), --source clip or webcam, optional --click / --target-id,
    --log runs/x.csv, --snapshots runs/x (runs/ is not in git)

WHAT TO CHECK IF IT BREAKS
    - Never re-locks: look at the timeline scores of the returning face vs lock_sim.
    - Locks on a stranger: the stranger's timeline score is above lock_sim -> raise it,
      or the gallery holds the stranger (check "gallery" size before/after).
    - SUSPECT on a normal clip: drift_thresh too high; print target scores.
"""

import argparse
import csv
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

import capture  # module 1
import drone_window  # LiveLink: the mailbox to a web page (same as the drone page)
import embedder  # module 5
import gallery  # module 6
import proposer  # module 2
import render  # module 8
import select_target  # module 4
import state  # module 7
import tracker  # module 3
import verifier  # module 7
from state import Candidate, Mode, TargetState
from verifier import Verdict

TIMELINE_EVERY = 15  # print one timeline row every N frames
CLICK_RADIUS_PX = 30  # on-screen: a click this close to a small face still picks it
MAX_SCORED_FACES = 4  # while tracking, score every face only in small groups (SFace cost)

Face = tuple[int, proposer.Detection]  # (track ID, the detection under that track)
EmbedFn = Callable[[proposer.Detection], np.ndarray | None]


@dataclass(frozen=True)
class Settings:
    state: state.StateConfig
    verify: verifier.VerifierConfig
    gallery: gallery.GalleryConfig

    @classmethod
    def from_config(cls, config: dict) -> "Settings":
        return cls(state.StateConfig.from_config(config),
                   verifier.VerifierConfig.from_config(config),
                   gallery.GalleryConfig.from_config(config))


@dataclass(frozen=True)
class World:
    """Everything that changes from frame to frame (replaced, never edited)."""

    target: TargetState = field(default_factory=TargetState)
    check: verifier.VerifierState = field(default_factory=verifier.VerifierState)
    store: gallery.Gallery = field(default_factory=gallery.Gallery)
    verdict: Verdict | None = None


@dataclass(frozen=True)
class Event:
    frame_idx: int
    name: str              # "LOST", "RECOVERED", "SEARCHING", "RE-LOCKED", "SUSPECT ..."
    target_id: int | None  # target ID right after the event


@dataclass(frozen=True)
class Report:
    """What a run did: returned by run() so tests can check it on real clips."""

    events: tuple[Event, ...]
    world: World           # final state (target, gallery, negatives)
    frames: int            # video frames read


# ---- per-frame helpers --------------------------------------------------------------

def faces_on_screen(tracks: list[tracker.Track],
                    detections: list[proposer.Detection]) -> list[Face]:
    """Pair each track ID with its detection (only detections carry landmarks)."""
    pairs = [(t.track_id, gallery.matching_detection(t, detections)) for t in tracks]
    return [(tid, det) for tid, det in pairs if det is not None]


def make_embed(frame: np.ndarray, face_embedder: embedder.SFaceEmbedder) -> EmbedFn:
    """SFace each face at most once per frame (the verifier and search may both ask)."""
    cache: dict[proposer.Detection, np.ndarray] = {}

    def embed(det: proposer.Detection) -> np.ndarray | None:
        if det.landmarks is None:
            return None  # SFace cannot align a face without its 5 points
        if det not in cache:
            cache[det] = face_embedder.embed(frame, det)
        return cache[det]
    return embed


def candidates(faces: list[Face], store: gallery.Gallery, embed: EmbedFn,
               top_k: int) -> list[Candidate]:
    result = []
    for track_id, det in faces:
        emb = embed(det)
        if emb is not None:
            result.append(Candidate(track_id, gallery.similarity(store, emb, top_k),
                                    gallery.negative_similarity(store, emb)))
    return result


def grow_gallery(store: gallery.Gallery, target_det: proposer.Detection,
                 others: list[proposer.Detection], frame: np.ndarray, frame_idx: int,
                 cfg: gallery.GalleryConfig, embed: EmbedFn) -> gallery.Gallery:
    """Verdict OK: store the target if the crop is clean, others as negatives."""
    if gallery.clean_reason(target_det, others, frame.shape, cfg) is None:
        emb = embed(target_det)
        if emb is not None:
            store, _ = gallery.try_add(store, emb, frame_idx, cfg)
    if frame_idx % cfg.add_every == 0:
        for other in others:
            rest = [d for d in others if d is not other] + [target_det]
            emb = embed(other)
            if emb is not None and gallery.clean_reason(other, rest, frame.shape, cfg) is None:
                store = gallery.add_negative(store, emb, frame_idx, cfg)
    return store


# ---- one frame ------------------------------------------------------------------------

def tracking_step(world: World, faces: list[Face], frame: np.ndarray, frame_idx: int,
                  settings: Settings, embed: EmbedFn) -> tuple[World, str]:
    """Target ID on screen: verify it; grow the gallery only on OK."""
    target_id = world.target.target_id
    target_det = next((det for tid, det in faces if tid == target_id), None)
    if target_det is None:
        return world, ""
    others = [(tid, det) for tid, det in faces if tid != target_id]
    top_k = settings.gallery.top_k

    def sim_of(det: proposer.Detection) -> float | None:
        emb = embed(det)
        return None if emb is None else gallery.similarity(world.store, emb, top_k)

    check, verdict, rival = verifier.update(world.check, frame_idx, target_det, others,
                                            sim_of, settings.verify)
    if verdict is Verdict.SUSPECT:
        since = check.crossing_started_at
        store = world.store if since < 0 else gallery.purge_since(world.store, since)
        caught = state.suspect(world.target, frame_idx)
        return World(caught, verifier.VerifierState(), store, verdict), \
            f"SUSPECT (rival ID {rival})" if rival is not None else "SUSPECT (drift)"
    store = world.store
    if verdict is Verdict.OK:
        store = grow_gallery(store, target_det, [d for _, d in others], frame,
                             frame_idx, settings.gallery, embed)
    return replace(world, check=check, store=store, verdict=verdict), ""


def process(world: World, faces: list[Face], visible: set[int], frame: np.ndarray,
            frame_idx: int, settings: Settings, embed: EmbedFn) -> tuple[World, str]:
    target = world.target
    if target.mode is Mode.TRACKING and target.target_id in visible:
        return tracking_step(world, faces, frame, frame_idx, settings, embed)
    searching = target.mode not in (Mode.IDLE, Mode.TRACKING)
    # A small memory (late click) cannot tell look-alikes apart: a brother passed the
    # lock line with 9 views (2026-12-17). Below min_views nobody gets a vote.
    enough = len(world.store.positives) >= settings.state.min_views
    found = (candidates(faces, world.store, embed, settings.gallery.top_k)
             if searching and enough else [])
    new_target, event = state.step(target, frame_idx, visible, found, settings.state)
    check = verifier.VerifierState() if event in ("RE-LOCKED", "RECOVERED") else world.check
    return replace(world, target=new_target, check=check, verdict=None), event


# ---- display + printing ----------------------------------------------------------------

def fmt(score: float | None) -> str:
    return "  -  " if score is None else f"{score:5.2f}"


def face_scores(world: World, faces: list[Face], embed: EmbedFn,
                top_k: int) -> dict[int, float | None]:
    """Gallery score per track ID, for the overlay and the log. SFace on a 30-face crowd
    costs ~0.5 s, so while tracking only the target (and small groups) are scored;
    while searching every face was already embedded this frame (cached)."""
    mode = world.target.mode
    if mode is Mode.IDLE or not world.store.positives:
        return {}
    if mode is Mode.TRACKING and len(faces) > MAX_SCORED_FACES:
        faces = [f for f in faces if f[0] == world.target.target_id]
    return {c.track_id: c.target_sim for c in candidates(faces, world.store, embed, top_k)}


def verdict_text(world: World, min_views: int = 0) -> str:
    n = len(world.store.positives)
    searching = world.target.mode in (Mode.LOST, Mode.SEARCHING, Mode.CONFIRMING)
    if searching and n < min_views:  # the re-lock guard is on: say so, or it looks stuck
        return f"MEMORY TOO SMALL ({n}/{min_views}) - click again"
    if world.verdict is None:
        return "-"
    if world.verdict is Verdict.OK and not world.store.positives:
        return "UNVERIFIED (gallery empty)"  # OK only means "no evidence" here
    return world.verdict.value


def make_record(world: World, frame_idx: int, seconds: float,
                scores: dict[int, float | None], event: str,
                min_views: int = 0) -> render.FrameRecord:
    target_id = world.target.target_id
    others = [(tid, s) for tid, s in scores.items() if tid != target_id and s is not None]
    best_id, best_score = max(others, key=lambda pair: pair[1], default=(None, None))
    return render.FrameRecord(
        frame_idx=frame_idx, seconds=seconds, mode=world.target.mode, target_id=target_id,
        verdict=verdict_text(world, min_views), target_score=scores.get(target_id) if target_id is not None else None,
        best_other_id=best_id, best_other_score=best_score,
        gallery=len(world.store.positives), negatives=len(world.store.negatives), event=event)


def face_labels(world: World, faces: list[Face],
                scores: dict[int, float | None]) -> list[render.FaceLabel]:
    locked = world.target.mode is Mode.TRACKING
    return [render.FaceLabel(tid, det, scores.get(tid),
                             is_target=locked and tid == world.target.target_id)
            for tid, det in faces]


def timeline_row(rec: render.FrameRecord, face_count: int) -> str:
    other = "" if rec.best_other_id is None else \
        f"  best other ID{rec.best_other_id}:{fmt(rec.best_other_score)}"
    return (f"{rec.seconds:6.1f}s  {rec.mode.value:10s} target {rec.target_id}"
            f"  gallery {rec.gallery:2d}  faces {face_count:2d}"
            f"  target score {fmt(rec.target_score)}{other}")


def pick_face(tracks: list[tracker.Track], point: tuple[int, int],
              scale: float) -> int | None:
    """Screen click -> track ID. Inside a box wins; else the nearest face centre
    within CLICK_RADIUS_PX on screen (street faces are only ~20 px wide on screen)."""
    x, y = point[0] / scale, point[1] / scale
    hit = select_target.pick_track(tracks, x, y)
    if hit is not None or not tracks:
        return hit

    def distance(t: tracker.Track) -> float:
        return float(np.hypot((t.x1 + t.x2) / 2 - x, (t.y1 + t.y2) / 2 - y))
    nearest = min(tracks, key=distance)
    return nearest.track_id if distance(nearest) * scale <= CLICK_RADIUS_PX else None


def freeze_and_pick(display: np.ndarray, tracks: list[tracker.Track],
                    clicks: select_target.ClickBox, scale: float) -> int | None | str:
    """SPACE: module 4's frozen-frame picker, on the shrunk picture."""
    shrunk = [replace(t, x1=t.x1 * scale, y1=t.y1 * scale,
                      x2=t.x2 * scale, y2=t.y2 * scale) for t in tracks]
    return select_target.pick_on_frozen_frame(display, shrunk, clicks)


def new_target(world: World, picked: int | None) -> World:
    """New click = new empty gallery (decided 2026-12-04). Same face again = keep."""
    if picked is None or picked == world.target.target_id:
        return world
    print(f"target = track ID {picked} - new empty gallery")
    return World(target=state.start(picked))


def auto_pick(world: World, visible: set[int], wanted: int | None,
              frame_idx: int) -> World:
    """No clicking: take --target-id when it appears, else the first face seen."""
    if not visible or (wanted is not None and wanted not in visible):
        return world
    picked = wanted if wanted is not None else min(visible)
    print(f"target = track ID {picked} (frame {frame_idx})")
    return World(target=state.start(picked))


# ---- web page (face preview) -----------------------------------------------------------

def window_wait_ms(started: float | None, seconds: float, now: float, fallback: int) -> int:
    """How long the window waits for a key: only the time left until this frame's moment.

    Waiting a whole frame AFTER the work made a 30 fps clip play at about half speed.
    started=None (camera): the fixed delay. Never below 1 ms: OpenCV needs it to read keys.
    """
    if started is None:
        return fallback
    return max(1, round((started + seconds - now) * 1000))


def web_status(rec: render.FrameRecord, face_count: int, fps: float) -> dict:
    """The numbers the face page shows for one picture (plain JSON values)."""
    def rounded(score: float | None) -> float | None:
        return None if score is None else round(score, 2)
    return {"page": rec.frame_idx, "seconds": round(rec.seconds, 2),
            "state": rec.mode.value, "target_id": rec.target_id, "verdict": rec.verdict,
            "score": rounded(rec.target_score), "other_id": rec.best_other_id,
            "other_score": rounded(rec.best_other_score), "faces": face_count,
            "gallery": rec.gallery, "negatives": rec.negatives, "event": rec.event,
            "video_fps": fps}


def web_click(world: World, point: tuple[float, float],
              clicked: tuple[list[tracker.Track], float] | None) -> World:
    """A browser click, judged on the picture the user SAW (its tracks and scale)."""
    if clicked is None:
        return world
    tracks, scale = clicked
    picked = pick_face(tracks, (int(point[0]), int(point[1])), scale)
    if picked is None:
        print(f"web click at {point} hit no face")
    return new_target(world, picked)


def web_step(link: drone_window.LiveLink, world: World, frame: np.ndarray,
             labels: list[render.FaceLabel], rec: render.FrameRecord,
             tracks: list[tracker.Track], status: dict, max_height: int) -> World:
    """Send the drawn picture to the page, then apply a click made on it."""
    scale = render.fit_scale(frame, max_height)
    link.publish(render.draw_overlay(frame, labels, rec, scale), (tracks, scale), status)
    point = link.take_click()
    return world if point is None else web_click(world, point, link.clicked_on())


# ---- main loop --------------------------------------------------------------------------

def handle_keys(world: World, key: int, display: np.ndarray, tracks: list[tracker.Track],
                clicks: select_target.ClickBox, scale: float) -> World | None:
    """C clears, SPACE freezes for a calm click, a live click picks. None = quit."""
    if key == capture.QUIT_KEY:
        return None
    if key == select_target.CLEAR_KEY:
        print("target cleared")
        return World()
    if key == select_target.SPACE_KEY:
        picked = freeze_and_pick(display, tracks, clicks, scale)
        if picked == "quit":
            return None
        return new_target(world, picked if isinstance(picked, int) else None)
    point = clicks.take()
    if point is None:
        return world
    picked = pick_face(tracks, point, scale)
    if picked is None:
        print(f"click at {point} hit no face - try again (or SPACE to freeze)")
    return new_target(world, picked)


def save_snapshot(folder: Path, frame: np.ndarray, labels: list[render.FaceLabel],
                  rec: render.FrameRecord) -> None:
    """Full-size picture of the moment, with the overlay, for the README / diagnosis."""
    path = folder / render.snapshot_name(rec.frame_idx, rec.event)
    if not cv2.imwrite(str(path), render.draw_overlay(frame, labels, rec, scale=1.0)):
        print(f"could not save snapshot {path}")


def run(source: capture.Source, config: dict, wanted: int | None,
        show: bool, click: bool, every: int, start: World | None = None,
        log_path: Path | None = None, snapshot_dir: Path | None = None,
        link: drone_window.LiveLink | None = None, realtime: bool = True) -> Report:
    """Run the loop. `start` lets a test begin from an existing gallery.
    `log_path`: one CSV row per processed frame. `snapshot_dir`: a picture per key event.
    `link`: a web page instead of a window; `realtime`: a video file plays at its own
    speed there (False = as fast as possible, for tests)."""
    settings = Settings.from_config(config)
    # ByteTrack counts PROCESSED frames, our frame_idx counts VIDEO frames.
    lost_frames = settings.state.lost_frames * every
    settings = replace(settings, state=replace(settings.state, lost_frames=lost_frames))
    detector = proposer.build_proposer(config)
    face_tracker = tracker.build_tracker(config)
    face_embedder = embedder.SFaceEmbedder(config["embed_model"])
    cap = capture.open_capture(source)
    # Skipped frames are not shown, so wait one frame-time per SHOWN frame.
    delay_ms = capture.playback_delay_ms(cap, isinstance(source, str)) * every
    fps = cap.get(cv2.CAP_PROP_FPS) or capture.FALLBACK_FPS

    world = start if start is not None else World()
    events: list[Event] = []
    clicks = select_target.ClickBox()
    if click and show:  # no window for a web page (macOS: not possible off the main thread)
        cv2.namedWindow(capture.WINDOW_NAME)
        cv2.setMouseCallback(capture.WINDOW_NAME, clicks.on_mouse)
    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
    log_file = None
    log = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("w", newline="")
        log = csv.writer(log_file)
        log.writerow(render.CSV_HEADER)
    frame_idx = 0
    started = time.monotonic()
    pace = realtime and isinstance(source, str)  # a webcam paces itself
    try:
        while True:
            if link is not None:
                waited_from = time.monotonic()
                if not link.wait_for_go():
                    break  # Stop pressed on the page
                started += time.monotonic() - waited_from  # a pause does not make it rush
            if frame_idx % every != 0:  # --every 2 on a 60 fps clip: process 30 fps
                if not cap.grab():  # grab() skips a frame without decoding it
                    break
                frame_idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            detections = detector.detect(frame)
            tracks = face_tracker.update(detections, frame)
            faces = faces_on_screen(tracks, detections)
            visible = {t.track_id for t in tracks}
            embed = make_embed(frame, face_embedder)
            if world.target.mode is Mode.IDLE and not click:
                world = auto_pick(world, visible, wanted, frame_idx)

            world, event = process(world, faces, visible, frame, frame_idx, settings, embed)
            seconds = frame_idx / fps
            if event:
                events.append(Event(frame_idx, event, world.target.target_id))
                print(f"{seconds:6.1f}s  frame {frame_idx:5d}  {event:22s} -> "
                      f"{world.target.mode.value} target {world.target.target_id}")
            scores = face_scores(world, faces, embed, settings.gallery.top_k)
            rec = make_record(world, frame_idx, seconds, scores, event,
                              settings.state.min_views)
            labels = face_labels(world, faces, scores)
            if log is not None:
                log.writerow(render.to_row(rec))
            if snapshot_dir is not None and render.should_snapshot(event):
                save_snapshot(snapshot_dir, frame, labels, rec)
            if frame_idx % TIMELINE_EVERY == 0:
                print(timeline_row(rec, len(faces)))

            if link is not None:
                world = web_step(link, world, frame, labels, rec, tracks,
                                 web_status(rec, len(faces), fps), config["display_height"])
                if pace:  # wait until this frame's moment in the video
                    time.sleep(max(0.0, started + seconds - time.monotonic()))
            if show:
                scale = render.fit_scale(frame, config["display_height"])
                display = render.draw_overlay(frame, labels, rec, scale)
                cv2.imshow(capture.WINDOW_NAME, display)
                wait = window_wait_ms(started if pace else None, seconds,
                                      time.monotonic(), delay_ms)
                key = cv2.waitKey(wait) & 0xFF
                if not click and key == capture.QUIT_KEY:
                    break
                if click:
                    frozen_from = time.monotonic()
                    next_world = handle_keys(world, key, display, tracks, clicks, scale)
                    if key == select_target.SPACE_KEY:  # a freeze does not make it rush
                        started += time.monotonic() - frozen_from
                    if next_world is None:
                        break
                    world = next_world
            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if log_file is not None:
            log_file.close()
            print(f"log: {log_path}")
    print(f"\nend: {world.target.mode.value}, target {world.target.target_id}, "
          f"gallery {len(world.store.positives)}, negatives {len(world.store.negatives)}")
    return Report(tuple(events), world, frame_idx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track, verify and re-link the target.")
    parser.add_argument("--source", default=None,
                        help="webcam index or video path (default: config.yaml)")
    parser.add_argument("--target-id", type=int, default=None,
                        help="track ID to follow (default: the first one seen)")
    parser.add_argument("--click", action="store_true",
                        help="pick the target by clicking a face (C = clear, Q = quit)")
    parser.add_argument("--no-window", action="store_true",
                        help="print only, no video window (faster)")
    parser.add_argument("--every", type=int, default=1,
                        help="process every N-th frame (2 = 60 fps clip at 30 fps)")
    parser.add_argument("--min-face-px", type=int, default=None,
                        help="experiment: override gallery_min_face_px (small faces)")
    parser.add_argument("--log", type=Path, default=None,
                        help="write one CSV row per frame, e.g. runs/crossing.csv")
    parser.add_argument("--snapshots", type=Path, default=None,
                        help="save a picture on LOST / RE-LOCKED / SUSPECT, e.g. runs/crossing")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    settings = proposer.load_config()
    if args.min_face_px is not None:  # new dict, config.yaml untouched
        settings = {**settings, "gallery_min_face_px": args.min_face_px}
    run(capture.load_source(args.source), settings,
        args.target_id, not args.no_window, args.click, max(1, args.every),
        log_path=args.log, snapshot_dir=args.snapshots)
