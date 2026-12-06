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

INPUTS
    config.yaml (all thresholds), --source clip or webcam, optional --click / --target-id

WHAT TO CHECK IF IT BREAKS
    - Never re-locks: look at the timeline scores of the returning face vs lock_sim.
    - Locks on a stranger: the stranger's timeline score is above lock_sim -> raise it,
      or the gallery holds the stranger (check "gallery" size before/after).
    - SUSPECT on a normal clip: drift_thresh too high; print target scores.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

import capture  # module 1
import embedder  # module 5
import gallery  # module 6
import proposer  # module 2
import select_target  # module 4
import state  # module 7
import tracker  # module 3
import verifier  # module 7
from state import Candidate, Mode, TargetState
from verifier import Verdict

TIMELINE_EVERY = 15  # print one timeline row every N frames
CLICK_RADIUS_PX = 30  # on-screen: a click this close to a small face still picks it
TARGET_COLOR = (0, 255, 0)  # green (BGR)
OTHER_COLOR = (0, 255, 255)  # yellow (BGR)
TEXT_COLOR = (255, 255, 255)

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
    found = (candidates(faces, world.store, embed, settings.gallery.top_k)
             if searching else [])
    new_target, event = state.step(target, frame_idx, visible, found, settings.state)
    check = verifier.VerifierState() if event in ("RE-LOCKED", "RECOVERED") else world.check
    return replace(world, target=new_target, check=check, verdict=None), event


# ---- display + printing ----------------------------------------------------------------

def fmt(score: float | None) -> str:
    return "  -  " if score is None else f"{score:5.2f}"


def timeline_row(world: World, faces: list[Face], embed: EmbedFn, top_k: int,
                 seconds: float) -> str:
    """Scores only the faces that matter: SFace on a 30-face crowd costs ~0.5 s."""
    mode = world.target.mode
    if mode is Mode.TRACKING:
        scored = [f for f in faces if f[0] == world.target.target_id]
    elif mode is Mode.IDLE:
        scored = []
    else:  # searching: these faces were already embedded this frame (cached)
        scored = faces
    scores = "  ".join(f"ID{c.track_id}:{fmt(c.target_sim)}"
                       for c in candidates(scored, world.store, embed, top_k))
    return (f"{seconds:6.1f}s  {mode.value:10s} target {world.target.target_id}"
            f"  gallery {len(world.store.positives):2d}  faces {len(faces):2d}  {scores}")


def fit_scale(frame: np.ndarray, max_height: int) -> float:
    """Shrink factor so a tall (phone) video fits on the screen; never enlarge."""
    return min(1.0, max_height / frame.shape[0])


def scale_box(det: proposer.Detection, scale: float) -> proposer.Detection:
    return replace(det, x1=det.x1 * scale, y1=det.y1 * scale,
                   x2=det.x2 * scale, y2=det.y2 * scale)


def draw(frame: np.ndarray, world: World, faces: list[Face], scale: float) -> np.ndarray:
    """Shrink first, then draw, so text stays readable on a shrunk tall video."""
    display = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame.copy()
    locked = world.target.mode is Mode.TRACKING
    for track_id, det in faces:
        is_target = locked and track_id == world.target.target_id
        color = TARGET_COLOR if is_target else OTHER_COLOR
        gallery.label_face(display, scale_box(det, scale), str(track_id), color)
    verdict = world.verdict.value if world.verdict else "-"
    if verdict == Verdict.OK.value and not world.store.positives:
        verdict = "UNVERIFIED (gallery empty)"  # OK only means "no evidence" here
    status = (f"{world.target.mode.value}  target {world.target.target_id}  "
              f"verdict {verdict}  gallery {len(world.store.positives)}")
    cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)
    cv2.putText(display, "click / SPACE freeze / C clear / Q quit", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
    return display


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


def run(source: capture.Source, config: dict, wanted: int | None,
        show: bool, click: bool, every: int, start: World | None = None) -> Report:
    """Run the loop. `start` lets a test begin from an existing gallery."""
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
    if click:
        cv2.namedWindow(capture.WINDOW_NAME)
        cv2.setMouseCallback(capture.WINDOW_NAME, clicks.on_mouse)
    frame_idx = 0
    try:
        while True:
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
            if frame_idx % TIMELINE_EVERY == 0:
                print(timeline_row(world, faces, embed, settings.gallery.top_k, seconds))

            if show:
                scale = fit_scale(frame, config["display_height"])
                display = draw(frame, world, faces, scale)
                cv2.imshow(capture.WINDOW_NAME, display)
                key = cv2.waitKey(delay_ms) & 0xFF
                if not click and key == capture.QUIT_KEY:
                    break
                if click:
                    next_world = handle_keys(world, key, display, tracks, clicks, scale)
                    if next_world is None:
                        break
                    world = next_world
            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    settings = proposer.load_config()
    if args.min_face_px is not None:  # new dict, config.yaml untouched
        settings = {**settings, "gallery_min_face_px": args.min_face_px}
    run(capture.load_source(args.source), settings,
        args.target_id, not args.no_window, args.click, max(1, args.every))
