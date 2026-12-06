"""gallery.py - Module 6: a memory of several CLEAN face embeddings of the target.

WHAT IT DOES
    Module 5 showed that ONE reference face is fragile: the first frame scored only
    0.30-0.41 against the same person, a frame 1 s later 0.89. The gallery keeps many
    good embeddings instead, so one bad photo cannot ruin the match:
      - only clean crops go in (confident, not overlapping anyone, big enough,
        face-shaped, not cut off at the edge, with landmarks)
      - at most one every `add_every` frames (neighbouring frames are near-copies)
      - when warm-up fills, the odd one out is dropped (the bad-first-frame fix)
      - after warm-up, a new embedding must agree with the gallery (keeps strangers out)
      - capped size, oldest dropped first (keeps it recent)
      - a small NEGATIVE gallery of other people, for module 7
      - purge_since(frame) removes everything stored from a frame on (undo, module 7)
    The Gallery never changes in place: every function returns a NEW Gallery.
    Run it directly to watch the gallery grow on a clip.

INPUTS
    config.yaml   -> gallery_* and negative_max_size, plus proposer/tracker/embedder settings
    embeddings    -> NumPy arrays of length 1 from embedder.py (any length works in tests)

OUTPUTS
    try_add(...)            -> (new Gallery, reason string such as "added" or "disagrees")
    clean_reason(...)       -> None if the crop is clean, else the rule it broke
    similarity(...)         -> mean of the top-k scores vs the gallery, or None if empty

WHAT TO CHECK IF IT BREAKS
    - Gallery never grows: look at the reason counts printed at the end. "low conf" or
      "too small" = loosen gallery_min_conf / gallery_min_face_px; "disagrees" = the
      warm-up photos were bad or gallery_admit_sim is too high.
    - Gallery accepts strangers: gallery_admit_sim too low (module 5: different people
      scored up to 0.34), or the warm-up photos were of the wrong person.
    - Target box never appears: the target is the FIRST track ID seen; use --target-id.
"""

import argparse
from collections import Counter
from dataclasses import dataclass, replace

import cv2
import numpy as np

import capture  # module 1: open a video file / webcam
import embedder  # module 5: SFace embeddings and cosine similarity
import proposer  # module 2: Detection and the face detector
import select_target  # module 4: mouse clicks -> track ID
import tracker  # module 3: track IDs

EDGE_MARGIN_PX = 2  # a box this close to the border is probably a cut-off face
TIMELINE_EVERY = 15  # print one timeline row every N frames
TARGET_COLOR = (0, 255, 0)  # green (BGR)
OTHER_COLOR = (0, 255, 255)  # yellow (BGR)
TEXT_COLOR = (255, 255, 255)


@dataclass(frozen=True)
class GalleryConfig:
    min_conf: float  # detector confidence needed to count as clean
    max_overlap: float  # IoU with another face at or above this = not clean
    min_face_px: float  # box height below this = too small
    aspect_min: float  # allowed height / width range
    aspect_max: float
    add_every: int  # frames between stored embeddings
    warmup: int  # entries collected before the admit check starts
    admit_sim: float  # a new embedding must score at least this vs the gallery
    top_k: int  # similarity = mean of the best k scores
    max_size: int  # positives kept (oldest dropped)
    negative_max_size: int  # negatives kept (oldest dropped)

    @classmethod
    def from_config(cls, config: dict) -> "GalleryConfig":
        aspect_min, aspect_max = config["gallery_aspect"]
        return cls(
            min_conf=config["gallery_min_conf"],
            max_overlap=config["gallery_max_overlap"],
            min_face_px=config["gallery_min_face_px"],
            aspect_min=aspect_min,
            aspect_max=aspect_max,
            add_every=config["gallery_add_every"],
            warmup=config["gallery_warmup"],
            admit_sim=config["gallery_admit_sim"],
            top_k=config["gallery_top_k"],
            max_size=config["gallery_max_size"],
            negative_max_size=config["negative_max_size"],
        )


@dataclass(frozen=True, eq=False)
class Entry:
    """One stored embedding and the frame it came from (needed for purge_since)."""

    embedding: np.ndarray
    frame_idx: int


@dataclass(frozen=True)
class Gallery:
    positives: tuple[Entry, ...] = ()  # the target
    negatives: tuple[Entry, ...] = ()  # other people (distractors)


# ---- clean-crop rules ---------------------------------------------------------------

def iou(a: proposer.Detection, b: proposer.Detection) -> float:
    """Overlap of two boxes: shared area / combined area. 0 = apart, 1 = identical."""
    inter_w = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    inter_h = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = inter_w * inter_h
    union = embedder.box_area(a) + embedder.box_area(b) - inter
    return inter / union if union > 0 else 0.0


def touches_edge(det: proposer.Detection, frame_shape: tuple[int, ...]) -> bool:
    height, width = frame_shape[:2]
    return (det.x1 <= EDGE_MARGIN_PX or det.y1 <= EDGE_MARGIN_PX
            or det.x2 >= width - EDGE_MARGIN_PX or det.y2 >= height - EDGE_MARGIN_PX)


def clean_reason(
    det: proposer.Detection, others: list[proposer.Detection],
    frame_shape: tuple[int, ...], cfg: GalleryConfig,
) -> str | None:
    """None if this face is clean enough to store, otherwise the first rule it broke."""
    width = det.x2 - det.x1
    height = det.y2 - det.y1
    if det.conf < cfg.min_conf:
        return "low conf"
    if any(iou(det, other) >= cfg.max_overlap for other in others):
        return "overlap"  # the crop may contain part of another person
    if height < cfg.min_face_px:
        return "too small"
    if width <= 0 or not cfg.aspect_min <= height / width <= cfg.aspect_max:
        return "odd shape"
    if touches_edge(det, frame_shape):
        return "at edge"
    if det.landmarks is None:
        return "no landmarks"  # SFace cannot align the face without them
    return None


# ---- scoring ------------------------------------------------------------------------

def similarity(gallery: Gallery, emb: np.ndarray, top_k: int) -> float | None:
    """Mean of the best `top_k` scores vs the target. One bad entry barely moves it."""
    if not gallery.positives:
        return None
    scores = sorted((embedder.cosine_similarity(e.embedding, emb)
                     for e in gallery.positives), reverse=True)
    return float(np.mean(scores[:top_k]))


def negative_similarity(gallery: Gallery, emb: np.ndarray) -> float | None:
    """Best score vs any distractor: high = this face looks like someone else we saw."""
    if not gallery.negatives:
        return None
    return max(embedder.cosine_similarity(e.embedding, emb) for e in gallery.negatives)


# ---- changing the gallery (always returns a NEW Gallery) -----------------------------

def drop_outliers(entries: tuple[Entry, ...], admit_sim: float) -> tuple[Entry, ...]:
    """Keep entries whose AVERAGE score vs the other entries is at least admit_sim.

    Example: A-B 0.35, A-C 0.30, B-C 0.88 -> A averages 0.33 (dropped),
    B 0.62 and C 0.59 (kept).
    """
    kept = []
    for entry in entries:
        scores = [embedder.cosine_similarity(entry.embedding, other.embedding)
                  for other in entries if other is not entry]
        if not scores or np.mean(scores) >= admit_sim:
            kept.append(entry)
    return tuple(kept)


def try_add(
    gallery: Gallery, emb: np.ndarray, frame_idx: int, cfg: GalleryConfig
) -> tuple[Gallery, str]:
    """Try to store a CLEAN target embedding. Returns (new gallery, reason)."""
    positives = gallery.positives
    if positives and frame_idx - positives[-1].frame_idx < cfg.add_every:
        return gallery, "too soon"
    if len(positives) >= cfg.warmup:
        score = similarity(gallery, emb, cfg.top_k)
        if score is not None and score < cfg.admit_sim:
            return gallery, "disagrees"

    grown = (positives + (Entry(emb, frame_idx),))[-cfg.max_size:]
    if len(grown) == cfg.warmup:  # warm-up just filled: throw out the odd one(s)
        pruned = drop_outliers(grown, cfg.admit_sim)
        dropped = len(grown) - len(pruned)
        if dropped:
            return replace(gallery, positives=pruned), f"added, dropped {dropped} outlier"
    return replace(gallery, positives=grown), "added"


def add_negative(
    gallery: Gallery, emb: np.ndarray, frame_idx: int, cfg: GalleryConfig
) -> Gallery:
    """Remember a clean face of someone who is NOT the target (oldest dropped)."""
    grown = (gallery.negatives + (Entry(emb, frame_idx),))[-cfg.negative_max_size:]
    return replace(gallery, negatives=grown)


def purge_since(gallery: Gallery, frame_idx: int) -> Gallery:
    """Undo: forget everything stored at or after frame_idx (module 7 rollback).
    Negatives too: after an unnoticed ID swap the REAL target was the "other person"
    and may have been stored as a negative."""
    return replace(
        gallery,
        positives=tuple(e for e in gallery.positives if e.frame_idx < frame_idx),
        negatives=tuple(e for e in gallery.negatives if e.frame_idx < frame_idx),
    )


# ---- demo: watch the gallery grow on a clip -------------------------------------------

def matching_detection(
    track: tracker.Track, detections: list[proposer.Detection]
) -> proposer.Detection | None:
    """The Detection under a Track (Tracks have no landmarks, Detections do)."""
    track_box = proposer.Detection(track.x1, track.y1, track.x2, track.y2, track.conf, 0)
    best = max(detections, key=lambda d: iou(d, track_box), default=None)
    if best is None or iou(best, track_box) <= 0:
        return None
    return best


def step_target(
    store: Gallery, target_det: proposer.Detection, others: list[proposer.Detection],
    frame: np.ndarray, frame_idx: int, cfg: GalleryConfig,
    face_embedder: embedder.SFaceEmbedder, accept_all: bool,
) -> tuple[Gallery, str, np.ndarray | None]:
    """Check the target crop, embed it if clean, try to store it."""
    reason = None if accept_all else clean_reason(target_det, others, frame.shape, cfg)
    if reason is not None or target_det.landmarks is None:
        return store, reason or "no landmarks", None
    emb = face_embedder.embed(frame, target_det)
    store, reason = try_add(store, emb, frame_idx, cfg)
    return store, reason, emb


def step_negatives(
    store: Gallery, others: list[proposer.Detection], frame: np.ndarray,
    frame_idx: int, cfg: GalleryConfig, face_embedder: embedder.SFaceEmbedder,
) -> Gallery:
    """Remember clean faces of everyone who is not the target."""
    for other in others:
        rest = [d for d in others if d is not other]
        if clean_reason(other, rest, frame.shape, cfg) is None:
            store = add_negative(store, face_embedder.embed(frame, other), frame_idx, cfg)
    return store


def handle_click(
    clicks: select_target.ClickBox, key: int, tracks: list[tracker.Track],
    target_id: int | None,
) -> tuple[int | None, bool]:
    """Returns (target_id, start_fresh). A click on a different face, or C, starts a new
    empty gallery: one gallery must only ever hold ONE person."""
    if key == select_target.CLEAR_KEY:
        print("target cleared")
        return None, True
    point = clicks.take()
    if point is None:
        return target_id, False
    picked = select_target.pick_track(tracks, *point)
    if picked is None:
        print(f"click at {point} hit no face - try again")
        return target_id, False
    if picked == target_id:
        return target_id, False  # same person clicked again: keep the gallery
    print(f"target = track ID {picked} - new empty gallery")
    return picked, True


def label_face(frame: np.ndarray, det: proposer.Detection, text: str,
               color: tuple[int, int, int]) -> None:
    cv2.rectangle(frame, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)), color, 2)
    cv2.putText(frame, text, (int(det.x1), max(int(det.y1) - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def fmt(score: float | None) -> str:
    return "  -  " if score is None else f"{score:5.2f}"


def run(source: capture.Source, config: dict, target_id: int | None,
        accept_all: bool, show: bool, click: bool) -> None:
    cfg = GalleryConfig.from_config(config)
    if accept_all:  # experiment: store every frame, no checks at all
        cfg = replace(cfg, add_every=1, warmup=cfg.max_size + 1)
    detector = proposer.build_proposer(config)
    face_tracker = tracker.build_tracker(config)
    face_embedder = embedder.SFaceEmbedder(config["embed_model"])
    cap = capture.open_capture(source)
    delay_ms = capture.playback_delay_ms(cap, isinstance(source, str))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # only used to print seconds

    store = Gallery()
    first_face: np.ndarray | None = None  # module 5's single reference, for comparison
    reasons: Counter[str] = Counter()
    last_reason = "-"
    frame_idx = 0
    clicks = select_target.ClickBox()
    if click:  # the window must exist before a mouse callback can be attached
        cv2.namedWindow(capture.WINDOW_NAME)
        cv2.setMouseCallback(capture.WINDOW_NAME, clicks.on_mouse)
    print("time   gallery  vs-first-face  vs-gallery  (score of the biggest face)")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = detector.detect(frame)
            tracks = face_tracker.update(detections, frame)
            if target_id is None and tracks and not click:
                target_id = tracks[0].track_id
                print(f"target = track ID {target_id} (first seen, frame {frame_idx})")

            target = next((t for t in tracks if t.track_id == target_id), None)
            target_det = matching_detection(target, detections) if target else None
            others = [d for d in detections if d is not target_det]

            if target_det is not None:
                store, last_reason, emb = step_target(
                    store, target_det, others, frame, frame_idx, cfg,
                    face_embedder, accept_all)
                if first_face is None and emb is not None:
                    first_face = emb
                reasons[last_reason] += 1
            # Negatives only while the target is visible in the SAME frame: two faces at
            # once must be two people. Without this, the target coming back under a new
            # track ID would be stored as "not the target" (seen on leave_return.mp4).
            if target_det is not None and frame_idx % cfg.add_every == 0:
                store = step_negatives(store, others, frame, frame_idx, cfg, face_embedder)

            scored = [(d, face_embedder.embed(frame, d)) for d in detections
                      if d.landmarks is not None]
            if frame_idx % TIMELINE_EVERY == 0 and scored:
                _, emb = max(scored, key=lambda pair: embedder.box_area(pair[0]))
                vs_first = (None if first_face is None
                            else embedder.cosine_similarity(first_face, emb))
                print(f"{frame_idx / fps:5.1f}s  {len(store.positives):5d}    "
                      f"{fmt(vs_first)}         {fmt(similarity(store, emb, cfg.top_k))}")

            if show:
                display = frame.copy()
                for det, emb in scored:  # label = score vs album / vs negatives
                    color = TARGET_COLOR if det is target_det else OTHER_COLOR
                    text = (f"{fmt(similarity(store, emb, cfg.top_k))} /"
                            f"{fmt(negative_similarity(store, emb))}")
                    label_face(display, det, text, color)
                status = "click a face" if target_id is None else f"target ID {target_id}"
                cv2.putText(display, f"{status}  gallery {len(store.positives)}  "
                            f"negatives {len(store.negatives)}  last: {last_reason}",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)
                cv2.imshow(capture.WINDOW_NAME, display)
                key = cv2.waitKey(delay_ms) & 0xFF
                if key == capture.QUIT_KEY:
                    break
                if click:
                    target_id, fresh = handle_click(clicks, key, tracks, target_id)
                    if fresh:
                        store, first_face, last_reason = Gallery(), None, "-"
            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nfinal gallery: {len(store.positives)} target, {len(store.negatives)} negatives")
    print("stored at frames:", [e.frame_idx for e in store.positives])
    print("target-frame reasons:", dict(reasons.most_common()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch the target gallery grow.")
    parser.add_argument("--source", default=None,
                        help="webcam index or video path (default: config.yaml)")
    parser.add_argument("--target-id", type=int, default=None,
                        help="track ID to remember (default: the first one seen)")
    parser.add_argument("--accept-all", action="store_true",
                        help="experiment: store every frame with no checks")
    parser.add_argument("--add-every", type=int, default=None,
                        help="experiment: override gallery_add_every from config.yaml")
    parser.add_argument("--click", action="store_true",
                        help="pick the target by clicking a face (C = clear, Q = quit)")
    parser.add_argument("--no-window", action="store_true",
                        help="print only, no video window (faster)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    settings = proposer.load_config()
    if args.add_every is not None:
        settings = {**settings, "gallery_add_every": args.add_every}  # new dict, file untouched
    run(capture.load_source(args.source), settings,
        args.target_id, args.accept_all, not args.no_window, args.click)
