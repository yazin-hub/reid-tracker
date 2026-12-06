"""render.py - Module 8: a debug overlay, a per-frame CSV log and event snapshots.

WHAT IT DOES
    Makes every failure diagnosable at a glance (and afterwards, from the log):
      - a coloured banner: green TRACKING, orange LOST/SEARCHING, yellow CONFIRMING or
        RISKY (faces overlap), red SUSPECT (ID switch), grey IDLE
      - every face: its track ID and its score against the target gallery
      - one CSV row per frame (state, verdict, target score, best other face, event):
        the crossing clip happens in ~1 s, so you read it frame by frame here
      - which events deserve a saved picture (LOST, RE-LOCKED, SUSPECT) and their file names
    Pure functions: nothing here reads the camera, runs a model or edits its inputs.

INPUTS
    frame (BGR image), FaceLabel per face, one FrameRecord per frame, display scale

OUTPUTS
    draw_overlay(...) -> NEW image ; to_row(...) -> CSV cells ; snapshot_name(...) -> file name

WHAT TO CHECK IF IT BREAKS
    - Boxes in the wrong place on a tall video: the scale (boxes are scaled, then drawn).
    - Banner never red: the pipeline must pass verdict "SUSPECT" on the frame it happened.
    - Empty score labels: the face had no landmarks, or the gallery is empty (nothing to compare).
"""

import re
from dataclasses import dataclass, replace

import cv2
import numpy as np

import proposer  # module 2: Detection
from state import Mode  # module 7

GREEN = (0, 255, 0)  # BGR. Green = the target / TRACKING.
ORANGE = (0, 140, 255)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
GREY = (160, 160, 160)
OTHER_COLOR = (255, 180, 0)  # light blue: faces that are not the target
BLACK = (0, 0, 0)

STATE_COLORS = {Mode.IDLE: GREY, Mode.TRACKING: GREEN, Mode.LOST: ORANGE,
                Mode.SEARCHING: ORANGE, Mode.CONFIRMING: YELLOW}
SNAPSHOT_EVENTS = ("LOST", "RE-LOCKED", "SUSPECT")
BANNER_HEIGHT = 52
FONT = cv2.FONT_HERSHEY_SIMPLEX

CSV_HEADER = ("frame", "seconds", "mode", "target_id", "verdict", "target_score",
              "best_other_id", "best_other_score", "gallery", "negatives", "event")


@dataclass(frozen=True)
class FaceLabel:
    """One face to draw: who, where, and how it scores against the target gallery."""

    track_id: int
    det: proposer.Detection
    score: float | None  # None = not scored this frame (no landmarks / empty gallery)
    is_target: bool


@dataclass(frozen=True)
class FrameRecord:
    """Everything worth knowing about one frame: drawn in the banner, written to the CSV."""

    frame_idx: int
    seconds: float
    mode: Mode
    target_id: int | None
    verdict: str              # OK / RISKY / SUSPECT / UNVERIFIED (gallery empty) / -
    target_score: float | None
    best_other_id: int | None
    best_other_score: float | None
    gallery: int
    negatives: int
    event: str                # "" most frames; LOST / RE-LOCKED / SUSPECT ... when it happens


# ---- colours ---------------------------------------------------------------------------

def banner_color(rec: FrameRecord) -> tuple[int, int, int]:
    """The verdict wins over the state: a swap or a crossing must be impossible to miss."""
    if rec.verdict.startswith("SUSPECT"):
        return RED
    if rec.verdict == "RISKY":
        return YELLOW
    return STATE_COLORS[rec.mode]


# ---- drawing (always on a NEW image) ------------------------------------------------------

def fit_scale(frame: np.ndarray, max_height: int) -> float:
    """Shrink factor so a tall (phone) video fits on the screen; never enlarge."""
    return min(1.0, max_height / frame.shape[0])


def scale_box(det: proposer.Detection, scale: float) -> proposer.Detection:
    return replace(det, x1=det.x1 * scale, y1=det.y1 * scale,
                   x2=det.x2 * scale, y2=det.y2 * scale)


def draw_face(image: np.ndarray, label: FaceLabel, scale: float) -> None:
    box = scale_box(label.det, scale)
    color = GREEN if label.is_target else OTHER_COLOR
    thickness = 3 if label.is_target else 2
    p1, p2 = (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2))
    cv2.rectangle(image, p1, p2, color, thickness)
    text = str(label.track_id) if label.score is None else f"{label.track_id}: {label.score:.2f}"
    cv2.putText(image, text, (p1[0], max(p1[1] - 6, BANNER_HEIGHT + 14)),
                FONT, 0.5, color, 2)


def banner_lines(rec: FrameRecord) -> tuple[str, str]:
    score = "-" if rec.target_score is None else f"{rec.target_score:.2f}"
    top = (f"{rec.mode.value}  target {rec.target_id}  verdict {rec.verdict}  "
           f"score {score}")
    bottom = (f"gallery {rec.gallery}  neg {rec.negatives}  frame {rec.frame_idx}  "
              f"{rec.seconds:.1f}s  {rec.event}")
    return top, bottom


def draw_overlay(frame: np.ndarray, labels: list[FaceLabel], rec: FrameRecord,
                 scale: float) -> np.ndarray:
    """Shrink first, then draw, so text stays readable on a shrunk tall video."""
    image = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame.copy()
    for label in sorted(labels, key=lambda lb: lb.is_target):  # target drawn last, on top
        draw_face(image, label, scale)
    top, bottom = banner_lines(rec)
    cv2.rectangle(image, (0, 0), (image.shape[1], BANNER_HEIGHT), banner_color(rec), -1)
    cv2.putText(image, top, (8, 20), FONT, 0.55, BLACK, 2)
    cv2.putText(image, bottom, (8, 43), FONT, 0.5, BLACK, 1)
    return image


# ---- CSV log ------------------------------------------------------------------------------

def cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def to_row(rec: FrameRecord) -> list[str]:
    """One CSV row, same order as CSV_HEADER. Missing values are empty cells."""
    return [str(rec.frame_idx), f"{rec.seconds:.2f}", rec.mode.value, cell(rec.target_id),
            rec.verdict, cell(rec.target_score), cell(rec.best_other_id),
            cell(rec.best_other_score), str(rec.gallery), str(rec.negatives), rec.event]


# ---- snapshots ----------------------------------------------------------------------------

def should_snapshot(event: str) -> bool:
    return any(event.startswith(name) for name in SNAPSHOT_EVENTS)


def snapshot_name(frame_idx: int, event: str) -> str:
    """e.g. frame000379_SUSPECT_rival_ID_2.jpg: sorts by time, safe on every disk."""
    safe = re.sub(r"[^A-Za-z0-9-]+", "_", event).strip("_")
    return f"frame{frame_idx:06d}_{safe}.jpg"
