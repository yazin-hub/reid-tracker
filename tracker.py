"""tracker.py - Module 3: persistent IDs.

WHAT IT DOES
    The proposer (module 2) finds faces in ONE frame and has no memory. The tracker
    adds memory: it matches this frame's boxes to last frame's boxes, so the same
    person keeps the same ID number while visible.
    Run it directly to see ID numbers drawn on boxes, live or on a video file.

HOW IT MATCHES (BoxMOT's ByteTrack, no appearance, only box position)
    1. Predict: a Kalman filter guesses where each known box should be now,
       from its recent movement.
    2. Match: compare predicted boxes with new boxes using IoU (overlap area
       divided by combined area). Best overlaps are paired up.
    3. Unmatched new box -> new ID. Unmatched old track -> kept for `track_buffer`
       frames in case the person comes back, then forgotten for good.
    A lost track's predicted box keeps sliding along its last speed, so after a long
    gap it can be far away and a returning face matches nothing (measured on a real
    clip). Position alone cannot re-find someone: that is what modules 5-7 are for.

INPUTS
    config.yaml  -> track_buffer, track_iou (plus the module 2 settings)
    update(detections, frame) -> detections from proposer.detect(frame)

OUTPUTS
    update() returns a list of Track(x1, y1, x2, y2, track_id, conf): only the
    people matched in THIS frame. Boxes are Kalman-smoothed, so they can differ
    slightly from the raw detection.

WHAT TO CHECK IF IT BREAKS
    - ID changes while the person stays visible: they moved far between frames
      (low FPS) so IoU is too small. Lower track_iou, or speed up the loop.
    - ID changes after a short disappearance: track_buffer is shorter than the
      gap (it counts FRAMES, not seconds), or the face came back far from where
      the lost box was predicted (raising track_buffer alone does not fix that).
    - ID numbers skip (for example ID 1 then ID 3): normal. A new track gets its
      number at birth, and a track seen in only one frame is dropped, so its
      number is used up without ever being shown.
    - Two people swap IDs when crossing: expected, IoU cannot tell faces apart.
      This is the problem the verifier (module 7) solves.
    - No boxes at all: the tracker only sees what the proposer gives it.
      Run proposer.py first.
    - A new box shows up one frame late: a new track is reported only after it is
      matched in a second frame in a row. If the face is missed in that second
      frame, the track is dropped and the next sighting gets a new ID.
"""

import argparse
import time
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from boxmot import ByteTrack
from boxmot.trackers.bytetrack.config import ByteTrackConfig

import capture  # module 1: video loop helpers
import proposer  # module 2: detector + Detection + load_config

BOX_THICKNESS = 2
ID_COLORS = [  # BGR. Green is skipped: it is reserved for the chosen target (module 4)
    (0, 255, 255), (255, 128, 0), (255, 0, 255), (0, 128, 255),
    (255, 255, 0), (180, 105, 255),
]


@dataclass(frozen=True)
class Track:
    """One box that carries an ID. Frozen = cannot be changed after creation."""

    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int
    conf: float


class Tracker(Protocol):
    """Anything with update(detections, frame) can be a tracker (swappable)."""

    def update(
        self, detections: list[proposer.Detection], frame: np.ndarray
    ) -> list[Track]: ...


class ByteTrackTracker:
    """Wraps BoxMOT's ByteTrack behind update(detections, frame) -> list[Track]."""

    # Column positions in the rows ByteTrack returns: x1, y1, x2, y2, id, conf, cls, index
    ID_COL = 4
    CONF_COL = 5

    def __init__(
        self,
        track_buffer: int,
        iou_threshold: float,
        min_conf: float,
        asso_func: str = "iou",
        centroid_max_distance: float = 0.05,
    ) -> None:
        # max_lost_frames = how many frames a lost track is kept before being forgotten.
        # match_thresh = ByteTrack's matching limit. It is a COST, which is roughly
        # 1 - IoU, so "need at least this much overlap" becomes 1 - iou_threshold.
        # (BoxMOT also scales the cost by detection confidence, so the real overlap
        # needed is slightly stricter than iou_threshold.)
        # track_thresh = ByteTrack's "high confidence" cut. We set it to the face
        # threshold, so every box the proposer lets through counts as high confidence.
        # Note: BoxMOT's own `iou_threshold` option is NOT used by ByteTrack (we
        # tested: changing it changes nothing), so we do not pass it.
        # asso_func: "iou" (default, faces) matches boxes by overlap. "centroid"
        # (drones) matches by centre distance, up to centroid_max_distance x the image
        # diagonal: tiny drones often do not overlap their own last box (D6.5 fix 2).
        settings = ByteTrackConfig(
            max_lost_frames=track_buffer,
            match_thresh=1.0 - iou_threshold,
            track_thresh=min_conf,
            asso_func=asso_func,
            centroid_max_distance=centroid_max_distance,
        )
        self._tracker = ByteTrack(settings)

    def update(
        self, detections: list[proposer.Detection], frame: np.ndarray
    ) -> list[Track]:
        # ByteTrack wants one row per box: x1, y1, x2, y2, conf, class.
        # With no detections we still call update(), so lost tracks get older.
        rows = np.array(
            [[d.x1, d.y1, d.x2, d.y2, d.conf, d.cls_id] for d in detections],
            dtype=float,
        ).reshape(-1, 6)
        tracked = self._tracker.update(rows, frame)
        return [
            Track(
                float(r[0]), float(r[1]), float(r[2]), float(r[3]),
                int(r[self.ID_COL]), float(r[self.CONF_COL]),
            )
            for r in tracked
        ]


def build_tracker(config: dict) -> Tracker:
    """Build the tracker from config.yaml. The confidence cut follows the proposer."""
    min_conf = config["face_conf"] if config["proposer"] == "face" else config["det_conf"]
    return ByteTrackTracker(config["track_buffer"], config["track_iou"], min_conf)


def color_for(track_id: int) -> tuple[int, int, int]:
    """Same ID -> same color, so a changing color on screen means a changing ID."""
    return ID_COLORS[track_id % len(ID_COLORS)]


def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> None:
    """Draw each box with its ID (changes the frame in place)."""
    for t in tracks:
        color = color_for(t.track_id)
        top_left = (int(t.x1), int(t.y1))
        bottom_right = (int(t.x2), int(t.y2))
        cv2.rectangle(frame, top_left, bottom_right, color, BOX_THICKNESS)
        cv2.putText(
            frame, f"ID {t.track_id}", (top_left[0], max(top_left[1] - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2,
        )


def report_id_changes(
    tracks: list[Track], previous_ids: set[int], frame_idx: int
) -> set[int]:
    """Print when an ID appears or disappears, so ID swaps are visible in the terminal."""
    current_ids = {t.track_id for t in tracks}
    for new_id in sorted(current_ids - previous_ids):
        print(f"frame {frame_idx}: ID {new_id} appeared")
    for gone_id in sorted(previous_ids - current_ids):
        print(f"frame {frame_idx}: ID {gone_id} not seen")
    return current_ids


def run(source: capture.Source, config: dict) -> None:
    detector = proposer.build_proposer(config)
    tracker = build_tracker(config)
    cap = capture.open_capture(source)
    delay_ms = capture.playback_delay_ms(cap, isinstance(source, str))
    fps = 0.0
    last_time = time.perf_counter()
    previous_ids: set[int] = set()
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                # A file ends normally; a webcam that fails to read is a real problem.
                if isinstance(source, str):
                    print("No more frames - stopping.")
                else:
                    print("Camera read failed - is another app using it?")
                break

            detections = detector.detect(frame)
            tracks = tracker.update(detections, frame)
            previous_ids = report_id_changes(tracks, previous_ids, frame_idx)
            frame_idx += 1

            fps, last_time = capture.update_fps(fps, last_time)
            display = frame.copy()
            draw_tracks(display, tracks)
            capture.draw_fps(display, fps)
            cv2.putText(
                display, f"detections: {len(detections)}  tracks: {len(tracks)}",
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
            )
            cv2.imshow(capture.WINDOW_NAME, display)

            if cv2.waitKey(delay_ms) & 0xFF == capture.QUIT_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw boxes with persistent IDs.")
    parser.add_argument("--source", default=None,
                        help="webcam index or video path (default: config.yaml)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(capture.load_source(args.source), proposer.load_config())
