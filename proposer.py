"""proposer.py - Module 2: the detector ("proposer"): faces (OpenCV YuNet) or
people (YOLO), chosen by `proposer:` in config.yaml.

WHAT IT DOES
    Looks at ONE frame and proposes boxes around faces or people. It does not know who
    anyone is and it has no memory between frames (that comes in module 3).
    Run it directly to see boxes drawn live on the webcam or a video file.

INPUTS
    config.yaml  -> detector (weights file), device, det_conf, det_classes, source
    a frame      -> NumPy array, shape (height, width, 3), BGR

OUTPUTS
    detect(frame) returns a list of Detection(x1, y1, x2, y2, conf, cls_id):
        x1, y1 = top-left corner, x2, y2 = bottom-right corner, in pixels
        (this is the "xyxy" box format), conf = confidence 0..1.

WHAT TO CHECK IF IT BREAKS
    - Download error on first run: Ultralytics fetches the weights file from the
      internet once. Check your connection, or put the .pt file in this folder.
    - No boxes at all: det_conf too high, or det_classes does not include 0 (person).
    - Boxes in the wrong place: print one Detection and the frame shape. The box
      must be xyxy and in the same pixel size as the frame you drew on.
    - Very low FPS: check `device` in config.yaml (mps/cuda, not cpu).
    - Error mentioning MPS: set device: cpu in config.yaml to confirm the model
      itself works, then debug the device.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

import capture  # module 1: reuse the video loop helpers

CONFIG_PATH = Path("config.yaml")
BOX_COLOR = (0, 255, 255)  # yellow in BGR: green is reserved for the chosen target
BOX_THICKNESS = 2


@dataclass(frozen=True)
class Detection:
    """One proposed box. Frozen = cannot be changed after creation."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int
    # YuNet only: 10 numbers = 5 (x, y) points in ORIGINAL frame pixels, in this order:
    # right eye, left eye, nose tip, right mouth corner, left mouth corner.
    # None for YOLO boxes (they have no landmarks). The embedder (module 5) needs them.
    landmarks: tuple[float, ...] | None = None


class YoloProposer:
    """Wraps a YOLO model behind one method: detect(frame) -> list[Detection]."""

    def __init__(self, weights: str, device: str, conf: float, classes: list[int]):
        self._model = YOLO(weights)
        self._device = device
        self._conf = conf
        self._classes = classes

    def detect(self, frame: np.ndarray) -> list[Detection]:
        # verbose=False stops Ultralytics printing a line for every frame.
        results = self._model.predict(
            frame,
            device=self._device,
            conf=self._conf,
            classes=self._classes,
            verbose=False,
        )
        boxes = results[0].boxes  # all boxes found in this one frame
        return [
            Detection(x1, y1, x2, y2, conf, int(cls_id))
            for (x1, y1, x2, y2), conf, cls_id in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
            )
        ]


class FaceProposer:
    """Face detector (OpenCV's YuNet) with the same detect(frame) interface.

    YuNet returns one row per face: x, y, width, height, then 10 numbers for 5
    landmarks (eyes, nose, mouth corners), then a score. We turn the box into
    xyxy so the rest of the project treats faces exactly like person boxes.
    """

    FACE_CLASS_ID = 0
    SCORE_INDEX = 14  # last of the 15 numbers in each row

    def __init__(self, model_path: str, conf: float, det_width: int):
        self._det_width = det_width
        self._size = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            model_path, "", self._size, score_threshold=conf
        )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        # Detection cost grows with pixel count, so shrink the frame first.
        # Boxes are divided by `scale` at the end to fit the ORIGINAL frame.
        scale = min(1.0, self._det_width / width)
        small = cv2.resize(frame, (int(width * scale), int(height * scale)))

        # YuNet must be told the input size; only do it when the size changes.
        small_size = (small.shape[1], small.shape[0])
        if small_size != self._size:
            self._size = small_size
            self._detector.setInputSize(self._size)

        _, faces = self._detector.detect(small)
        if faces is None:  # OpenCV returns None, not an empty list, for "no faces"
            return []
        return [
            Detection(
                row[0] / scale, row[1] / scale,
                (row[0] + row[2]) / scale, (row[1] + row[3]) / scale,
                float(row[self.SCORE_INDEX]), self.FACE_CLASS_ID,
                # row[4:14] are the 5 landmarks; divide by `scale` like the box.
                tuple(v / scale for v in row[4:14]),
            )
            for row in faces.tolist()
        ]


class Proposer(Protocol):
    """Anything with detect(frame) can be a proposer. This is what makes them swappable."""

    def detect(self, frame: np.ndarray) -> list[Detection]: ...


def load_config() -> dict:
    with CONFIG_PATH.open() as f:
        return yaml.safe_load(f)


def build_proposer(config: dict) -> Proposer:
    """Choose the proposer from config.yaml (`proposer: face` or `person`)."""
    kind = config["proposer"]
    if kind == "face":
        return FaceProposer(
            config["face_model"], config["face_conf"], config["face_det_width"]
        )
    if kind == "person":
        return YoloProposer(
            weights=config["detector"],
            device=config["device"],
            conf=config["det_conf"],
            classes=config["det_classes"],
        )
    raise ValueError(f"Unknown proposer {kind!r}: use 'face' or 'person'.")


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    """Draw each box with its confidence score (changes the frame in place)."""
    for d in detections:
        top_left = (int(d.x1), int(d.y1))
        bottom_right = (int(d.x2), int(d.y2))
        cv2.rectangle(frame, top_left, bottom_right, BOX_COLOR, BOX_THICKNESS)
        cv2.putText(
            frame, f"{d.conf:.2f}", (top_left[0], max(top_left[1] - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, BOX_COLOR, 2,
        )


def run(source: capture.Source, config: dict) -> None:
    proposer = build_proposer(config)
    cap = capture.open_capture(source)
    delay_ms = capture.playback_delay_ms(cap, isinstance(source, str))
    fps = 0.0
    last_time = time.perf_counter()  # same clock that capture.update_fps uses

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No more frames - stopping.")
                break

            detections = proposer.detect(frame)

            fps, last_time = capture.update_fps(fps, last_time)
            display = frame.copy()
            draw_detections(display, detections)
            capture.draw_fps(display, fps)
            cv2.putText(
                display, f"boxes: {len(detections)}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, BOX_COLOR, 2,
            )
            cv2.imshow(capture.WINDOW_NAME, display)

            if cv2.waitKey(delay_ms) & 0xFF == capture.QUIT_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw YOLO person boxes live.")
    parser.add_argument("--source", default=None,
                        help="webcam index or video path (default: config.yaml)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(capture.load_source(args.source), load_config())
