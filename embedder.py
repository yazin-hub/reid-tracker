"""embedder.py - Module 5: turn a face into 128 numbers (an "embedding") with SFace.

WHAT IT DOES
    Given a frame and one face Detection, it aligns the face using YuNet's 5 landmarks,
    runs OpenCV's SFace model, and returns a 128-number vector of length 1. Two photos
    of the SAME person should give vectors that point the same way (cosine similarity
    near 1); different people point different ways (lower similarity).
    Run it directly to measure same-person vs different-person scores on two clips.

INPUTS
    config.yaml   -> embed_model (SFace .onnx file), plus the proposer settings
    a frame       -> NumPy array, shape (height, width, 3), BGR
    a Detection   -> must have landmarks (only the face proposer gives them)

OUTPUTS
    SFaceEmbedder.embed(frame, detection) -> NumPy array, shape (128,), length 1
    cosine_similarity(a, b)               -> float, about -1..1 (higher = more alike)
    CLI: prints score statistics and saves the two score lists to a JSON file.

WHAT TO CHECK IF IT BREAKS
    - "Failed to parse ONNX model": the .onnx file is incomplete. It must be exactly
      38,696,353 bytes (`stat -f %z models/face_recognition_sface_2021dec.onnx`).
    - ValueError about landmarks: `proposer:` in config.yaml must be `face`; YOLO boxes
      have no landmarks.
    - Same-person scores are low: save the aligned crop and look at it. If the face is
      rotated or cut off, the landmarks (module 2) are wrong, not the embedder.
    - Different-person scores are high: very small or blurry faces; check box size.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import capture  # module 1: open a video file
import proposer  # module 2: Detection and the face detector

EMBEDDING_SIZE = 128
LANDMARK_COUNT = 10  # 5 points x (x, y)
DEFAULT_SCORES_PATH = Path("calibration/scores_sface.json")
MATCH_THRESHOLD = 0.363  # SFace's documented cosine cut-off; only used to colour --show
SHOW_MATCH_COLOR = (0, 255, 0)  # green (BGR)
SHOW_MISS_COLOR = (0, 165, 255)  # orange (BGR)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Scale a vector to length 1 (returns a new array; the input is untouched).

    Example: [3, 4] has length 5, so it becomes [0.6, 0.8].
    """
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError("Cannot normalise a zero vector.")
    return vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """How much two vectors point the same way: 1 = same, 0 = unrelated, -1 = opposite.

    For two vectors of length 1 this is just the dot product, so we normalise first.
    """
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def score_matrix(embeddings: list[np.ndarray]) -> np.ndarray:
    """All-pairs similarity: entry [i][j] = similarity of face i and face j."""
    stacked = np.stack([l2_normalize(e) for e in embeddings])
    return stacked @ stacked.T


def detection_to_row(det: proposer.Detection) -> np.ndarray:
    """Rebuild the 15-number row that OpenCV's SFace expects: x, y, w, h, 10 landmarks, score."""
    if det.landmarks is None or len(det.landmarks) != LANDMARK_COUNT:
        raise ValueError("Detection has no landmarks: use proposer: face in config.yaml.")
    return np.array(
        [det.x1, det.y1, det.x2 - det.x1, det.y2 - det.y1, *det.landmarks, det.conf],
        dtype=np.float32,
    )


class SFaceEmbedder:
    """Wraps OpenCV's SFace behind one method: embed(frame, detection) -> vector."""

    def __init__(self, model_path: str):
        self._recognizer = cv2.FaceRecognizerSF.create(model_path, "")

    def aligned_crop(self, frame: np.ndarray, det: proposer.Detection) -> np.ndarray:
        """The face rotated/scaled/cropped to 112x112 BGR, so eyes and mouth always
        sit in the same place (the model was trained on faces like that)."""
        return self._recognizer.alignCrop(frame, detection_to_row(det))

    def embed(self, frame: np.ndarray, det: proposer.Detection) -> np.ndarray:
        aligned = self.aligned_crop(frame, det)
        feature = self._recognizer.feature(aligned)  # shape (1, 128)
        return l2_normalize(feature.flatten().astype(np.float32))


def box_area(det: proposer.Detection) -> float:
    return (det.x2 - det.x1) * (det.y2 - det.y1)


def collect_embeddings(
    source: str, every: int, face_proposer: proposer.Proposer, embedder: SFaceEmbedder
) -> list[np.ndarray]:
    """One embedding per sampled frame: the LARGEST face in that frame (if any)."""
    cap = capture.open_capture(source)
    embeddings: list[np.ndarray] = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % every == 0:
                faces = face_proposer.detect(frame)
                if faces:
                    biggest = max(faces, key=box_area)
                    embeddings.append(embedder.embed(frame, biggest))
            index += 1
    finally:
        cap.release()
    return embeddings


def within_scores(embeddings: list[np.ndarray]) -> list[float]:
    """Similarity of every pair inside one clip (each pair once, never a face with itself)."""
    matrix = score_matrix(embeddings)
    rows, cols = np.triu_indices(len(embeddings), k=1)
    return matrix[rows, cols].tolist()


def between_scores(a: list[np.ndarray], b: list[np.ndarray]) -> list[float]:
    """Similarity of every face in clip A against every face in clip B."""
    return [cosine_similarity(x, y) for x in a for y in b]


def describe(name: str, scores: list[float]) -> str:
    values = np.array(scores)
    low, mid, high = np.percentile(values, [5, 50, 95])
    return (f"{name}: n={len(values)} min={values.min():.2f} p5={low:.2f} "
            f"median={mid:.2f} p95={high:.2f} max={values.max():.2f}")


def draw_score(frame: np.ndarray, det: proposer.Detection, label: str, color: tuple) -> None:
    """Box plus a text label above it (changes the frame in place)."""
    top_left = (int(det.x1), int(det.y1))
    cv2.rectangle(frame, top_left, (int(det.x2), int(det.y2)), color, 2)
    cv2.putText(frame, label, (top_left[0], max(top_left[1] - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def show_scores(
    source: str, face_proposer: proposer.Proposer, embedder: SFaceEmbedder
) -> None:
    """Play a clip; every face shows its similarity to the FIRST face seen (the reference).

    Green = at or above MATCH_THRESHOLD, orange = below it. This is a viewing tool only:
    it does not decide anything and the threshold is SFace's documented value, not ours.
    """
    cap = capture.open_capture(source)
    delay_ms = capture.playback_delay_ms(cap, True)
    reference: np.ndarray | None = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No more frames - stopping.")
                break
            display = frame.copy()
            for face in face_proposer.detect(frame):
                vector = embedder.embed(frame, face)
                if reference is None:
                    reference = vector  # first face ever seen = "the target"
                    draw_score(display, face, "reference", SHOW_MATCH_COLOR)
                    continue
                score = cosine_similarity(reference, vector)
                color = SHOW_MATCH_COLOR if score >= MATCH_THRESHOLD else SHOW_MISS_COLOR
                draw_score(display, face, f"{score:.2f}", color)
            cv2.imshow(capture.WINDOW_NAME, display)
            if cv2.waitKey(delay_ms) & 0xFF == capture.QUIT_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure SFace same/different scores.")
    parser.add_argument("--same", help="clip with ONE person (their own faces)")
    parser.add_argument("--other", help="clip with DIFFERENT people")
    parser.add_argument("--show", help="play this clip with live scores vs the first face")
    parser.add_argument("--every", type=int, default=15, help="use every Nth frame")
    parser.add_argument("--out", type=Path, default=DEFAULT_SCORES_PATH)
    args = parser.parse_args()
    if not args.show and not (args.same and args.other):
        parser.error("give --show CLIP, or both --same and --other")
    return args


def main() -> None:
    args = parse_args()
    config = proposer.load_config()
    face_proposer = proposer.build_proposer(config)
    embedder = SFaceEmbedder(config["embed_model"])

    if args.show:
        show_scores(args.show, face_proposer, embedder)
        return

    mine = collect_embeddings(args.same, args.every, face_proposer, embedder)
    others = collect_embeddings(args.other, args.every, face_proposer, embedder)
    if len(mine) < 2 or not others:
        raise SystemExit(f"Too few faces found (same={len(mine)}, other={len(others)}).")

    same = within_scores(mine)
    different = between_scores(mine, others)
    print(describe("same person     ", same))
    print(describe("different people", different))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"same": same, "different": different}))
    print(f"Saved score lists to {args.out}")


if __name__ == "__main__":
    main()
