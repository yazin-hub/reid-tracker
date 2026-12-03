"""baseline_eigenfaces.py - Module 5 experiment: a face "embedder" built from scratch.

WHAT IT DOES
    Eigenfaces (PCA), the classic pre-deep-learning face method, in plain NumPy.
    1. Shrink each aligned face to 32x32 grey pixels (1024 numbers).
    2. Learn from TRAINING faces the few main "patterns" (directions) in which faces vary.
    3. Describe any face by how much of each pattern it has (a short vector), then
       compare faces with the same cosine similarity as SFace.
    It exists to be MEASURED against SFace on the same clips, not to be used.

INPUTS
    three clips: --train (faces used to learn patterns; never used for scoring),
    --same (one person), --other (different people). Same alignment as SFace.

OUTPUTS
    The same-person / different-people score statistics as embedder.py prints,
    so the two methods can be compared line by line.

WHAT TO CHECK IF IT BREAKS
    - "Too few faces": a clip had no detected faces; lower --every or check the clip.
    - --components larger than (training faces - 1) is capped automatically.
    - Scores near 1.0 for everyone: the mean face dominates; check the mean was
      subtracted before projecting.
"""

import argparse

import cv2
import numpy as np

import capture
import embedder
import proposer

FACE_SIDE = 32  # aligned 112x112 crop is shrunk to 32x32 grey: 1024 numbers


def face_to_vector(aligned_bgr: np.ndarray) -> np.ndarray:
    """112x112 BGR crop -> 1024 grey numbers between 0 and 1."""
    grey = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (FACE_SIDE, FACE_SIDE), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32).flatten() / 255.0


def fit_pca(faces: np.ndarray, components: int) -> tuple[np.ndarray, np.ndarray]:
    """Learn the mean face and the main patterns from rows of training faces.

    Returns (mean, patterns): patterns has shape (k, 1024), one pattern per row.
    SVD finds the directions along which the training faces differ the most.
    """
    mean = faces.mean(axis=0)
    centered = faces - mean  # remove the "average face" so only differences remain
    _, _, patterns = np.linalg.svd(centered, full_matrices=False)
    k = min(components, patterns.shape[0])
    return mean, patterns[:k]


def project(face: np.ndarray, mean: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """Describe one face as its amounts of each pattern, scaled to length 1."""
    return embedder.l2_normalize(patterns @ (face - mean))


def collect_faces(
    source: str, every: int, face_proposer: proposer.Proposer, sface: embedder.SFaceEmbedder
) -> np.ndarray:
    """One 1024-number vector per sampled frame: the largest face, same alignment as SFace."""
    cap = capture.open_capture(source)
    rows: list[np.ndarray] = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % every == 0:
                faces = face_proposer.detect(frame)
                if faces:
                    biggest = max(faces, key=embedder.box_area)
                    rows.append(face_to_vector(sface.aligned_crop(frame, biggest)))
            index += 1
    finally:
        cap.release()
    return np.stack(rows) if rows else np.empty((0, FACE_SIDE * FACE_SIDE), np.float32)


def score_color(score: float) -> tuple[int, int, int]:
    """Green at/above SFace's documented line, orange below. Used for BOTH methods on
    purpose: Eigenfaces has no calibrated line, so this shows where it would go wrong."""
    return (
        embedder.SHOW_MATCH_COLOR if score >= embedder.MATCH_THRESHOLD
        else embedder.SHOW_MISS_COLOR
    )


def show_live(
    source: capture.Source, face_proposer: proposer.Proposer,
    sface: embedder.SFaceEmbedder, mean: np.ndarray, patterns: np.ndarray,
) -> None:
    """Play a clip or the webcam; each face shows its Eigenfaces (E) and SFace (S) score
    against the FIRST face seen (the reference). Press q to quit."""
    cap = capture.open_capture(source)
    delay_ms = capture.playback_delay_ms(cap, isinstance(source, str))
    reference: tuple[np.ndarray, np.ndarray] | None = None  # (eigen vector, sface vector)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No more frames - stopping.")
                break
            display = frame.copy()
            for face in face_proposer.detect(frame):
                eigen = project(face_to_vector(sface.aligned_crop(frame, face)), mean, patterns)
                deep = sface.embed(frame, face)
                if reference is None:
                    reference = (eigen, deep)
                    embedder.draw_score(display, face, "reference", embedder.SHOW_MATCH_COLOR)
                    continue
                e_score = embedder.cosine_similarity(reference[0], eigen)
                s_score = embedder.cosine_similarity(reference[1], deep)
                embedder.draw_score(display, face, f"S {s_score:.2f}", score_color(s_score))
                cv2.putText(display, f"E {e_score:.2f}", (int(face.x1), int(face.y2) + 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, score_color(e_score), 2)
            cv2.imshow(capture.WINDOW_NAME, display)
            if cv2.waitKey(delay_ms) & 0xFF == capture.QUIT_KEY:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eigenfaces baseline vs SFace scores.")
    parser.add_argument("--train", required=True, help="clip used only to learn the patterns")
    parser.add_argument("--same", help="clip with ONE person")
    parser.add_argument("--other", help="clip with DIFFERENT people")
    parser.add_argument("--show", help="play a clip path or 0 (webcam) with live E and S scores")
    parser.add_argument("--every", type=int, default=15, help="use every Nth frame")
    parser.add_argument("--train-every", type=int, default=3, help="denser sampling for training")
    parser.add_argument("--components", type=int, default=20, help="how many patterns to keep")
    args = parser.parse_args()
    if not args.show and not (args.same and args.other):
        parser.error("give --show SOURCE, or both --same and --other")
    return args


def main() -> None:
    args = parse_args()
    config = proposer.load_config()
    face_proposer = proposer.build_proposer(config)
    sface = embedder.SFaceEmbedder(config["embed_model"])

    train = collect_faces(args.train, args.train_every, face_proposer, sface)
    if len(train) < 10:
        raise SystemExit(f"Too few training faces ({len(train)}).")
    mean, patterns = fit_pca(train, args.components)
    print(f"trained on {len(train)} faces, kept {len(patterns)} patterns")

    if args.show:
        show_live(capture.load_source(args.show), face_proposer, sface, mean, patterns)
        return

    mine = collect_faces(args.same, args.every, face_proposer, sface)
    others = collect_faces(args.other, args.every, face_proposer, sface)
    if len(mine) < 2 or len(others) < 1:
        raise SystemExit(f"Too few faces (same={len(mine)}, other={len(others)}).")
    mine_vecs = [project(f, mean, patterns) for f in mine]
    other_vecs = [project(f, mean, patterns) for f in others]

    print(embedder.describe("EIGENFACES same     ", embedder.within_scores(mine_vecs)))
    print(embedder.describe("EIGENFACES different", embedder.between_scores(mine_vecs, other_vecs)))


if __name__ == "__main__":
    main()
