"""Tests for the pure logic in embedder.py (no model file or camera needed)."""

import numpy as np
import pytest

import embedder
import proposer


def make_detection(landmarks: tuple[float, ...] | None) -> proposer.Detection:
    return proposer.Detection(10, 20, 110, 140, 0.9, 0, landmarks)


def test_l2_normalize_gives_length_one() -> None:
    result = embedder.l2_normalize(np.array([3.0, 4.0]))
    assert np.allclose(result, [0.6, 0.8])
    assert np.isclose(np.linalg.norm(result), 1.0)


def test_l2_normalize_does_not_change_input() -> None:
    original = np.array([3.0, 4.0])
    embedder.l2_normalize(original)
    assert original.tolist() == [3.0, 4.0]


def test_l2_normalize_rejects_zero_vector() -> None:
    with pytest.raises(ValueError):
        embedder.l2_normalize(np.zeros(4))


def test_cosine_same_direction_is_one_even_if_longer() -> None:
    a = np.array([1.0, 2.0, 3.0])
    assert np.isclose(embedder.cosine_similarity(a, a * 10), 1.0)


def test_cosine_perpendicular_is_zero_and_opposite_is_minus_one() -> None:
    assert np.isclose(embedder.cosine_similarity(np.array([1.0, 0]), np.array([0, 1.0])), 0.0)
    assert np.isclose(embedder.cosine_similarity(np.array([1.0, 0]), np.array([-1.0, 0])), -1.0)


def test_score_matrix_diagonal_is_one_and_symmetric() -> None:
    faces = [np.array([1.0, 0, 0]), np.array([1.0, 1, 0]), np.array([0, 0, 1.0])]
    matrix = embedder.score_matrix(faces)
    assert np.allclose(np.diag(matrix), 1.0)
    assert np.allclose(matrix, matrix.T)


def test_within_scores_counts_each_pair_once() -> None:
    faces = [np.array([1.0, 0]), np.array([1.0, 0.1]), np.array([0.9, 0.2])]
    assert len(embedder.within_scores(faces)) == 3  # 3 faces -> 3 pairs


def test_between_scores_compares_every_a_with_every_b() -> None:
    a = [np.array([1.0, 0]), np.array([0, 1.0])]
    b = [np.array([1.0, 0]), np.array([0, 1.0]), np.array([1.0, 1.0])]
    assert len(embedder.between_scores(a, b)) == 6


def test_detection_to_row_layout() -> None:
    landmarks = tuple(float(i) for i in range(10))
    row = embedder.detection_to_row(make_detection(landmarks))
    assert row.shape == (15,)
    assert row[:4].tolist() == [10, 20, 100, 120]  # x, y, width, height
    assert row[4:14].tolist() == list(landmarks)
    assert np.isclose(row[14], 0.9)


def test_detection_to_row_without_landmarks_raises() -> None:
    with pytest.raises(ValueError, match="landmarks"):
        embedder.detection_to_row(make_detection(None))
