"""Tests for the pure logic in baseline_eigenfaces.py (synthetic data, no clips)."""

import numpy as np

import baseline_eigenfaces as eig

SIDE = eig.FACE_SIDE * eig.FACE_SIDE


def test_face_to_vector_shape_and_range() -> None:
    crop = np.full((112, 112, 3), 255, dtype=np.uint8)
    vec = eig.face_to_vector(crop)
    assert vec.shape == (SIDE,)
    assert np.allclose(vec, 1.0)


def test_fit_pca_returns_requested_number_of_patterns() -> None:
    rng = np.random.default_rng(0)
    faces = rng.random((30, SIDE)).astype(np.float32)
    mean, patterns = eig.fit_pca(faces, 5)
    assert mean.shape == (SIDE,)
    assert patterns.shape == (5, SIDE)


def test_fit_pca_caps_components_at_training_size() -> None:
    faces = np.random.default_rng(1).random((4, SIDE)).astype(np.float32)
    _, patterns = eig.fit_pca(faces, 50)
    assert patterns.shape[0] == 4


def test_patterns_are_unit_length_and_perpendicular() -> None:
    faces = np.random.default_rng(2).random((20, SIDE)).astype(np.float32)
    _, patterns = eig.fit_pca(faces, 5)
    assert np.allclose(patterns @ patterns.T, np.eye(5), atol=1e-4)


def test_project_returns_unit_vector() -> None:
    rng = np.random.default_rng(3)
    faces = rng.random((20, SIDE)).astype(np.float32)
    mean, patterns = eig.fit_pca(faces, 5)
    vec = eig.project(faces[0], mean, patterns)
    assert np.isclose(np.linalg.norm(vec), 1.0)


def test_same_face_scores_one_with_itself() -> None:
    rng = np.random.default_rng(4)
    faces = rng.random((20, SIDE)).astype(np.float32)
    mean, patterns = eig.fit_pca(faces, 5)
    a = eig.project(faces[0], mean, patterns)
    assert np.isclose(float(a @ a), 1.0)
