"""Tests for drone_leakage.py: how much of a trained score comes from leaked twins."""

import pytest

from drone_leakage import leakage_effect, rate


def test_rate_handles_empty_group():
    assert rate((3, 4)) == 0.75
    assert rate((0, 0)) is None


def test_leakage_effect_is_trained_gap_minus_baseline_gap():
    # baseline (untrained, cannot have memorised train): full 40%, clean 50% -> gap -10 (difficulty)
    # trained: full 90%, clean 80% -> gap +10. Extra +20 points on full val = leakage effect.
    base = {"full": {"large": (40, 100)}, "clean": {"large": (5, 10)}}
    trained = {"full": {"large": (90, 100)}, "clean": {"large": (8, 10)}}
    out = leakage_effect(base, trained)
    assert out["large"]["baseline_gap"] == pytest.approx(-0.10)
    assert out["large"]["trained_gap"] == pytest.approx(0.10)
    assert out["large"]["leakage_effect"] == pytest.approx(0.20)


def test_leakage_effect_none_when_a_group_is_empty():
    base = {"full": {"small": (1, 2)}, "clean": {"small": (0, 0)}}
    trained = {"full": {"small": (2, 2)}, "clean": {"small": (0, 0)}}
    assert leakage_effect(base, trained)["small"]["leakage_effect"] is None
