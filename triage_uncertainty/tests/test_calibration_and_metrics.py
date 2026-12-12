"""Unit tests for Brier score, 15-bin ECE, Wilson CI, and post-hoc calibrators.

Run with:
    pytest tests/test_calibration_and_metrics.py -v
"""

from __future__ import annotations

import numpy as np

from src.metrics import multiclass_brier_score, ovr_ece, top_label_ece, wilson_ci
from src.models_and_calibration import OvRIsotonicCalibrator, TemperatureScaler


def test_multiclass_brier_score_known_values() -> None:
    """Perfect predictions yield BS=0; uniform 3-class predictions yield BS=2/3."""
    y = np.array([0, 1, 2, 0])
    p_perfect = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ]
    )
    p_uniform = np.full((4, 3), 1.0 / 3.0)

    assert np.isclose(multiclass_brier_score(y, p_perfect), 0.0, atol=1e-12)
    assert np.isclose(multiclass_brier_score(y, p_uniform), 2.0 / 3.0, atol=1e-12)


def test_ece_zero_for_perfectly_calibrated_probabilities() -> None:
    """When empirical accuracy matches confidence in every bin, ECE must be 0."""
    # 10 samples predicted at 0.80 for class 0 -> 8 are truly class 0
    y = np.array([0] * 8 + [1] * 2)
    p = np.tile(np.array([0.80, 0.20, 0.0]), (10, 1))
    assert np.isclose(top_label_ece(y, p, n_bins=15).ece, 0.0, atol=1e-12)
    assert np.isclose(ovr_ece(y, p, class_idx=0, n_bins=15).ece, 0.0, atol=1e-12)


def test_temperature_scaling_preserves_argmax_and_reduces_overconfidence() -> None:
    """Temperature scaling must preserve class ordering and learn T > 1 on sharp logits."""
    rng = np.random.default_rng(42)
    # Create deliberately overconfident probabilities (sharp softmax of noisy logits)
    logits = rng.normal(0.0, 2.5, size=(600, 3))
    true_probs = np.exp(logits / 2.2) / np.exp(logits / 2.2).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in true_probs])

    overconf_probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    ts = TemperatureScaler().fit(overconf_probs, y)
    p_cal = ts.transform(overconf_probs)

    assert ts.temperature_ > 1.2
    assert np.allclose(p_cal.sum(axis=1), 1.0, atol=1e-9)
    assert np.array_equal(np.argmax(overconf_probs, axis=1), np.argmax(p_cal, axis=1))


def test_ovr_isotonic_calibrator_outputs_valid_simplex() -> None:
    """Renormalised OvR isotonic outputs must be finite, non-negative, and sum to 1."""
    rng = np.random.default_rng(42)
    raw = rng.dirichlet(alpha=[1.5, 1.5, 1.5], size=400)
    y = rng.integers(0, 3, size=400)

    iso = OvRIsotonicCalibrator().fit(raw[:250], y[:250])
    p_cal = iso.transform(raw[250:])

    assert p_cal.shape == (150, 3)
    assert np.all(p_cal >= 0.0) and np.all(p_cal <= 1.0)
    assert np.allclose(p_cal.sum(axis=1), 1.0, atol=1e-9)


def test_wilson_ci_bounds_remain_in_unit_interval() -> None:
    """Wilson score interval stays inside [0, 1] even at extreme proportions and small n."""
    for s, n in [(0, 25), (25, 25), (34, 38), (900, 1000)]:
        p_hat, lo, hi = wilson_ci(s, n)
        assert 0.0 <= lo <= p_hat <= hi <= 1.0
