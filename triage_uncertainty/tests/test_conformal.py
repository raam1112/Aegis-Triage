"""Unit tests for manual split conformal quantile formula, LAC/APS, and Mondrian conformal.

Run with:
    pytest tests/test_conformal.py -v
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.conformal import (
    MondrianConformalClassifier,
    SplitConformalClassifier,
    analytical_conformal_coverage_stats,
    compute_aps_score_matrix,
    compute_lac_score_matrix,
    finite_sample_conformal_quantile,
)


def test_finite_sample_conformal_quantile_exact_order_statistics() -> None:
    """Verify exact ceil((n+1)(1-alpha))-th order statistic across boundary cases."""
    scores_10 = np.arange(1, 11, dtype=float)  # [1, 2, ..., 10]
    # n=10, alpha=0.10 -> ceil(11 * 0.90) = ceil(9.9) = 10 -> 10th smallest = 10.0
    assert finite_sample_conformal_quantile(scores_10, alpha=0.10) == 10.0

    scores_9 = np.arange(1, 10, dtype=float)  # [1, ..., 9]
    # n=9, alpha=0.10 -> ceil(10 * 0.90) = 9 -> 9th smallest = 9.0
    assert finite_sample_conformal_quantile(scores_9, alpha=0.10) == 9.0

    scores_19 = np.arange(1, 20, dtype=float)  # [1, ..., 19]
    # n=19, alpha=0.10 -> ceil(20 * 0.90) = 18 -> 18th smallest = 18.0
    # (Note: np.quantile(method="higher") would mistakenly return 19.0 here!)
    assert finite_sample_conformal_quantile(scores_19, alpha=0.10) == 18.0

    scores_99 = np.arange(1, 100, dtype=float)
    # n=99, alpha=0.10 -> ceil(100 * 0.90) = 90 -> 90th smallest = 90.0
    assert finite_sample_conformal_quantile(scores_99, alpha=0.10) == 90.0


def test_finite_sample_conformal_quantile_ieee754_and_small_n_infinity() -> None:
    """Guard against IEEE-754 ceil jumps and return +inf when k > n."""
    # Floating-point trap: 10 * (1 - 0.3) in binary float is 7.000000000000001
    scores_9 = np.arange(1, 10, dtype=float)
    assert finite_sample_conformal_quantile(scores_9, alpha=0.30) == 7.0

    # Small calibration sample: n=5, alpha=0.10 -> ceil(6 * 0.90) = 6 > 5 => +inf
    scores_5 = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert math.isinf(finite_sample_conformal_quantile(scores_5, alpha=0.10))


def test_conformal_empirical_coverage_matches_theory_on_exchangeable_draws() -> None:
    """Monte Carlo verification: average marginal coverage sits in [1-alpha, 1-alpha+1/(n+1)]."""
    rng = np.random.default_rng(42)
    alpha = 0.10
    n_cal = 100
    n_test = 200
    coverages = []

    for _ in range(150):
        # Exchangeable probability vectors and labels drawn from the same distribution
        probs = rng.dirichlet([2.0, 2.0, 2.0], size=n_cal + n_test)
        y = np.array([rng.choice(3, p=row) for row in probs])

        cp = SplitConformalClassifier(alpha=alpha, score_type="lac").fit(probs[:n_cal], y[:n_cal])
        sets = cp.predict_sets(probs[n_cal:])
        coverages.append(float(np.mean(sets[np.arange(n_test), y[n_cal:]])))

    mean_cov = float(np.mean(coverages))
    # Theoretical finite-sample bounds: [0.90, 0.90 + 1/101 ≈ 0.9099]
    assert 0.895 <= mean_cov <= 0.920


def test_deterministic_aps_sets_are_never_empty_and_nested_in_alpha() -> None:
    """Deterministic APS guarantees |C(x)| >= 1 and nesting C(alpha_small) >= C(alpha_large)."""
    rng = np.random.default_rng(42)
    probs = rng.dirichlet([1.2, 1.2, 1.2], size=600)
    y = np.array([rng.choice(3, p=row) for row in probs])

    aps_05 = SplitConformalClassifier(alpha=0.05, score_type="aps").fit(probs[:300], y[:300])
    aps_20 = SplitConformalClassifier(alpha=0.20, score_type="aps").fit(probs[:300], y[:300])

    sets_05 = aps_05.predict_sets(probs[300:])
    sets_20 = aps_20.predict_sets(probs[300:])

    # Non-emptiness
    assert np.all(sets_05.sum(axis=1) >= 1)
    assert np.all(sets_20.sum(axis=1) >= 1)
    # Nesting property: stricter alpha (0.05) must always be a superset of looser alpha (0.20)
    assert np.all(sets_05 >= sets_20)


def test_lac_and_aps_score_matrices_exact_values() -> None:
    """Hand-checked score values for LAC and deterministic APS on a single row."""
    p = np.array([[0.70, 0.20, 0.10]])
    lac = compute_lac_score_matrix(p)
    assert np.allclose(lac, [[0.30, 0.80, 0.90]])

    # Ranks: class 0 (rank 1, cum before=0.0), class 1 (rank 2, cum before=0.7), class 2 (rank 3, cum before=0.9)
    aps = compute_aps_score_matrix(p, randomized=False)
    assert np.allclose(aps, [[0.00, 0.70, 0.90]])


def test_mondrian_group_isolation_and_tiny_group_safe_fallback() -> None:
    """Mondrian quantiles must be isolated across groups and default to full sets when n_g < 9."""
    rng = np.random.default_rng(42)
    probs_cal = np.vstack(
        [
            np.tile([0.90, 0.07, 0.03], (30, 1)),  # Group A: easy, low scores
            np.tile([0.40, 0.35, 0.25], (30, 1)),  # Group B: hard, high scores
            np.tile([0.80, 0.10, 0.10], (5, 1)),   # Group C: tiny (n=5 < 9 at alpha=0.10)
        ]
    )
    y_cal = np.array([0] * 30 + [2] * 30 + [0] * 5)
    g_cal = np.array(["A"] * 30 + ["B"] * 30 + ["C"] * 5)

    mond = MondrianConformalClassifier(alpha=0.10, score_type="lac").fit(probs_cal, y_cal, g_cal)

    assert np.isclose(mond.group_quantiles_["A"], 0.10)
    assert np.isclose(mond.group_quantiles_["B"], 0.75)
    assert math.isinf(mond.group_quantiles_["C"])

    # Test prediction sets: Group C and unseen Group D must receive full set of size 3 (abstain safely)
    probs_test = np.array([[0.90, 0.05, 0.05], [0.90, 0.05, 0.05]])
    sets = mond.predict_sets(probs_test, groups=np.array(["C", "UNSEEN_GROUP"]))
    assert np.all(sets.sum(axis=1) == 3)

    # Analytical Beta SD must be larger for smaller n_cal
    sd_small = analytical_conformal_coverage_stats(29, alpha=0.10)["beta_sd_coverage"]
    sd_large = analytical_conformal_coverage_stats(690, alpha=0.10)["beta_sd_coverage"]
    assert sd_small > 3.0 * sd_large
