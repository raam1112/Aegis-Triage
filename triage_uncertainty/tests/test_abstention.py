"""Unit tests for abstention policies, monotonicity, and clinical cost-model behaviour.

Run with:
    pytest tests/test_abstention.py -v
"""

from __future__ import annotations

import numpy as np

from src.abstention import (
    CostModelConfig,
    build_abstention_decisions,
    compute_abstention_metrics,
    evaluate_discrete_k_policies,
    sweep_conformal_abstention,
)


def test_discrete_k_rules_boundary_behaviour() -> None:
    """k=0 must refer 100%, k=3 must refer 0%, and k=1 refers sets with >1 label or empty."""
    pred_sets = np.array(
        [
            [True, False, False],   # size 1 (singleton -> auto)
            [True, True, False],    # size 2 (abstain for k=1, auto for k=2)
            [True, True, True],     # size 3 (abstain for k=1,2, auto for k=3)
            [False, False, False],  # empty (abstain for k=1,2; fallback auto for k=3)
        ],
        dtype=bool,
    )
    probs = np.array(
        [
            [0.85, 0.10, 0.05],
            [0.55, 0.40, 0.05],
            [0.35, 0.35, 0.30],
            [0.34, 0.33, 0.33],
        ]
    )
    y_true = np.array([0, 1, 2, 2])

    df_k = evaluate_discrete_k_policies(pred_sets, probs, y_true).set_index("k")
    assert np.isclose(df_k.loc[0, "referral_rate"], 1.0)
    assert np.isclose(df_k.loc[1, "referral_rate"], 0.75)  # only row 0 auto-triaged
    assert np.isclose(df_k.loc[2, "referral_rate"], 0.50)  # rows 0 & 1 auto-triaged
    assert np.isclose(df_k.loc[3, "referral_rate"], 0.0)


def test_cost_model_exact_arithmetic() -> None:
    """Hand-verify expected clinical cost for every outcome category."""
    cfg = CostModelConfig(c_ref=1.0, cost_ratio=20.0, medium_miss_weight=0.35, minor_error_cost=0.50)
    # 5 patients:
    #   0: referred -> cost 1.0
    #   1: auto, correct (y=0, pred=0) -> cost 0.0
    #   2: auto, High -> Low miss (y=2, pred=0) -> cost 20.0
    #   3: auto, High -> Med miss (y=2, pred=1) -> cost 0.35 * 20 = 7.0
    #   4: auto, minor error (y=0, pred=1) -> cost 0.50
    abstain = np.array([True, False, False, False, False])
    y_true = np.array([2, 0, 2, 2, 0])
    y_hat = np.array([0, 0, 0, 1, 1])

    m = compute_abstention_metrics(y_true, abstain, y_hat, cost_cfg=cfg)
    expected_mean_cost = (1.0 + 0.0 + 20.0 + 7.0 + 0.50) / 5.0
    assert np.isclose(m["expected_cost"], expected_mean_cost, atol=1e-12)
    assert np.isclose(m["referral_rate"], 0.20)
    assert np.isclose(m["high_to_low_given_high_rate"], 1.0 / 3.0)
    assert np.isclose(m["high_missed_any_given_high_rate"], 2.0 / 3.0)


def test_singleton_abstention_referral_rate_monotonic_in_alpha() -> None:
    """As conformal alpha increases (looser coverage), referral rate must not increase."""
    rng = np.random.default_rng(42)
    probs = rng.dirichlet([1.5, 1.5, 1.5], size=800)
    y = np.array([rng.choice(3, p=row) for row in probs])
    groups = np.array(["G1"] * 400 + ["G2"] * 400)

    alphas = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.40])
    sweep = sweep_conformal_abstention(
        probs[:400],
        y[:400],
        groups[:400],
        probs[400:],
        y[400:],
        groups[400:],
        alpha_grid=alphas,
        method="pooled_lac",
    )
    ref_rates = sweep["referral_rate"].to_numpy()
    # Non-increasing (allowing tiny floating-point tolerance)
    assert np.all(np.diff(ref_rates) <= 1e-12)


def test_build_abstention_picks_argmax_within_prediction_set() -> None:
    """When k=2 auto-triages a 2-label set, prediction must be chosen from inside C(x)."""
    # Class 0 has highest raw prob (0.50) but is excluded; class 2 (0.30) > class 1 (0.20)
    pred_sets = np.array([[False, True, True]], dtype=bool)
    probs = np.array([[0.50, 0.20, 0.30]])
    abstain, y_hat = build_abstention_decisions(pred_sets, probs, max_auto_set_size=2)
    assert abstain[0] is np.bool_(False)
    assert int(y_hat[0]) == 2
