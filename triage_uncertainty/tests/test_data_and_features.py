"""Unit tests for data generation, protected-attribute exclusion, and split hygiene.

Run with:
    pytest tests/test_data_and_features.py -v
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import (
    ID_COLUMN,
    MIN_RELIABLE_SUBGROUP_N,
    MODEL_FEATURES,
    N_SAMPLES,
    PROTECTED_ATTRIBUTES,
    RANDOM_SEED,
    SPLIT_RATIOS,
    TARGET_COLUMN,
    assert_no_protected_attributes,
)
from src.data_generation import (
    TriageSplits,
    build_data_audit,
    extract_features_and_target,
    generate_synthetic_triage_data,
    stratified_four_way_split,
    verify_no_split_leakage,
)


def test_protected_attributes_strictly_excluded_from_model_features() -> None:
    """Protected attributes and audit-only columns must never enter model features."""
    assert_no_protected_attributes(MODEL_FEATURES)
    for protected in PROTECTED_ATTRIBUTES:
        assert protected not in MODEL_FEATURES
        with pytest.raises(AssertionError, match="leaked"):
            assert_no_protected_attributes(list(MODEL_FEATURES) + [protected])

    with pytest.raises(AssertionError, match="leaked"):
        assert_no_protected_attributes(list(MODEL_FEATURES) + ["subgroup"])
    with pytest.raises(AssertionError, match="leaked"):
        assert_no_protected_attributes(list(MODEL_FEATURES) + ["latent_risk_true"])


def test_extract_features_and_target_enforces_firewall() -> None:
    """extract_features_and_target must drop all protected attributes and reject leakage."""
    df = generate_synthetic_triage_data(n_samples=1_000, seed=RANDOM_SEED)
    X, y = extract_features_and_target(df)

    assert list(X.columns) == list(MODEL_FEATURES)
    assert len(X) == len(y) == 1_000
    for col in (*PROTECTED_ATTRIBUTES, "subgroup", ID_COLUMN, TARGET_COLUMN, "latent_risk_true"):
        assert col not in X.columns

    with pytest.raises(AssertionError):
        extract_features_and_target(df, feature_columns=(*MODEL_FEATURES, "age_band"))


def test_no_train_val_cal_test_leakage_and_exact_proportions() -> None:
    """Four-way split must be pairwise disjoint and match 50/15/15/20 proportions."""
    df = generate_synthetic_triage_data(n_samples=N_SAMPLES, seed=RANDOM_SEED)
    splits = stratified_four_way_split(df, ratios=SPLIT_RATIOS, seed=RANDOM_SEED)

    # Should pass silently without raising
    verify_no_split_leakage(splits, expected_total=N_SAMPLES)

    assert len(splits.train) == int(N_SAMPLES * 0.50)
    assert len(splits.val) == int(N_SAMPLES * 0.15)
    assert len(splits.cal) == int(N_SAMPLES * 0.15)
    assert len(splits.test) == int(N_SAMPLES * 0.20)

    # Explicitly confirm calibration and test never overlap with train
    train_ids = set(splits.train[ID_COLUMN])
    cal_ids = set(splits.cal[ID_COLUMN])
    test_ids = set(splits.test[ID_COLUMN])
    val_ids = set(splits.val[ID_COLUMN])

    assert train_ids.isdisjoint(cal_ids)
    assert train_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(val_ids)
    assert cal_ids.isdisjoint(test_ids)
    assert cal_ids.isdisjoint(val_ids)
    assert val_ids.isdisjoint(test_ids)


def test_verify_no_split_leakage_catches_injected_overlap() -> None:
    """Leakage detector must fail loudly if even a single patient_id crosses splits."""
    df = generate_synthetic_triage_data(n_samples=2_000, seed=RANDOM_SEED)
    splits = stratified_four_way_split(df, ratios=SPLIT_RATIOS, seed=RANDOM_SEED)

    leaked_cal = pd.concat([splits.cal.iloc[:-1], splits.train.iloc[:1]], ignore_index=True)
    bad_splits = TriageSplits(
        train=splits.train,
        val=splits.val,
        cal=leaked_cal,
        test=splits.test,
    )
    with pytest.raises(AssertionError, match="DATA LEAKAGE DETECTED"):
        verify_no_split_leakage(bad_splits)


def test_deterministic_reproducibility_with_fixed_seed() -> None:
    """Identical seed must reproduce bit-identical synthetic data and splits."""
    df_a = generate_synthetic_triage_data(n_samples=1_500, seed=RANDOM_SEED)
    df_b = generate_synthetic_triage_data(n_samples=1_500, seed=RANDOM_SEED)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_missingness_mechanisms_and_small_subgroup_audit_flag() -> None:
    """MNAR pain_score missingness must exceed low-acuity rate; 65+_female flagged n<200."""
    df = generate_synthetic_triage_data(n_samples=N_SAMPLES, seed=RANDOM_SEED)
    splits = stratified_four_way_split(df, ratios=SPLIT_RATIOS, seed=RANDOM_SEED)
    audit = build_data_audit(df, splits)

    miss_df = audit["missingness"].set_index("feature")
    # MNAR check: high-acuity pain_score missingness must be substantially higher than low-acuity
    assert miss_df.loc["pain_score", "missing_pct_high_acuity"] > (
        miss_df.loc["pain_score", "missing_pct_low_acuity"] + 10.0
    )
    # MCAR check: temperature missingness should be close across low and high acuity
    assert abs(
        miss_df.loc["temperature", "missing_pct_high_acuity"]
        - miss_df.loc["temperature", "missing_pct_low_acuity"]
    ) < 2.5

    # Small subgroup audit check: 65+_female should be flagged as unreliable (n < 200)
    inter_df = audit["subgroups_intersection"].set_index("group")
    assert inter_df.loc["65+_female", "cal_n"] < MIN_RELIABLE_SUBGROUP_N
    assert inter_df.loc["65+_female", "test_n"] < MIN_RELIABLE_SUBGROUP_N
    assert bool(inter_df.loc["65+_female", "flag_cal_or_test_lt_200"]) is True
