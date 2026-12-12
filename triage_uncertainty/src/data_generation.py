"""Synthetic emergency-department triage dataset generator, 4-way splitter, and DATA AUDIT.

WHY SYNTHETIC DATA?
Real ED triage datasets such as MIMIC-IV-ED require PhysioNet credentialed access
and institutional data-use agreements. To make this study 100% reproducible on any
CPU-only Python 3.11 environment, we simulate n=20,000 ED encounters from a
transparent, physiologically grounded data-generating process (DGP) with:
  1. Correlated clinical vital signs and arrival mode.
  2. Documented MCAR and MNAR missingness mechanisms.
  3. A latent-risk acuity label (0=low, 1=medium, 2=high) with aleatoric noise.
  4. A deliberately small, clinically atypical subgroup (65+_female, ~0.95% of
     cohort, n<200) exhibiting blunted vital-sign responses and elevated diagnostic
     noise so conditional coverage failures arise realistically.

Every function enforces the protected-attribute firewall (age_band and sex are
strictly excluded from model features X) and zero-leakage split guarantees.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    AGE_BANDS,
    ARRIVAL_MODES,
    ARTIFACTS_DIR,
    CLASS_LABELS,
    ID_COLUMN,
    MIN_RELIABLE_SUBGROUP_N,
    MISSINGNESS_SPECS,
    MODEL_FEATURES,
    N_SAMPLES,
    PROTECTED_ATTRIBUTES,
    RANDOM_SEED,
    SEX_VALUES,
    SPLIT_RATIOS,
    TARGET_COLUMN,
    assert_no_protected_attributes,
    ensure_directories,
    validate_split_ratios,
)

# ---------------------------------------------------------------------------
# Subgroup joint proportions (sum strictly to 1.0)
# ---------------------------------------------------------------------------
# 65+_female is deliberately set to 0.95% (~190 rows out of 20,000) so it falls
# below the n=200 reliability threshold overall AND in every individual split.
# This mirrors real specialty-hospital or ED referral biases where an older
# demographic intersection is under-represented in training & calibration data.
SUBGROUP_PROBS: dict[tuple[str, str], float] = {
    ("18-39", "female"): 0.2300,
    ("18-39", "male"): 0.2300,
    ("40-64", "female"): 0.2250,
    ("40-64", "male"): 0.2250,
    ("65+", "male"): 0.0805,
    ("65+", "female"): 0.0095,
}
assert abs(sum(SUBGROUP_PROBS.values()) - 1.0) < 1e-12, "Subgroup probs must sum to 1."

# Latent risk class boundaries (0=Low, 1=Medium, 2=High)
ACUITY_THRESHOLDS: tuple[float, float] = (0.85, 2.25)


@dataclass(frozen=True)
class TriageSplits:
    """Container holding the four strictly disjoint dataset partitions."""

    train: pd.DataFrame
    val: pd.DataFrame
    cal: pd.DataFrame
    test: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {
            "train": self.train,
            "val": self.val,
            "cal": self.cal,
            "test": self.test,
        }


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax for categorical sampling."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def generate_synthetic_triage_data(
    n_samples: int = N_SAMPLES,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a synthetic ED triage cohort with documented clinical rules and noise.

    Parameters
    ----------
    n_samples : int
        Number of synthetic patient encounters to simulate (default: 20,000).
    seed : int
        Fixed NumPy Generator seed for deterministic reproducibility (default: 42).

    Returns
    -------
    pd.DataFrame
        Full cohort DataFrame containing patient_id, 7 clinical model features
        (with MCAR and MNAR missingness injected), protected auditing attributes
        (age_band, sex, subgroup), latent_risk_true (for missingness auditing),
        and the 3-class acuity target.
    """
    rng = np.random.default_rng(seed)

    # 1. Sample protected demographic intersections (for auditing ONLY).
    subgroup_keys = list(SUBGROUP_PROBS.keys())
    subgroup_weights = np.array(list(SUBGROUP_PROBS.values()), dtype=float)
    chosen_idx = rng.choice(len(subgroup_keys), size=n_samples, p=subgroup_weights)

    age_band = np.array([subgroup_keys[i][0] for i in chosen_idx], dtype=object)
    sex = np.array([subgroup_keys[i][1] for i in chosen_idx], dtype=object)
    subgroup = np.array([f"{a}_{s}" for a, s in zip(age_band, sex)], dtype=object)

    is_senior = age_band == "65+"
    is_senior_female = (age_band == "65+") & (sex == "female")
    is_senior_male = (age_band == "65+") & (sex == "male")

    # 2. Draw underlying physiological derangement from a 3-component clinical mixture
    #    (65% routine, 25% moderate, 10% acute/critical) so vital signs exhibit
    #    realistic cross-feature clinical correlations.
    comp = rng.choice([0, 1, 2], size=n_samples, p=[0.65, 0.25, 0.10])
    comp_means = np.array([0.0, 1.30, 2.75])
    comp_stds = np.array([0.65, 0.70, 0.80])
    s_phys = rng.normal(loc=comp_means[comp], scale=comp_stds[comp])

    # Slightly higher baseline physiological burden in older patients.
    s_phys = s_phys + np.where(is_senior_male, 0.25, 0.0) + np.where(is_senior_female, 0.35, 0.0)
    u = np.maximum(0.0, s_phys)

    # 3. Generate TRUE (pre-missingness) clinical vital signs.
    #    Clinically motivated nuance: 65+_female exhibits blunted tachycardia,
    #    blunted febrile response, and lower reported pain despite genuine
    #    physiological risk (modeling geriatric atypical presentations such as
    #    occult sepsis or silent coronary ischemia on beta-blockers).
    heart_rate = (
        78.0
        + 14.0 * u
        - np.where(is_senior_female, 6.5 * u, 0.0)
        + rng.normal(0.0, 12.0, size=n_samples)
    )
    heart_rate = np.clip(heart_rate, 38.0, 195.0)

    systolic_bp = (
        124.0
        + np.where(is_senior, 10.0, 0.0)
        - 9.5 * u
        + rng.normal(0.0, 16.0, size=n_samples)
    )
    systolic_bp = np.clip(systolic_bp, 60.0, 225.0)

    resp_rate = 15.5 + 3.2 * u + rng.normal(0.0, 2.5, size=n_samples)
    resp_rate = np.clip(resp_rate, 8.0, 44.0)

    spo2 = 98.2 - 2.3 * u + rng.normal(0.0, 1.4, size=n_samples)
    spo2 = np.clip(spo2, 72.0, 100.0)

    temperature = (
        36.9
        + 0.45 * u
        - np.where(is_senior_female, 0.35 * u, 0.0)
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    temperature = np.clip(temperature, 34.5, 41.2)

    pain_raw = (
        2.5
        + 1.75 * u
        - np.where(is_senior_female, 1.0, 0.0)
        + rng.normal(0.0, 2.0, size=n_samples)
    )
    pain_score = np.clip(np.round(pain_raw), 0.0, 10.0)

    # Arrival mode probabilities shift toward ambulance/transfer as severity u rises.
    arrival_logits = np.column_stack(
        [
            np.zeros(n_samples),
            -2.10 + 1.15 * u,
            -3.40 + 1.25 * u,
        ]
    )
    arrival_probs = _softmax_rows(arrival_logits)
    uniform_draws = rng.random(n_samples)
    cdf = np.cumsum(arrival_probs, axis=1)
    arrival_idx = (uniform_draws[:, None] > cdf).sum(axis=1)
    arrival_idx = np.clip(arrival_idx, 0, len(ARRIVAL_MODES) - 1)
    arrival_mode = np.array(ARRIVAL_MODES, dtype=object)[arrival_idx]

    # 4. Compute latent clinical risk score from TRUE vitals (BEFORE missingness).
    #    Labels must depend on true physiology, not on whether a nurse succeeded
    #    in recording pain or pulse oximetry at the triage desk.
    z_vitals = (
        0.030 * np.maximum(heart_rate - 95.0, 0.0)
        + 0.045 * np.maximum(55.0 - heart_rate, 0.0)
        + 0.055 * np.maximum(100.0 - systolic_bp, 0.0)
        + 0.020 * np.maximum(systolic_bp - 175.0, 0.0)
        + 0.140 * np.maximum(resp_rate - 20.0, 0.0)
        + 0.220 * np.maximum(10.0 - resp_rate, 0.0)
        + 0.280 * np.maximum(95.0 - spo2, 0.0)
        + 0.550 * np.maximum(temperature - 38.0, 0.0)
        + 0.700 * np.maximum(35.8 - temperature, 0.0)
        + 0.140 * np.maximum(pain_score - 5.0, 0.0)
        + np.where(arrival_mode == "ambulance", 0.90, 0.0)
        + np.where(arrival_mode == "transfer", 1.20, 0.0)
        # Nonlinear physiological interactions (shock & acute respiratory distress)
        + np.where((heart_rate > 105.0) & (systolic_bp < 100.0), 0.85, 0.0)
        + np.where((spo2 < 93.0) & (resp_rate > 22.0), 0.75, 0.0)
    )

    # Unobserved subgroup-specific acuity shift & diagnostic noise:
    # Because age_band and sex are excluded from X, the classifier cannot observe
    # these subgroup terms directly—creating realistic conditional calibration
    # and coverage gaps in 65+_female while marginal metrics still look healthy.
    subgroup_shift = np.where(
        is_senior_female,
        1.15,
        np.where(is_senior_male, 0.30, 0.0),
    )
    subgroup_noise_sd = np.where(
        is_senior_female,
        1.30,
        np.where(is_senior_male, 0.75, 0.65),
    )

    latent_risk_true = z_vitals + subgroup_shift
    z_noisy = latent_risk_true + rng.normal(0.0, subgroup_noise_sd)

    low_cut, high_cut = ACUITY_THRESHOLDS
    acuity = np.where(z_noisy < low_cut, 0, np.where(z_noisy < high_cut, 1, 2)).astype(int)

    # 5. Inject documented MCAR and MNAR missingness into observed features.
    #    MCAR: independent of latent_risk_true and all physiological variables.
    temp_obs = temperature.copy()
    temp_obs[rng.random(n_samples) < 0.04] = np.nan

    rr_obs = resp_rate.copy()
    rr_obs[rng.random(n_samples) < 0.03] = np.nan

    #    MNAR (pain_score): probability rises sharply with latent_risk_true
    #    (obtunded / critically ill patients cannot self-report numeric pain).
    p_miss_pain = 0.03 + 0.29 / (1.0 + np.exp(-2.2 * (latent_risk_true - 2.4)))
    pain_obs = pain_score.copy()
    pain_obs[rng.random(n_samples) < p_miss_pain] = np.nan

    #    MNAR (spo2): pulse oximetry fails more often during hypotension / shock.
    p_miss_spo2 = np.where(systolic_bp < 95.0, 0.14, 0.01)
    spo2_obs = spo2.copy()
    spo2_obs[rng.random(n_samples) < p_miss_spo2] = np.nan

    # Round observed vitals to clinically realistic recording precision.
    df = pd.DataFrame(
        {
            ID_COLUMN: [f"ED-{i:06d}" for i in range(n_samples)],
            "heart_rate": np.round(heart_rate, 1),
            "systolic_bp": np.round(systolic_bp, 1),
            "resp_rate": np.round(rr_obs, 1),
            "spo2": np.round(spo2_obs, 1),
            "temperature": np.round(temp_obs, 2),
            "pain_score": pain_obs,
            "arrival_mode": arrival_mode,
            "age_band": age_band,
            "sex": sex,
            "subgroup": subgroup,
            "latent_risk_true": np.round(latent_risk_true, 4),
            TARGET_COLUMN: acuity,
        }
    )

    return df


def extract_features_and_target(
    df: pd.DataFrame,
    feature_columns: tuple[str, ...] = MODEL_FEATURES,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Safely extract feature matrix X and label array y with hard firewall check.

    Why this helper exists: every downstream model and calibrator pulls X through
    this single chokepoint so protected attributes (age_band, sex) can never enter
    training or inference by accident.
    """
    assert_no_protected_attributes(feature_columns)
    X = df.loc[:, list(feature_columns)].copy()
    assert_no_protected_attributes(X.columns)
    y = df[TARGET_COLUMN].to_numpy(dtype=int)
    return X, y


def stratified_four_way_split(
    df: pd.DataFrame,
    ratios: dict[str, float] = SPLIT_RATIOS,
    seed: int = RANDOM_SEED,
) -> TriageSplits:
    """Create strictly disjoint train / val / cal / test splits (50/15/15/20).

    Stratifies jointly on (subgroup, acuity) whenever all strata have sufficient
    counts (>= 8 rows) so rare intersections like 65+_female appear in exact
    proportions across train, validation, conformal calibration, and test.

    Pitfall prevented: reusing training or validation rows inside the conformal
    calibration set breaks exchangeability and yields invalid coverage guarantees.
    """
    validate_split_ratios(ratios)

    joint_key = df["subgroup"].astype(str) + "__y" + df[TARGET_COLUMN].astype(str)
    min_stratum_count = int(joint_key.value_counts().min())
    if min_stratum_count >= 8:
        strat_col = joint_key
    else:
        warnings.warn(
            f"Smallest (subgroup, acuity) stratum has only {min_stratum_count} rows; "
            "falling back to stratifying on acuity alone.",
            RuntimeWarning,
            stacklevel=2,
        )
        strat_col = df[TARGET_COLUMN]

    # Step 1: train (50%) vs remaining (50%)
    train_df, rem_df, _, rem_strat = train_test_split(
        df,
        strat_col,
        train_size=ratios["train"],
        random_state=seed,
        stratify=strat_col,
    )

    # Step 2: test (20% of total) vs val+cal (30% of total) from remaining (50%)
    rem_total = ratios["val"] + ratios["cal"] + ratios["test"]
    test_frac_of_rem = ratios["test"] / rem_total
    val_cal_df, test_df, val_cal_strat, _ = train_test_split(
        rem_df,
        rem_strat,
        test_size=test_frac_of_rem,
        random_state=seed + 1,
        stratify=rem_strat,
    )

    # Step 3: val (15% of total) vs cal (15% of total) from val+cal (30%)
    cal_frac_of_val_cal = ratios["cal"] / (ratios["val"] + ratios["cal"])
    val_df, cal_df = train_test_split(
        val_cal_df,
        test_size=cal_frac_of_val_cal,
        random_state=seed + 2,
        stratify=val_cal_strat,
    )

    splits = TriageSplits(
        train=train_df.reset_index(drop=True),
        val=val_df.reset_index(drop=True),
        cal=cal_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )

    # Hard runtime leakage check across all 6 split pairs.
    verify_no_split_leakage(splits, expected_total=len(df))
    return splits


def verify_no_split_leakage(splits: TriageSplits, expected_total: int | None = None) -> None:
    """Assert zero patient_id overlap across train/val/cal/test and exact row count."""
    split_map = splits.as_dict()
    names = list(split_map.keys())
    id_sets: dict[str, set[str]] = {}

    for name, frame in split_map.items():
        ids = set(frame[ID_COLUMN].tolist())
        assert len(ids) == len(frame), f"Duplicate patient_id detected inside '{name}' split."
        id_sets[name] = ids

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = id_sets[a].intersection(id_sets[b])
            assert not overlap, (
                f"DATA LEAKAGE DETECTED: {len(overlap)} patient_ids shared between "
                f"'{a}' and '{b}' splits."
            )

    if expected_total is not None:
        observed_total = sum(len(frame) for frame in split_map.values())
        assert observed_total == expected_total, (
            f"Split row sum ({observed_total}) != full dataset size ({expected_total})."
        )


def build_data_audit(df: pd.DataFrame, splits: TriageSplits) -> dict[str, Any]:
    """Compute structured DATA AUDIT tables covering balance, missingness, and subgroups."""
    # 1. Class balance overall and per split
    class_rows = []
    for cls_id, cls_name in CLASS_LABELS.items():
        row: dict[str, Any] = {
            "class_id": cls_id,
            "class_name": cls_name,
            "overall_n": int((df[TARGET_COLUMN] == cls_id).sum()),
            "overall_pct": float((df[TARGET_COLUMN] == cls_id).mean() * 100.0),
        }
        for split_name, split_df in splits.as_dict().items():
            row[f"{split_name}_n"] = int((split_df[TARGET_COLUMN] == cls_id).sum())
            row[f"{split_name}_pct"] = float((split_df[TARGET_COLUMN] == cls_id).mean() * 100.0)
        class_rows.append(row)
    class_balance_df = pd.DataFrame(class_rows)

    # 2. Missingness audit table (overall rate + high-acuity vs low-acuity rate to expose MNAR)
    spec_lookup = {s.column: s for s in MISSINGNESS_SPECS}
    miss_rows = []
    for col in MODEL_FEATURES:
        is_na = df[col].isna()
        low_mask = df[TARGET_COLUMN] == 0
        high_mask = df[TARGET_COLUMN] == 2
        spec = spec_lookup.get(col)
        miss_rows.append(
            {
                "feature": col,
                "missing_n": int(is_na.sum()),
                "missing_pct": float(is_na.mean() * 100.0),
                "missing_pct_low_acuity": float(is_na[low_mask].mean() * 100.0),
                "missing_pct_high_acuity": float(is_na[high_mask].mean() * 100.0),
                "mechanism": spec.mechanism if spec else "None",
            }
        )
    missingness_df = pd.DataFrame(miss_rows)

    # 3. Subgroup audit tables (marginals + intersections) with n < 200 reliability flag
    def _audit_group(col_name: str) -> pd.DataFrame:
        rows = []
        for grp_val in sorted(df[col_name].unique()):
            sub_all = df[df[col_name] == grp_val]
            n_all = len(sub_all)
            entry: dict[str, Any] = {
                "group": grp_val,
                "overall_n": n_all,
                "overall_pct": float(n_all / len(df) * 100.0),
                "high_acuity_pct": float((sub_all[TARGET_COLUMN] == 2).mean() * 100.0),
            }
            for split_name, split_df in splits.as_dict().items():
                n_s = int((split_df[col_name] == grp_val).sum())
                entry[f"{split_name}_n"] = n_s
            entry["flag_overall_lt_200"] = n_all < MIN_RELIABLE_SUBGROUP_N
            entry["flag_cal_or_test_lt_200"] = (
                entry["cal_n"] < MIN_RELIABLE_SUBGROUP_N
                or entry["test_n"] < MIN_RELIABLE_SUBGROUP_N
            )
            entry["reliability_status"] = (
                "UNRELIABLE (n<200 overall & per-split)"
                if entry["flag_overall_lt_200"]
                else (
                    "CAUTION (n<200 in cal/test)"
                    if entry["flag_cal_or_test_lt_200"]
                    else "OK"
                )
            )
            rows.append(entry)
        return pd.DataFrame(rows)

    audit = {
        "is_synthetic": True,
        "n_total": len(df),
        "seed": RANDOM_SEED,
        "label_definition": {
            "0": f"Low acuity (z_noisy < {ACUITY_THRESHOLDS[0]})",
            "1": f"Medium acuity ({ACUITY_THRESHOLDS[0]} <= z_noisy < {ACUITY_THRESHOLDS[1]})",
            "2": f"High acuity (z_noisy >= {ACUITY_THRESHOLDS[1]})",
        },
        "class_balance": class_balance_df,
        "missingness": missingness_df,
        "subgroups_age_band": _audit_group("age_band"),
        "subgroups_sex": _audit_group("sex"),
        "subgroups_intersection": _audit_group("subgroup"),
    }
    return audit


def print_data_audit(audit: dict[str, Any]) -> None:
    """Print a clean, clinician- and reviewer-readable DATA AUDIT to stdout."""
    sep = "=" * 86
    print(sep)
    print("DATA AUDIT — SYNTHETIC EMERGENCY DEPARTMENT TRIAGE COHORT")
    print(sep)
    print(
        "SYNTHETIC DATA NOTICE: Because MIMIC-IV-ED requires PhysioNet credentialing,\n"
        f"this dataset (n={audit['n_total']:,}, seed={audit['seed']}) is 100% SYNTHETIC.\n"
        "All clinical rules, missingness mechanisms, and subgroup shifts are explicitly\n"
        "documented below. Results illustrate methodological behavior, not live hospital risk.\n"
    )

    print("1. LABEL DEFINITION (Latent Physiological Risk + Subgroup Shift + Noise)")
    for k, desc in audit["label_definition"].items():
        print(f"   Class {k}: {desc}")
    print(f"   Model features ({len(MODEL_FEATURES)}): {list(MODEL_FEATURES)}")
    print(f"   Protected attributes (AUDIT ONLY, never in X): {list(PROTECTED_ATTRIBUTES)}\n")

    print("2. CLASS BALANCE ACROSS FOUR-WAY STRATIFIED SPLIT (50 / 15 / 15 / 20)")
    print(audit["class_balance"].to_string(index=False, float_format=lambda x: f"{x:5.2f}"))
    print()

    print("3. MISSINGNESS AUDIT (MCAR vs MNAR Verification)")
    print(audit["missingness"].to_string(index=False, float_format=lambda x: f"{x:5.2f}"))
    for spec in MISSINGNESS_SPECS:
        print(f"   - {spec.column} [{spec.mechanism}]: {spec.description}")
    print()

    print(f"4. SUBGROUP SIZES & RELIABILITY FLAGS (Threshold: n < {MIN_RELIABLE_SUBGROUP_N})")
    print("   [By age_band]")
    print(audit["subgroups_age_band"].to_string(index=False, float_format=lambda x: f"{x:5.2f}"))
    print("\n   [By sex]")
    print(audit["subgroups_sex"].to_string(index=False, float_format=lambda x: f"{x:5.2f}"))
    print("\n   [By age_band x sex intersection]")
    print(audit["subgroups_intersection"].to_string(index=False, float_format=lambda x: f"{x:5.2f}"))
    print(sep)


def save_splits_and_audit(
    splits: TriageSplits,
    audit: dict[str, Any],
    out_dir: Path = ARTIFACTS_DIR,
) -> None:
    """Persist splits to CSV and audit summary to JSON for downstream modules."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.as_dict().items():
        frame.to_csv(out_dir / f"split_{name}.csv", index=False)

    serializable_audit = {
        "is_synthetic": audit["is_synthetic"],
        "n_total": audit["n_total"],
        "seed": audit["seed"],
        "label_definition": audit["label_definition"],
        "class_balance": audit["class_balance"].to_dict(orient="records"),
        "missingness": audit["missingness"].to_dict(orient="records"),
        "subgroups_age_band": audit["subgroups_age_band"].to_dict(orient="records"),
        "subgroups_sex": audit["subgroups_sex"].to_dict(orient="records"),
        "subgroups_intersection": audit["subgroups_intersection"].to_dict(orient="records"),
    }
    (out_dir / "data_audit.json").write_text(
        json.dumps(serializable_audit, indent=2),
        encoding="utf-8",
    )


def load_or_generate_splits(
    force_regenerate: bool = False,
    out_dir: Path = ARTIFACTS_DIR,
) -> TriageSplits:
    """Load cached splits if present, otherwise generate, audit, and persist."""
    split_paths = {name: out_dir / f"split_{name}.csv" for name in SPLIT_RATIOS}
    if not force_regenerate and all(p.exists() for p in split_paths.values()):
        splits = TriageSplits(
            train=pd.read_csv(split_paths["train"]),
            val=pd.read_csv(split_paths["val"]),
            cal=pd.read_csv(split_paths["cal"]),
            test=pd.read_csv(split_paths["test"]),
        )
        verify_no_split_leakage(splits)
        return splits

    df = generate_synthetic_triage_data(n_samples=N_SAMPLES, seed=RANDOM_SEED)
    splits = stratified_four_way_split(df, ratios=SPLIT_RATIOS, seed=RANDOM_SEED)
    audit = build_data_audit(df, splits)
    save_splits_and_audit(splits, audit, out_dir=out_dir)
    return splits


if __name__ == "__main__":
    ensure_directories()
    full_df = generate_synthetic_triage_data(n_samples=N_SAMPLES, seed=RANDOM_SEED)
    triage_splits = stratified_four_way_split(full_df, ratios=SPLIT_RATIOS, seed=RANDOM_SEED)
    data_audit = build_data_audit(full_df, triage_splits)
    print_data_audit(data_audit)
    save_splits_and_audit(triage_splits, data_audit)
    print(f"\nSaved splits and audit artifacts to: {ARTIFACTS_DIR}")
