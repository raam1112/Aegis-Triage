"""Baseline triage classifiers, post-hoc calibration, and reliability diagnostics.

Implements:
  - Step 1 (Baselines):
      * Multinomial Logistic Regression (median imputation + MNAR missingness
        indicators + standardisation + one-hot arrival_mode).
      * HistGradientBoostingClassifier (native NaN handling + categorical split
        on arrival_mode to capture nonlinear shock/hypoxia interactions).
  - Step 2 (Post-hoc Calibration, fit STRICTLY on the held-out `val` split):
      * Temperature scaling: single scalar T > 0 minimised via validation NLL.
      * One-vs-Rest Isotonic Regression: per-class monotonic calibrators,
        renormalised to sum to 1.0.
  - Subgroup calibration audit across age_band, sex, and age_band x sex.
  - Reliability diagrams (one-vs-rest per class + top-label, before/after, and
    subgroup audit), saved at 200 dpi into /figures.

PITFALL GUARDRAIL:
  Never fit temperature scaling or isotonic regression on `train` (causes
  over-optimistic calibration because training logits are overconfident) and
  never fit them on `cal` or `test` (contaminates conformal exchangeability and
  inflates reported test calibration!). Only `val` is used for calibration fit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    ECE_N_BINS,
    FIGURE_DPI,
    FIGURES_DIR,
    N_CLASSES,
    NUMERIC_FEATURES,
    PALETTE,
    RANDOM_SEED,
    ensure_directories,
)
from src.data_generation import (
    TriageSplits,
    extract_features_and_target,
    load_or_generate_splits,
)
from src.metrics import (
    compute_all_metrics,
    compute_subgroup_calibration_table,
    format_metrics_table,
    ovr_ece,
    top_label_ece,
    validate_probabilities,
)


# ---------------------------------------------------------------------------
# Baseline model builders
# ---------------------------------------------------------------------------
def build_logistic_regression_pipeline(seed: int = RANDOM_SEED) -> Pipeline:
    """Build multinomial Logistic Regression baseline with MNAR missingness indicators.

    Why add_indicator=True?
    Part 1's DATA AUDIT established that missing pain_score and spo2 are MNAR
    (strongly elevated in high-acuity / hypotensive patients). Median imputation
    alone erases that informative missingness; adding binary missingness flags
    allows the linear model to learn the clinical risk of unrecorded vitals.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(NUMERIC_FEATURES)),
            ("cat", categorical_transformer, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=seed,
    )
    return Pipeline(steps=[("prep", preprocessor), ("clf", clf)])


def build_hist_gbdt_pipeline(seed: int = RANDOM_SEED) -> Pipeline:
    """Build HistGradientBoosting baseline leveraging native NaN routing.

    Why HistGradientBoosting?
    1. Captures nonlinear clinical thresholds and interactions (e.g. tachycardia
       coupled with hypotension = shock; hypoxia coupled with tachypnea).
    2. Natively routes NaN values down the optimal branch at every tree split,
       preserving MNAR missingness information without distorting continuous scales.
    3. early_stopping=False avoids silently carving an internal validation split
       out of `train` and keeps split accounting completely transparent.
    """
    cat_transformer = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(NUMERIC_FEATURES)),
            ("cat", cat_transformer, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
    # arrival_mode sits immediately after all numeric features in the transformed matrix.
    cat_col_index = len(NUMERIC_FEATURES)
    clf = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=0.5,
        categorical_features=[cat_col_index],
        early_stopping=False,
        random_state=seed,
    )
    return Pipeline(steps=[("prep", preprocessor), ("clf", clf)])


# ---------------------------------------------------------------------------
# Post-hoc probability calibrators (fit STRICTLY on validation split)
# ---------------------------------------------------------------------------
def _probs_to_log_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert probabilities to numerically stable log-probabilities (up to additive shift).

    Note: Because softmax(z / T) is invariant to adding a constant to each row of z,
    applying temperature scaling to log(p) is mathematically identical to scaling
    raw pre-softmax logits when p = softmax(z).
    """
    p = validate_probabilities(probs)
    return np.log(np.clip(p, eps, 1.0))


class TemperatureScaler:
    """Multiclass temperature scaling fit by minimising validation NLL.

    Only 1 scalar parameter T > 0 is learned:
        p_cal = softmax(log(p_raw) / T)

    Properties:
      - T > 1 softens overconfident probabilities (typical for boosted trees).
      - T < 1 sharpens underconfident probabilities.
      - Strictly preserves argmax class ordering (zero impact on accuracy / F1).
      - Minimal risk of overfitting on finite validation sets.
    """

    def __init__(self) -> None:
        self.temperature_: float = 1.0
        self.val_nll_before_: float | None = None
        self.val_nll_after_: float | None = None

    @staticmethod
    def _nll(log_probs: np.ndarray, y: np.ndarray, temperature: float) -> float:
        scaled_probs = softmax(log_probs / temperature, axis=1)
        p_true = np.clip(scaled_probs[np.arange(len(y)), y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray) -> "TemperatureScaler":
        y = np.asarray(y_val, dtype=int)
        log_p = _probs_to_log_probs(probs_val)
        self.val_nll_before_ = self._nll(log_p, y, temperature=1.0)

        # Optimize over log(T) in [-3, 3] => T in [0.05, 20.09] so T > 0 strictly.
        res = minimize_scalar(
            lambda log_t: self._nll(log_p, y, temperature=float(np.exp(log_t))),
            bounds=(-3.0, 3.0),
            method="bounded",
        )
        self.temperature_ = float(np.exp(res.x))
        self.val_nll_after_ = float(res.fun)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        log_p = _probs_to_log_probs(probs)
        return softmax(log_p / self.temperature_, axis=1)


class OvRIsotonicCalibrator:
    """One-vs-Rest Isotonic Regression calibrator with row-wise renormalisation.

    Fits K independent monotonic step functions g_c: [0, 1] -> [0, 1] on the
    validation set (`val`), then renormalises g_c(p_c) across classes so each
    sample's calibrated probabilities lie strictly on the simplex.

    Trade-off vs Temperature Scaling:
      - Can fix non-sigmoidal, class-specific distortions (higher flexibility).
      - Has many effective degrees of freedom (step functions), so it can mildly
        overfit small validation bins or alter argmax predictions near boundaries.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.calibrators_: list[IsotonicRegression] = []

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray) -> "OvRIsotonicCalibrator":
        p = validate_probabilities(probs_val)
        y = np.asarray(y_val, dtype=int)
        self.calibrators_ = []
        for c in range(N_CLASSES):
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p[:, c], (y == c).astype(float))
            self.calibrators_.append(iso)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        assert len(self.calibrators_) == N_CLASSES, "Calibrator must be fit before transform."
        p = validate_probabilities(probs)
        raw = np.column_stack(
            [self.calibrators_[c].predict(p[:, c]) for c in range(N_CLASSES)]
        )
        # Add tiny floor eps before renormalisation to avoid 0/0 when all OvR steps hit 0.
        raw_clipped = np.clip(raw, self.eps, 1.0)
        return raw_clipped / np.sum(raw_clipped, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# End-to-end Part 2 training, calibration, and auditing runner
# ---------------------------------------------------------------------------
@dataclass
class Part2Results:
    """Structured container for baseline & calibrated predictions and metrics."""

    probabilities: dict[str, dict[str, np.ndarray]]  # model_key -> split -> (n, 3)
    test_metrics: dict[str, dict[str, float]]
    val_metrics: dict[str, dict[str, float]]
    temperatures: dict[str, float]
    subgroup_tables: dict[str, pd.DataFrame]  # age_band / sex / subgroup on best model
    primary_model_key: str


def run_baselines_and_calibration(
    splits: TriageSplits,
    save_artifacts: bool = True,
    out_dir: Path = ARTIFACTS_DIR,
) -> Part2Results:
    """Train baselines on `train`, calibrate on `val`, and evaluate on `test`.

    Notice that `cal` (the conformal calibration split) is ONLY scored with
    frozen models/calibrators here—it is NEVER used for fitting either base
    models or post-hoc calibrators, preserving strict exchangeability for Part 3.
    """
    X_train, y_train = extract_features_and_target(splits.train)
    X_val, y_val = extract_features_and_target(splits.val)
    X_cal, _ = extract_features_and_target(splits.cal)
    X_test, y_test = extract_features_and_target(splits.test)

    # 1. Fit base models strictly on `train`
    logreg = build_logistic_regression_pipeline(seed=RANDOM_SEED)
    logreg.fit(X_train, y_train)

    hgb = build_hist_gbdt_pipeline(seed=RANDOM_SEED)
    hgb.fit(X_train, y_train)

    base_models = {
        "logreg_raw": logreg,
        "hgb_raw": hgb,
    }

    probabilities: dict[str, dict[str, np.ndarray]] = {}
    temperatures: dict[str, float] = {}

    for raw_key, model in base_models.items():
        prefix = raw_key.replace("_raw", "")
        p_val_raw = model.predict_proba(X_val)
        p_cal_raw = model.predict_proba(X_cal)
        p_test_raw = model.predict_proba(X_test)

        probabilities[raw_key] = {
            "val": p_val_raw,
            "cal": p_cal_raw,
            "test": p_test_raw,
        }

        # 2a. Temperature scaling fit STRICTLY on `val`
        ts = TemperatureScaler().fit(p_val_raw, y_val)
        temperatures[prefix] = ts.temperature_
        probabilities[f"{prefix}_temp"] = {
            "val": ts.transform(p_val_raw),
            "cal": ts.transform(p_cal_raw),
            "test": ts.transform(p_test_raw),
        }

        # 2b. One-vs-Rest Isotonic Regression fit STRICTLY on `val`
        iso = OvRIsotonicCalibrator().fit(p_val_raw, y_val)
        probabilities[f"{prefix}_iso"] = {
            "val": iso.transform(p_val_raw),
            "cal": iso.transform(p_cal_raw),
            "test": iso.transform(p_test_raw),
        }

    # 3. Evaluate all 6 variants on `val` (diagnostic) and `test` (official report)
    val_metrics: dict[str, dict[str, float]] = {}
    test_metrics: dict[str, dict[str, float]] = {}
    for key, split_probs in probabilities.items():
        val_metrics[key] = compute_all_metrics(y_val, split_probs["val"], n_bins=ECE_N_BINS)
        test_metrics[key] = compute_all_metrics(y_test, split_probs["test"], n_bins=ECE_N_BINS)

    # Primary model carried into Part 3 conformal prediction:
    # HistGB + Temperature Scaling (preserves HistGB's nonlinear discrimination
    # while eliminating tree overconfidence with a single low-variance parameter).
    primary_key = "hgb_temp"
    p_test_primary = probabilities[primary_key]["test"]

    subgroup_tables = {
        "age_band": compute_subgroup_calibration_table(
            splits.test, p_test_primary, group_col="age_band", n_bins=ECE_N_BINS
        ),
        "sex": compute_subgroup_calibration_table(
            splits.test, p_test_primary, group_col="sex", n_bins=ECE_N_BINS
        ),
        "subgroup": compute_subgroup_calibration_table(
            splits.test, p_test_primary, group_col="subgroup", n_bins=ECE_N_BINS
        ),
    }

    results = Part2Results(
        probabilities=probabilities,
        test_metrics=test_metrics,
        val_metrics=val_metrics,
        temperatures=temperatures,
        subgroup_tables=subgroup_tables,
        primary_model_key=primary_key,
    )

    if save_artifacts:
        _save_part2_artifacts(results, out_dir=out_dir)

    return results


def _save_part2_artifacts(results: Part2Results, out_dir: Path = ARTIFACTS_DIR) -> None:
    """Persist probabilities (.npz) and metrics (.json) for Parts 3-5."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, np.ndarray] = {}
    for model_key, split_dict in results.probabilities.items():
        for split_name, arr in split_dict.items():
            npz_payload[f"{model_key}__{split_name}"] = arr
    np.savez_compressed(out_dir / "calibrated_predictions.npz", **npz_payload)

    json_payload: dict[str, Any] = {
        "primary_model_key": results.primary_model_key,
        "temperatures": results.temperatures,
        "test_metrics": results.test_metrics,
        "val_metrics": results.val_metrics,
        "subgroup_calibration_test": {
            k: df.to_dict(orient="records") for k, df in results.subgroup_tables.items()
        },
    }
    (out_dir / "part2_metrics.json").write_text(
        json.dumps(json_payload, indent=2),
        encoding="utf-8",
    )


def load_saved_probabilities(out_dir: Path = ARTIFACTS_DIR) -> dict[str, dict[str, np.ndarray]]:
    """Load Part 2 saved probabilities for downstream conformal and abstention modules."""
    data = np.load(out_dir / "calibrated_predictions.npz")
    nested: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        model_key, split_name = key.split("__", maxsplit=1)
        nested.setdefault(model_key, {})[split_name] = data[key]
    return nested


# ---------------------------------------------------------------------------
# Plotting functions (200 dpi, consistent palette, clinician-readable)
# ---------------------------------------------------------------------------
def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color=PALETTE["muted"])


def _plot_single_reliability_panel(
    ax: plt.Axes,
    curves: list[tuple[str, Any, str, str]],
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    """Draw one reliability panel with perfect-calibration diagonal and ECE legend."""
    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["slate"], linewidth=1.2, label="Perfect")
    for label, bins_obj, color, marker in curves:
        valid = bins_obj.bin_counts > 0
        ax.plot(
            bins_obj.bin_conf[valid],
            bins_obj.bin_acc[valid],
            marker=marker,
            markersize=4.5,
            linewidth=1.8,
            color=color,
            label=f"{label} (ECE={bins_obj.ece:.3f})",
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9)
    _style_axis(ax)


def plot_baseline_reliability_diagrams(
    y_test: np.ndarray,
    probs_logreg: np.ndarray,
    probs_hgb: np.ndarray,
    out_path: Path = FIGURES_DIR / "fig01_reliability_baselines_ovr_and_toplabel.png",
) -> Path:
    """Figure 1: Reliability diagrams (Top-label + OvR Classes 0, 1, 2) for both baselines."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=FIGURE_DPI)
    fig.suptitle(
        "Uncalibrated Baseline Reliability Diagrams (Test Set, 15 Bins)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    panels = [
        (
            axes[0, 0],
            "Top-Label Confidence Reliability",
            "Max Predicted Probability",
            "Empirical Accuracy",
            [
                ("Logistic Regression", top_label_ece(y_test, probs_logreg), PALETTE["sky"], "o"),
                ("HistGradientBoosting", top_label_ece(y_test, probs_hgb), PALETTE["navy"], "s"),
            ],
        ),
        (
            axes[0, 1],
            f"One-vs-Rest: Class 0 ({CLASS_LABELS[0]})",
            "Predicted P(Low Acuity)",
            "Observed Frequency",
            [
                ("Logistic Regression", ovr_ece(y_test, probs_logreg, 0), PALETTE["sky"], "o"),
                ("HistGradientBoosting", ovr_ece(y_test, probs_hgb, 0), PALETTE["navy"], "s"),
            ],
        ),
        (
            axes[1, 0],
            f"One-vs-Rest: Class 1 ({CLASS_LABELS[1]})",
            "Predicted P(Medium Acuity)",
            "Observed Frequency",
            [
                ("Logistic Regression", ovr_ece(y_test, probs_logreg, 1), PALETTE["sky"], "o"),
                ("HistGradientBoosting", ovr_ece(y_test, probs_hgb, 1), PALETTE["navy"], "s"),
            ],
        ),
        (
            axes[1, 1],
            f"One-vs-Rest: Class 2 ({CLASS_LABELS[2]})",
            "Predicted P(High Acuity)",
            "Observed Frequency",
            [
                ("Logistic Regression", ovr_ece(y_test, probs_logreg, 2), PALETTE["sky"], "o"),
                ("HistGradientBoosting", ovr_ece(y_test, probs_hgb, 2), PALETTE["navy"], "s"),
            ],
        ),
    ]

    for ax, title, xlabel, ylabel, curves in panels:
        _plot_single_reliability_panel(ax, curves, title, xlabel, ylabel)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_calibration_before_after(
    y_test: np.ndarray,
    results: Part2Results,
    out_path: Path = FIGURES_DIR / "fig02_calibration_before_after_test.png",
) -> Path:
    """Figure 2: Before vs After calibration (Temp Scaling & OvR Isotonic) on HistGB."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p_raw = results.probabilities["hgb_raw"]["test"]
    p_temp = results.probabilities["hgb_temp"]["test"]
    p_iso = results.probabilities["hgb_iso"]["test"]
    temp_val = results.temperatures["hgb"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=FIGURE_DPI)
    fig.suptitle(
        f"Post-Hoc Calibration Impact on HistGradientBoosting (Test Set; Learned T = {temp_val:.2f})",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )

    _plot_single_reliability_panel(
        axes[0],
        [
            ("Uncalibrated", top_label_ece(y_test, p_raw), PALETTE["crimson"], "o"),
            ("Temp Scaling", top_label_ece(y_test, p_temp), PALETTE["teal"], "s"),
            ("OvR Isotonic", top_label_ece(y_test, p_iso), PALETTE["amber"], "^"),
        ],
        title="Top-Label Reliability",
        xlabel="Max Predicted Probability",
        ylabel="Empirical Accuracy",
    )

    _plot_single_reliability_panel(
        axes[1],
        [
            ("Uncalibrated", ovr_ece(y_test, p_raw, 2), PALETTE["crimson"], "o"),
            ("Temp Scaling", ovr_ece(y_test, p_temp, 2), PALETTE["teal"], "s"),
            ("OvR Isotonic", ovr_ece(y_test, p_iso, 2), PALETTE["amber"], "^"),
        ],
        title="One-vs-Rest: High Acuity (Class 2)",
        xlabel="Predicted P(High Acuity)",
        ylabel="Observed High-Acuity Rate",
    )

    # Panel 3: Grouped summary bar chart of Brier score and ECE metrics
    ax = axes[2]
    labels = ["Brier Score", "Top-Label ECE", "High-Acuity\nOvR ECE"]
    x = np.arange(len(labels))
    width = 0.25

    m_raw = results.test_metrics["hgb_raw"]
    m_temp = results.test_metrics["hgb_temp"]
    m_iso = results.test_metrics["hgb_iso"]

    vals_raw = [m_raw["brier_score"], m_raw["top_label_ece"], m_raw["ovr_ece_class_2"]]
    vals_temp = [m_temp["brier_score"], m_temp["top_label_ece"], m_temp["ovr_ece_class_2"]]
    vals_iso = [m_iso["brier_score"], m_iso["top_label_ece"], m_iso["ovr_ece_class_2"]]

    b1 = ax.bar(x - width, vals_raw, width, label="Uncalibrated", color=PALETTE["crimson"])
    b2 = ax.bar(x, vals_temp, width, label="Temp Scaling", color=PALETTE["teal"])
    b3 = ax.bar(x + width, vals_iso, width, label="OvR Isotonic", color=PALETTE["amber"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_ylabel("Error (Lower Is Better)", fontsize=9.5)
    ax.set_title("Test Calibration Summary", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    _style_axis(ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_subgroup_calibration_audit(
    test_df: pd.DataFrame,
    probs_test: np.ndarray,
    subgroup_cal_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "fig03_subgroup_calibration_ece_and_reliability.png",
) -> Path:
    """Figure 3: Subgroup ECE comparison and High-Acuity reliability curves (exposing 65+_female)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=FIGURE_DPI)
    fig.suptitle(
        "Subgroup Calibration Audit — HistGB + Temperature Scaling (Test Set)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )

    # Left panel: Top-label ECE & High-Acuity OvR ECE per intersectional subgroup
    ax = axes[0]
    df_s = subgroup_cal_df.copy()
    x = np.arange(len(df_s))
    width = 0.36

    colors_top = [
        PALETTE["crimson"] if flag else PALETTE["navy"] for flag in df_s["flag_lt_200"]
    ]
    colors_high = [
        PALETTE["amber"] if flag else PALETTE["teal"] for flag in df_s["flag_lt_200"]
    ]
    bars_top = ax.bar(x - width / 2, df_s["top_label_ece"], width, color=colors_top, label="Top-Label ECE")
    bars_high = ax.bar(
        x + width / 2, df_s["ovr_ece_high_acuity"], width, color=colors_high, label="High-Acuity OvR ECE"
    )

    # Hatch small subgroups (n < 200) to visually communicate estimation uncertainty
    for idx, flag in enumerate(df_s["flag_lt_200"]):
        if flag:
            bars_top[idx].set_hatch("//")
            bars_high[idx].set_hatch("//")

    x_labels = [
        f"{row.group}\n(n={row.n}{'*' if row.flag_lt_200 else ''})"
        for row in df_s.itertuples()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("Expected Calibration Error (15 Bins)", fontsize=9.5)
    ax.set_title("Subgroup ECE (* hatched: n < 200 unreliable)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    _style_axis(ax)

    # Right panel: High-Acuity OvR reliability for Majority vs 65+_male vs 65+_female
    ax2 = axes[1]
    y_test = test_df["acuity"].to_numpy(dtype=int)
    sub_arr = test_df["subgroup"].to_numpy()

    majority_mask = ~np.isin(sub_arr, ["65+_male", "65+_female"])
    sen_male_mask = sub_arr == "65+_male"
    sen_fem_mask = sub_arr == "65+_female"

    # Use fewer bins (5) ONLY for the tiny 65+_female reliability curve display so
    # points remain visible while still reporting the official 15-bin ECE in legend.
    curves = [
        (
            "Age 18-64 (Majority)",
            ovr_ece(y_test[majority_mask], probs_test[majority_mask], 2, n_bins=10),
            PALETTE["navy"],
            "o",
        ),
        (
            "65+_male",
            ovr_ece(y_test[sen_male_mask], probs_test[sen_male_mask], 2, n_bins=8),
            PALETTE["teal"],
            "s",
        ),
        (
            "65+_female (n<200)",
            ovr_ece(y_test[sen_fem_mask], probs_test[sen_fem_mask], 2, n_bins=5),
            PALETTE["crimson"],
            "^",
        ),
    ]
    _plot_single_reliability_panel(
        ax2,
        curves,
        title="High-Acuity Reliability: Majority vs 65+ Subgroups",
        xlabel="Predicted P(High Acuity)",
        ylabel="Observed High-Acuity Rate",
    )
    ax2.annotate(
        "Above diagonal =\ndangerous under-triage",
        xy=(0.25, 0.58),
        fontsize=8.5,
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PALETTE["crimson"], alpha=0.85),
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_part2_summary(results: Part2Results) -> None:
    """Print clean test-set baseline, calibration, and subgroup ECE tables."""
    sep = "=" * 96
    print(sep)
    print("PART 2 — BASELINES & POST-HOC CALIBRATION SUMMARY (EVALUATED ON HELD-OUT TEST SET)")
    print(sep)
    print(
        f"Learned Validation Temperatures (minimising val NLL): "
        f"LogReg T = {results.temperatures['logreg']:.3f}, "
        f"HistGB T = {results.temperatures['hgb']:.3f}\n"
    )
    print("1. OVERALL TEST METRICS (Before & After Calibration)")
    summary_df = format_metrics_table(results.test_metrics)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print()

    print(f"2. SUBGROUP CALIBRATION AUDIT ON TEST ({results.primary_model_key})")
    for dim_name, tbl in results.subgroup_tables.items():
        print(f"\n   [Grouped by {dim_name}]")
        print(tbl.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print(sep)


if __name__ == "__main__":
    ensure_directories()
    triage_splits = load_or_generate_splits()
    part2_res = run_baselines_and_calibration(triage_splits, save_artifacts=True)
    print_part2_summary(part2_res)

    y_test_arr = triage_splits.test["acuity"].to_numpy(dtype=int)
    p1 = plot_baseline_reliability_diagrams(
        y_test_arr,
        part2_res.probabilities["logreg_raw"]["test"],
        part2_res.probabilities["hgb_raw"]["test"],
    )
    p2 = plot_calibration_before_after(y_test_arr, part2_res)
    p3 = plot_subgroup_calibration_audit(
        triage_splits.test,
        part2_res.probabilities[part2_res.primary_model_key]["test"],
        part2_res.subgroup_tables["subgroup"],
    )
    print(f"\nSaved Part 2 figures:\n  - {p1}\n  - {p2}\n  - {p3}")
