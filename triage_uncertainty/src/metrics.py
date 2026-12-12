"""Evaluation metrics for discrimination, probability calibration, and subgroup audits.

Implements:
  - Multiclass Brier score (proper scoring rule, range [0, 2], lower is better).
  - Top-label Expected Calibration Error (15 equal-width bins) + bin reliability stats.
  - One-vs-Rest (OvR) ECE per class + bin stats (critical in triage because top-label
    ECE can mask severe miscalibration on the minority High-Acuity class).
  - Subgroup calibration tables with n < 200 reliability flags.
  - Exact 95% Wilson score confidence intervals for proportions (reused in Part 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score

from src.config import (
    CLASS_LABELS,
    ECE_N_BINS,
    MIN_RELIABLE_SUBGROUP_N,
    N_CLASSES,
    TARGET_COLUMN,
    WILSON_Z,
)


@dataclass(frozen=True)
class ReliabilityBins:
    """Per-bin calibration statistics for plotting reliability diagrams."""

    bin_edges: np.ndarray
    bin_centers: np.ndarray
    bin_conf: np.ndarray
    bin_acc: np.ndarray
    bin_counts: np.ndarray
    ece: float


def validate_probabilities(probs: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Validate that predicted probabilities form a well-posed probability simplex."""
    arr = np.asarray(probs, dtype=float)
    assert arr.ndim == 2 and arr.shape[1] == n_classes, (
        f"Expected probability matrix of shape (n, {n_classes}), got {arr.shape}"
    )
    assert np.all(np.isfinite(arr)), "Probabilities contain NaN or infinite values."
    assert np.all(arr >= -1e-9) and np.all(arr <= 1.0 + 1e-9), (
        "Probabilities must lie in [0, 1]."
    )
    row_sums = arr.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-5), (
        f"Probability rows must sum to 1.0; max deviation={np.max(np.abs(row_sums - 1.0)):.2e}"
    )
    return np.clip(arr, 0.0, 1.0)


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute the standard multiclass Brier score (sum of squared errors per sample).

    Formula:
        BS = (1 / N) * sum_{i=1}^N sum_{c=0}^{K-1} (p_{i,c} - 1[y_i == c])^2

    Range is [0, 2] for multiclass probabilities; 0 is a perfect oracle and
    uniform 3-class guessing (1/3, 1/3, 1/3) gives BS = 2/3 ≈ 0.6667.
    Strictly proper scoring rule that jointly rewards calibration and sharpness.
    """
    y = np.asarray(y_true, dtype=int)
    p = validate_probabilities(probs)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def _compute_reliability_bins(
    confidences: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = ECE_N_BINS,
) -> ReliabilityBins:
    """Core equal-width binning engine for both top-label and one-vs-rest ECE."""
    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    out = np.asarray(outcomes, dtype=float)
    n = len(conf)
    assert n == len(out) and n > 0, "Confidences and outcomes must be non-empty and aligned."

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_conf = np.full(n_bins, np.nan, dtype=float)
    bin_acc = np.full(n_bins, np.nan, dtype=float)
    bin_counts = np.zeros(n_bins, dtype=int)

    ece = 0.0
    for b in range(n_bins):
        left, right = bin_edges[b], bin_edges[b + 1]
        # Left-closed except final bin which is closed on both ends [left, 1.0]
        if b == n_bins - 1:
            mask = (conf >= left) & (conf <= right)
        else:
            mask = (conf >= left) & (conf < right)

        count = int(np.sum(mask))
        bin_counts[b] = count
        if count > 0:
            mean_c = float(np.mean(conf[mask]))
            mean_a = float(np.mean(out[mask]))
            bin_conf[b] = mean_c
            bin_acc[b] = mean_a
            ece += (count / n) * abs(mean_a - mean_c)

    return ReliabilityBins(
        bin_edges=bin_edges,
        bin_centers=bin_centers,
        bin_conf=bin_conf,
        bin_acc=bin_acc,
        bin_counts=bin_counts,
        ece=float(ece),
    )


def top_label_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = ECE_N_BINS,
) -> ReliabilityBins:
    """Compute top-label (confidence) ECE and reliability bins across 15 equal-width bins."""
    y = np.asarray(y_true, dtype=int)
    p = validate_probabilities(probs)
    y_pred = np.argmax(p, axis=1)
    max_conf = np.max(p, axis=1)
    correct = (y_pred == y).astype(float)
    return _compute_reliability_bins(max_conf, correct, n_bins=n_bins)


def ovr_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_idx: int,
    n_bins: int = ECE_N_BINS,
) -> ReliabilityBins:
    """Compute one-vs-rest ECE and reliability bins for a specific acuity class.

    Why OvR ECE matters in clinical triage: top-label ECE only evaluates the
    winning class probability. A model can achieve low top-label ECE while
    systematically under-estimating P(High acuity) in the 0.15-0.45 risk band,
    which directly affects referral decisions and conformal nonconformity scores.
    """
    y = np.asarray(y_true, dtype=int)
    p = validate_probabilities(probs)
    binary_outcome = (y == class_idx).astype(float)
    return _compute_reliability_bins(p[:, class_idx], binary_outcome, n_bins=n_bins)


def compute_all_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = ECE_N_BINS,
) -> dict[str, float]:
    """Compute full suite of discrimination and calibration metrics."""
    y = np.asarray(y_true, dtype=int)
    p = validate_probabilities(probs)
    y_pred = np.argmax(p, axis=1)

    recalls = recall_score(y, y_pred, labels=list(range(N_CLASSES)), average=None, zero_division=0.0)
    top_bins = top_label_ece(y, p, n_bins=n_bins)
    ovr_bins = [ovr_ece(y, p, class_idx=c, n_bins=n_bins) for c in range(N_CLASSES)]

    # Clip strictly inside (0, 1) for finite cross-entropy
    p_safe = np.clip(p, 1e-12, 1.0 - 1e-12)
    p_safe = p_safe / p_safe.sum(axis=1, keepdims=True)

    return {
        "n": float(len(y)),
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0.0)),
        "recall_class_0": float(recalls[0]),
        "recall_class_1": float(recalls[1]),
        "recall_class_2": float(recalls[2]),
        "brier_score": multiclass_brier_score(y, p),
        "log_loss": float(log_loss(y, p_safe, labels=list(range(N_CLASSES)))),
        "top_label_ece": top_bins.ece,
        "ovr_ece_class_0": ovr_bins[0].ece,
        "ovr_ece_class_1": ovr_bins[1].ece,
        "ovr_ece_class_2": ovr_bins[2].ece,
        "macro_ovr_ece": float(np.mean([b.ece for b in ovr_bins])),
    }


def compute_subgroup_calibration_table(
    df: pd.DataFrame,
    probs: np.ndarray,
    group_col: str = "subgroup",
    n_bins: int = ECE_N_BINS,
) -> pd.DataFrame:
    """Audit calibration, Brier score, and high-acuity bias across protected subgroups.

    Notice: mean_pred_high_acuity minus empirical_high_acuity_rate directly
    measures directional calibration bias (negative = dangerous under-triage).
    """
    p = validate_probabilities(probs)
    y_all = df[TARGET_COLUMN].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []

    for grp in sorted(df[group_col].unique()):
        mask = (df[group_col] == grp).to_numpy()
        n_grp = int(np.sum(mask))
        y_g = y_all[mask]
        p_g = p[mask]
        y_pred_g = np.argmax(p_g, axis=1)

        top_b = top_label_ece(y_g, p_g, n_bins=n_bins)
        high_b = ovr_ece(y_g, p_g, class_idx=2, n_bins=n_bins)

        emp_high = float(np.mean(y_g == 2))
        pred_high = float(np.mean(p_g[:, 2]))
        high_recall = float(
            recall_score(y_g, y_pred_g, labels=[2], average=None, zero_division=0.0)[0]
        )

        rows.append(
            {
                "group": grp,
                "n": n_grp,
                "flag_lt_200": n_grp < MIN_RELIABLE_SUBGROUP_N,
                "accuracy": float(accuracy_score(y_g, y_pred_g)),
                "recall_high_acuity": high_recall,
                "brier_score": multiclass_brier_score(y_g, p_g),
                "top_label_ece": top_b.ece,
                "ovr_ece_high_acuity": high_b.ece,
                "mean_pred_high_acuity": pred_high,
                "empirical_high_acuity": emp_high,
                "high_acuity_bias": pred_high - emp_high,
            }
        )

    return pd.DataFrame(rows)


def wilson_ci(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float, float]:
    """Compute proportion and 95% Wilson score confidence interval.

    Why Wilson instead of Wald (p ± z*sqrt(p(1-p)/n)):
    For proportions near 0.90 and small subgroups (e.g., 65+_female with n≈38),
    the symmetric Wald interval can overshoot 1.0 and exhibits poor finite-sample
    coverage. Wilson score intervals stay strictly inside [0, 1] and maintain
    accurate nominal coverage even for small n.
    """
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * np.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    lower = float(max(0.0, center - half_width))
    upper = float(min(1.0, center + half_width))
    return (float(p_hat), lower, upper)


def format_metrics_table(metrics_by_name: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Format a mapping of model/calibrator names to metrics into a display DataFrame."""
    rows = []
    for name, m in metrics_by_name.items():
        rows.append(
            {
                "model": name,
                "acc": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "rec_low": m["recall_class_0"],
                "rec_med": m["recall_class_1"],
                "rec_high": m["recall_class_2"],
                "brier": m["brier_score"],
                "nll": m["log_loss"],
                "ece_top": m["top_label_ece"],
                "ece_ovr_high": m["ovr_ece_class_2"],
                "ece_ovr_macro": m["macro_ovr_ece"],
            }
        )
    return pd.DataFrame(rows)
