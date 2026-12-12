"""Manual split conformal prediction (LAC & APS), conditional coverage audit, and Mondrian fix.

Implemented strictly from scratch using NumPy/SciPy (NO MAPIE dependency).

Implements:
  - Step 3 (Split Conformal):
      * Exact finite-sample quantile formula: k = ceil((n + 1) * (1 - alpha)),
        level = k / n, threshold = k-th order statistic (or +inf if k > n).
      * Score 1 (LAC): s(x, y) = 1 - p(y | x). Minimises average set size when
        probabilities are calibrated, but can under-cover harder subgroups.
      * Score 2 (APS, Romano et al. 2020): cumulative sorted probability mass
        strictly preceding true class y (deterministic conservative variant,
        guaranteeing exact >= 1 - alpha coverage and strictly non-empty sets).
  - Step 4 (Conditional Coverage Audit):
      * Marginal and per-subgroup (age_band, sex, age_band x sex) empirical
        coverage with 95% Wilson CIs, average set size, and n < 200 flags.
  - Step 5 (Mondrian Group-Conditional Conformal Mitigation):
      * Computes separate finite-sample quantiles q_g per subgroup g, restoring
        group-conditional validity while explicitly quantifying its two costs:
        larger prediction sets and higher finite-sample Beta coverage variance
        for small groups (such as 65+_female with n_cal ≈ 29).

PITFALL GUARDRAILS:
  1. Never calibrate conformal quantiles on `train` or `val` (breaks exchangeability).
  2. Never report ONLY marginal coverage (~90% overall can hide ~70% coverage in
     high-risk minority subgroups!).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CONFORMAL_ALPHA,
    FIGURE_DPI,
    FIGURES_DIR,
    MIN_RELIABLE_SUBGROUP_N,
    N_CLASSES,
    PALETTE,
    RANDOM_SEED,
    TARGET_COLUMN,
    ensure_directories,
)
from src.data_generation import TriageSplits, load_or_generate_splits
from src.metrics import validate_probabilities, wilson_ci
from src.models_and_calibration import load_saved_probabilities

ScoreType = Literal["lac", "aps"]


# ---------------------------------------------------------------------------
# Exact finite-sample conformal quantile & analytical Beta variance helpers
# ---------------------------------------------------------------------------
def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float = CONFORMAL_ALPHA) -> float:
    """Compute the exact finite-sample split conformal quantile.

    Formula:
        k = ceil((n + 1) * (1 - alpha))
        q_level = k / n
        q_hat = k-th smallest value of `scores` (1-indexed), or +inf if k > n.

    WHY NOT np.quantile(..., method="higher")?
    NumPy's method="higher" indexes ceil(q * (n - 1)), which is off by one from
    the empirical-CDF order statistic s_(k) needed for the exact finite-sample
    guarantee P(Y_{n+1} in C(X_{n+1})) >= 1 - alpha. Indexing the sorted array
    at (k - 1) directly is exact and unambiguous.

    WHY round(..., 12) before ceil?
    Prevents IEEE-754 artifacts such as 10 * (1 - 0.3) = 7.000000000000001
    spuriously jumping from k=7 to k=8.
    """
    s = np.asarray(scores, dtype=float)
    assert s.ndim == 1 and len(s) > 0, "Calibration scores must be a non-empty 1D array."
    assert 0.0 < alpha < 1.0, f"alpha must lie strictly in (0, 1), got {alpha}"
    assert np.all(np.isfinite(s)), "Calibration scores contain NaN or infinite values."

    n = len(s)
    k = int(math.ceil(round((n + 1) * (1.0 - alpha), 12)))
    if k > n:
        # Finite sample is too small to certify 1 - alpha without returning full sets.
        return float(np.inf)
    if k <= 1:
        return float(np.min(s))

    sorted_scores = np.sort(s)
    return float(sorted_scores[k - 1])


def analytical_conformal_coverage_stats(n_cal: int, alpha: float = CONFORMAL_ALPHA) -> dict[str, float]:
    """Return exact finite-sample Beta distribution mean & SD of test coverage.

    Under exchangeability (and continuous scores), conditional on the calibration
    set of size n_cal, the true coverage probability of a future draw follows:
        Coverage | D_cal ~ Beta(k, n_cal + 1 - k),  where k = ceil((n_cal + 1)(1 - alpha))
    This quantifies why small calibration groups (like 65+_female, n_cal ≈ 29)
    experience much wider coverage variance under Mondrian conformal than large
    groups (n_cal ≈ 690).
    """
    k = int(math.ceil(round((n_cal + 1) * (1.0 - alpha), 12)))
    if k > n_cal:
        return {
            "n_cal": float(n_cal),
            "k": float(k),
            "effective_level": 1.0,
            "beta_mean_coverage": 1.0,
            "beta_sd_coverage": 0.0,
        }
    a = float(k)
    b = float(n_cal + 1 - k)
    mean = a / (a + b)
    var = (a * b) / (((a + b) ** 2) * (a + b + 1.0))
    return {
        "n_cal": float(n_cal),
        "k": float(k),
        "effective_level": float(k / n_cal),
        "beta_mean_coverage": float(mean),
        "beta_sd_coverage": float(math.sqrt(var)),
    }


# ---------------------------------------------------------------------------
# Nonconformity score functions (LAC and APS)
# ---------------------------------------------------------------------------
def compute_lac_score_matrix(probs: np.ndarray) -> np.ndarray:
    """Compute LAC nonconformity score s(x, c) = 1 - p(c | x) for every class c."""
    p = validate_probabilities(probs)
    return 1.0 - p


def compute_aps_score_matrix(
    probs: np.ndarray,
    randomized: bool = False,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Compute APS (Adaptive Prediction Sets) nonconformity scores for every class c.

    For each row x, sort probabilities descending: p_(1) >= p_(2) >= ... >= p_(K).
    Let S_(r-1) = sum_{j < r} p_(j) be the cumulative probability mass strictly
    preceding rank r (with S_(0) = 0).

    Deterministic (conservative, randomized=False):
        s_APS(x, c) = S_(rank(c) - 1)
    Randomized (Romano et al., 2020, randomized=True):
        s_APS(x, c) = S_(rank(c) - 1) + U_i * p_(rank(c)),  U_i ~ Uniform(0, 1)

    Exact duality check:
        y in C(x)  <=>  s_APS(x, y) <= q_hat
    And for deterministic APS, rank 1 always has score S_(0) = 0 <= q_hat,
    so prediction sets are GUARANTEED non-empty (|C(x)| >= 1) while adapting
    set size to the full probability vector's entropy.
    """
    p = validate_probabilities(probs)
    n, k_classes = p.shape

    # Descending sort along classes (stable mergesort for deterministic ties)
    order = np.argsort(-p, axis=1, kind="mergesort")
    sorted_p = np.take_along_axis(p, order, axis=1)

    # Cumulative mass strictly before each rank: [0, p_(1), p_(1)+p_(2), ...]
    cum_before_sorted = np.cumsum(sorted_p, axis=1) - sorted_p

    if randomized:
        rng = np.random.default_rng(seed)
        u = rng.random(size=(n, 1))
        scores_sorted = cum_before_sorted + u * sorted_p
    else:
        scores_sorted = cum_before_sorted

    # Unsort back to original class column indices [0, 1, ..., K-1]
    score_matrix = np.empty_like(scores_sorted)
    rows = np.arange(n)[:, None]
    score_matrix[rows, order] = scores_sorted
    return score_matrix


def compute_score_matrix(
    probs: np.ndarray,
    score_type: ScoreType = "lac",
    randomized_aps: bool = False,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Dispatch score matrix calculation for LAC or APS."""
    if score_type == "lac":
        return compute_lac_score_matrix(probs)
    if score_type == "aps":
        return compute_aps_score_matrix(probs, randomized=randomized_aps, seed=seed)
    raise ValueError(f"Unsupported score_type '{score_type}'. Choose 'lac' or 'aps'.")


# ---------------------------------------------------------------------------
# Manual Split Conformal & Mondrian Conformal Classifiers
# ---------------------------------------------------------------------------
class SplitConformalClassifier:
    """Standard pooled split conformal predictor (manual implementation)."""

    def __init__(
        self,
        alpha: float = CONFORMAL_ALPHA,
        score_type: ScoreType = "lac",
        randomized_aps: bool = False,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.alpha = alpha
        self.score_type: ScoreType = score_type
        self.randomized_aps = randomized_aps
        self.seed = seed
        self.q_hat_: float | None = None
        self.n_cal_: int = 0
        self.cal_scores_: np.ndarray | None = None

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "SplitConformalClassifier":
        """Compute finite-sample conformal quantile strictly on the calibration split."""
        y = np.asarray(y_cal, dtype=int)
        score_mat = compute_score_matrix(
            probs_cal,
            score_type=self.score_type,
            randomized_aps=self.randomized_aps,
            seed=self.seed,
        )
        cal_scores = score_mat[np.arange(len(y)), y]
        self.cal_scores_ = cal_scores
        self.n_cal_ = len(y)
        self.q_hat_ = finite_sample_conformal_quantile(cal_scores, alpha=self.alpha)
        return self

    def predict_sets(self, probs: np.ndarray, seed_offset: int = 1000) -> np.ndarray:
        """Return boolean prediction set matrix of shape (n, K): True means class included."""
        assert self.q_hat_ is not None, "Call fit() before predict_sets()."
        score_mat = compute_score_matrix(
            probs,
            score_type=self.score_type,
            randomized_aps=self.randomized_aps,
            seed=self.seed + seed_offset,
        )
        return score_mat <= (self.q_hat_ + 1e-12)


class MondrianConformalClassifier:
    """Group-conditional (Mondrian) split conformal predictor.

    Computes an independent finite-sample quantile q_g for each group g using
    only calibration points belonging to group g. Under within-group
    exchangeability, this achieves finite-sample conditional coverage:
        P(Y_{n+1} in C(X_{n+1}) | G_{n+1} = g) >= 1 - alpha   for EVERY group g.

    Governance note: Protected attributes are NEVER features of the base triage
    classifier; here `group` is used solely as a post-hoc safety calibration
    stratum. Any clinical deployment of group-indexed thresholds still requires
    institutional fairness and regulatory review.
    """

    def __init__(
        self,
        alpha: float = CONFORMAL_ALPHA,
        score_type: ScoreType = "lac",
        randomized_aps: bool = False,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.alpha = alpha
        self.score_type: ScoreType = score_type
        self.randomized_aps = randomized_aps
        self.seed = seed
        self.group_quantiles_: dict[str, float] = {}
        self.group_sizes_: dict[str, int] = {}
        self.group_beta_stats_: dict[str, dict[str, float]] = {}

    def fit(
        self,
        probs_cal: np.ndarray,
        y_cal: np.ndarray,
        groups_cal: np.ndarray,
    ) -> "MondrianConformalClassifier":
        """Fit one finite-sample quantile per calibration subgroup."""
        y = np.asarray(y_cal, dtype=int)
        g_arr = np.asarray(groups_cal, dtype=str)
        assert len(y) == len(g_arr), "y_cal and groups_cal must have equal length."

        score_mat = compute_score_matrix(
            probs_cal,
            score_type=self.score_type,
            randomized_aps=self.randomized_aps,
            seed=self.seed,
        )
        cal_scores = score_mat[np.arange(len(y)), y]

        self.group_quantiles_ = {}
        self.group_sizes_ = {}
        self.group_beta_stats_ = {}

        for grp in sorted(np.unique(g_arr)):
            mask = g_arr == grp
            grp_scores = cal_scores[mask]
            n_g = int(np.sum(mask))
            self.group_sizes_[str(grp)] = n_g
            self.group_quantiles_[str(grp)] = finite_sample_conformal_quantile(
                grp_scores, alpha=self.alpha
            )
            self.group_beta_stats_[str(grp)] = analytical_conformal_coverage_stats(
                n_g, alpha=self.alpha
            )
        return self

    def predict_sets(
        self,
        probs: np.ndarray,
        groups: np.ndarray,
        seed_offset: int = 2000,
    ) -> np.ndarray:
        """Build prediction sets using each patient's group-specific threshold q_g.

        Safety fallback: any unseen group at test time receives q_g = +inf
        (full set {0, 1, 2}), forcing safe clinician referral rather than guessing.
        """
        assert self.group_quantiles_, "Call fit() before predict_sets()."
        g_arr = np.asarray(groups, dtype=str)
        score_mat = compute_score_matrix(
            probs,
            score_type=self.score_type,
            randomized_aps=self.randomized_aps,
            seed=self.seed + seed_offset,
        )
        assert len(g_arr) == len(score_mat), "groups and probs must have equal length."

        thresholds = np.array(
            [self.group_quantiles_.get(str(g), float(np.inf)) for g in g_arr],
            dtype=float,
        )
        return score_mat <= (thresholds[:, None] + 1e-12)


# ---------------------------------------------------------------------------
# Coverage & set-size evaluation utilities (with 95% Wilson CIs)
# ---------------------------------------------------------------------------
def evaluate_prediction_sets(
    pred_sets: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Compute marginal coverage (with 95% Wilson CI), set size distribution, and empty rate."""
    sets = np.asarray(pred_sets, dtype=bool)
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    covered = sets[np.arange(n), y]
    sizes = sets.sum(axis=1)

    cov_rate, ci_lo, ci_hi = wilson_ci(int(np.sum(covered)), n)
    return {
        "n": float(n),
        "coverage": cov_rate,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "avg_set_size": float(np.mean(sizes)),
        "std_set_size": float(np.std(sizes)),
        "empty_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(sizes == 1)),
        "size_2_rate": float(np.mean(sizes == 2)),
        "size_3_rate": float(np.mean(sizes == 3)),
    }


def evaluate_conditional_coverage_table(
    df: pd.DataFrame,
    pred_sets: np.ndarray,
    group_col: str,
    target_coverage: float = 1.0 - CONFORMAL_ALPHA,
) -> pd.DataFrame:
    """Audit empirical coverage (with 95% Wilson CI) and set size per subgroup."""
    y_all = df[TARGET_COLUMN].to_numpy(dtype=int)
    sets = np.asarray(pred_sets, dtype=bool)
    rows: list[dict[str, Any]] = []

    for grp in sorted(df[group_col].unique()):
        mask = (df[group_col] == grp).to_numpy()
        stats = evaluate_prediction_sets(sets[mask], y_all[mask])
        n_grp = int(stats["n"])
        rows.append(
            {
                "group": str(grp),
                "n_test": n_grp,
                "flag_lt_200": n_grp < MIN_RELIABLE_SUBGROUP_N,
                "coverage": stats["coverage"],
                "ci_lower": stats["ci_lower"],
                "ci_upper": stats["ci_upper"],
                "gap_vs_target": stats["coverage"] - target_coverage,
                "ci_below_target": stats["ci_upper"] < target_coverage,
                "avg_set_size": stats["avg_set_size"],
                "singleton_rate": stats["singleton_rate"],
                "empty_rate": stats["empty_rate"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# End-to-end Part 3 runner
# ---------------------------------------------------------------------------
@dataclass
class Part3Results:
    """Container holding pooled (LAC & APS) and Mondrian conformal results."""

    alpha: float
    primary_model_key: str
    pooled_lac: SplitConformalClassifier
    pooled_aps: SplitConformalClassifier
    mondrian_lac: MondrianConformalClassifier
    mondrian_aps: MondrianConformalClassifier
    test_sets: dict[str, np.ndarray]
    marginal_summary: pd.DataFrame
    conditional_tables: dict[str, dict[str, pd.DataFrame]]  # method -> group_col -> df
    mondrian_variance_table: pd.DataFrame


def run_conformal_analysis(
    splits: TriageSplits,
    probabilities: dict[str, dict[str, np.ndarray]] | None = None,
    primary_model_key: str = "hgb_temp",
    alpha: float = CONFORMAL_ALPHA,
    save_artifacts: bool = True,
    out_dir: Path = ARTIFACTS_DIR,
) -> Part3Results:
    """Fit pooled & Mondrian conformal on `cal` and audit conditional coverage on `test`."""
    if probabilities is None:
        probabilities = load_saved_probabilities(out_dir=out_dir)

    p_cal = probabilities[primary_model_key]["cal"]
    p_test = probabilities[primary_model_key]["test"]
    y_cal = splits.cal[TARGET_COLUMN].to_numpy(dtype=int)
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=int)
    g_cal = splits.cal["subgroup"].to_numpy(dtype=str)
    g_test = splits.test["subgroup"].to_numpy(dtype=str)

    # Step 3: Pooled Split Conformal (LAC and APS)
    pooled_lac = SplitConformalClassifier(alpha=alpha, score_type="lac", seed=RANDOM_SEED)
    pooled_lac.fit(p_cal, y_cal)

    pooled_aps = SplitConformalClassifier(
        alpha=alpha, score_type="aps", randomized_aps=False, seed=RANDOM_SEED
    )
    pooled_aps.fit(p_cal, y_cal)

    # Step 5: Group-Conditional (Mondrian) Conformal on age_band x sex intersections
    mondrian_lac = MondrianConformalClassifier(alpha=alpha, score_type="lac", seed=RANDOM_SEED)
    mondrian_lac.fit(p_cal, y_cal, g_cal)

    mondrian_aps = MondrianConformalClassifier(
        alpha=alpha, score_type="aps", randomized_aps=False, seed=RANDOM_SEED
    )
    mondrian_aps.fit(p_cal, y_cal, g_cal)

    test_sets = {
        "pooled_lac": pooled_lac.predict_sets(p_test),
        "pooled_aps": pooled_aps.predict_sets(p_test),
        "mondrian_lac": mondrian_lac.predict_sets(p_test, g_test),
        "mondrian_aps": mondrian_aps.predict_sets(p_test, g_test),
    }

    # Marginal summary table comparing LAC, APS, Mondrian LAC, Mondrian APS
    marginal_rows = []
    for method_name, sets in test_sets.items():
        stats = evaluate_prediction_sets(sets, y_test)
        row: dict[str, Any] = {"method": method_name, **stats}
        if method_name == "pooled_lac":
            row["q_hat"] = float(pooled_lac.q_hat_)
        elif method_name == "pooled_aps":
            row["q_hat"] = float(pooled_aps.q_hat_)
        else:
            row["q_hat"] = float("nan")  # Group-specific thresholds
        marginal_rows.append(row)
    marginal_summary = pd.DataFrame(marginal_rows)

    # Step 4 & 5: Conditional coverage tables per group dimension
    conditional_tables: dict[str, dict[str, pd.DataFrame]] = {}
    for method_name, sets in test_sets.items():
        conditional_tables[method_name] = {
            col: evaluate_conditional_coverage_table(
                splits.test, sets, group_col=col, target_coverage=1.0 - alpha
            )
            for col in ("age_band", "sex", "subgroup")
        }

    # Analytical Beta variance & per-group quantile table for Mondrian LAC
    var_rows = []
    for grp, q_val in mondrian_lac.group_quantiles_.items():
        bstats = mondrian_lac.group_beta_stats_[grp]
        var_rows.append(
            {
                "subgroup": grp,
                "n_cal": int(bstats["n_cal"]),
                "k_order_stat": int(bstats["k"]),
                "effective_quantile_level": bstats["effective_level"],
                "q_hat_mondrian_lac": q_val,
                "q_hat_pooled_lac": float(pooled_lac.q_hat_),
                "beta_mean_coverage": bstats["beta_mean_coverage"],
                "beta_sd_coverage": bstats["beta_sd_coverage"],
                "flag_cal_lt_200": int(bstats["n_cal"]) < MIN_RELIABLE_SUBGROUP_N,
            }
        )
    mondrian_variance_table = pd.DataFrame(var_rows)

    results = Part3Results(
        alpha=alpha,
        primary_model_key=primary_model_key,
        pooled_lac=pooled_lac,
        pooled_aps=pooled_aps,
        mondrian_lac=mondrian_lac,
        mondrian_aps=mondrian_aps,
        test_sets=test_sets,
        marginal_summary=marginal_summary,
        conditional_tables=conditional_tables,
        mondrian_variance_table=mondrian_variance_table,
    )

    if save_artifacts:
        _save_part3_artifacts(results, out_dir=out_dir)

    return results


def _save_part3_artifacts(results: Part3Results, out_dir: Path = ARTIFACTS_DIR) -> None:
    """Persist conformal sets (.npz) and audit tables (.json) for Parts 4-5."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "part3_conformal_sets.npz",
        **{f"test_sets__{k}": v for k, v in results.test_sets.items()},
    )
    payload = {
        "alpha": results.alpha,
        "target_coverage": 1.0 - results.alpha,
        "primary_model_key": results.primary_model_key,
        "pooled_lac_q_hat": results.pooled_lac.q_hat_,
        "pooled_aps_q_hat": results.pooled_aps.q_hat_,
        "marginal_summary": results.marginal_summary.to_dict(orient="records"),
        "mondrian_lac_group_diagnostics": results.mondrian_variance_table.to_dict(orient="records"),
        "conditional_coverage_test": {
            method: {dim: df.to_dict(orient="records") for dim, df in dims.items()}
            for method, dims in results.conditional_tables.items()
        },
    }
    (out_dir / "part3_conformal_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Plotting functions (200 dpi, Wilson CIs, 90% target line, consistent palette)
# ---------------------------------------------------------------------------
def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, color=PALETTE["muted"])


def plot_conditional_coverage_bar_chart(
    results: Part3Results,
    out_path: Path = FIGURES_DIR / "fig04_conditional_coverage_and_set_size.png",
) -> Path:
    """Figure 4: Pooled split conformal (LAC & APS) conditional coverage with 95% Wilson CIs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target = 1.0 - results.alpha

    df_lac = results.conditional_tables["pooled_lac"]["subgroup"]
    df_aps = results.conditional_tables["pooled_aps"]["subgroup"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=FIGURE_DPI)
    fig.suptitle(
        f"Pooled Split Conformal Audit by Subgroup (Target Coverage = {target*100:.0f}%, 95% Wilson CIs)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )

    x = np.arange(len(df_lac))
    width = 0.36
    x_labels = [
        f"{row.group}\n(n={row.n_test}{'*' if row.flag_lt_200 else ''})"
        for row in df_lac.itertuples()
    ]

    # Left panel: Conditional coverage with 95% Wilson CIs
    ax = axes[0]
    err_lac = np.vstack(
        [df_lac["coverage"] - df_lac["ci_lower"], df_lac["ci_upper"] - df_lac["coverage"]]
    )
    err_aps = np.vstack(
        [df_aps["coverage"] - df_aps["ci_lower"], df_aps["ci_upper"] - df_aps["coverage"]]
    )

    b_lac = ax.bar(
        x - width / 2,
        df_lac["coverage"] * 100.0,
        width,
        yerr=err_lac * 100.0,
        capsize=4,
        color=PALETTE["navy"],
        label="Pooled LAC (1 - p(y))",
        error_kw={"elinewidth": 1.2, "ecolor": PALETTE["slate"]},
    )
    b_aps = ax.bar(
        x + width / 2,
        df_aps["coverage"] * 100.0,
        width,
        yerr=err_aps * 100.0,
        capsize=4,
        color=PALETTE["teal"],
        label="Pooled APS (cumulative)",
        error_kw={"elinewidth": 1.2, "ecolor": PALETTE["slate"]},
    )

    for idx, flag in enumerate(df_lac["flag_lt_200"]):
        if flag:
            b_lac[idx].set_facecolor(PALETTE["crimson"])
            b_lac[idx].set_hatch("//")
            b_aps[idx].set_facecolor(PALETTE["amber"])
            b_aps[idx].set_hatch("//")

    ax.axhline(
        target * 100.0,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.6,
        label=f"{target*100:.0f}% Nominal Target",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylim(40.0, 103.0)
    ax.set_ylabel("Empirical Test Coverage (%)", fontsize=9.5)
    ax.set_title("Subgroup Conditional Coverage (* hatched: n < 200)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white")
    _style_axis(ax)

    # Right panel: Average prediction set size per subgroup
    ax2 = axes[1]
    s_lac = ax2.bar(
        x - width / 2, df_lac["avg_set_size"], width, color=PALETTE["navy"], label="Pooled LAC"
    )
    s_aps = ax2.bar(
        x + width / 2, df_aps["avg_set_size"], width, color=PALETTE["teal"], label="Pooled APS"
    )
    for bars in (s_lac, s_aps):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.5)
    ax2.set_ylim(0.0, 3.1)
    ax2.set_ylabel("Average Prediction Set Size (1 to 3 classes)", fontsize=9.5)
    ax2.set_title("Subgroup Average Set Size: LAC vs APS", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    _style_axis(ax2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_mondrian_mitigation_comparison(
    results: Part3Results,
    out_path: Path = FIGURES_DIR / "fig05_mondrian_vs_pooled_comparison.png",
) -> Path:
    """Figure 5: Pooled LAC vs Mondrian LAC showing coverage recovery and set-size cost."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target = 1.0 - results.alpha

    df_pool = results.conditional_tables["pooled_lac"]["subgroup"]
    df_mond = results.conditional_tables["mondrian_lac"]["subgroup"]
    df_var = results.mondrian_variance_table.set_index("subgroup")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=FIGURE_DPI)
    fig.suptitle(
        "Mitigation: Pooled vs Group-Conditional (Mondrian) Conformal (LAC Score, alpha = 0.10)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )

    x = np.arange(len(df_pool))
    width = 0.36
    x_labels = [
        f"{row.group}\n(n_cal={int(df_var.loc[row.group, 'n_cal'])}, n_test={row.n_test})"
        for row in df_pool.itertuples()
    ]

    # Left: Coverage recovery with 95% Wilson CIs
    ax = axes[0]
    err_pool = np.vstack(
        [df_pool["coverage"] - df_pool["ci_lower"], df_pool["ci_upper"] - df_pool["coverage"]]
    )
    err_mond = np.vstack(
        [df_mond["coverage"] - df_mond["ci_lower"], df_mond["ci_upper"] - df_mond["coverage"]]
    )
    ax.bar(
        x - width / 2,
        df_pool["coverage"] * 100.0,
        width,
        yerr=err_pool * 100.0,
        capsize=4,
        color=PALETTE["slate"],
        label="Pooled Split Conformal (LAC)",
        error_kw={"elinewidth": 1.2, "ecolor": "#1E293B"},
    )
    b_m = ax.bar(
        x + width / 2,
        df_mond["coverage"] * 100.0,
        width,
        yerr=err_mond * 100.0,
        capsize=4,
        color=PALETTE["teal"],
        label="Mondrian Conformal (LAC)",
        error_kw={"elinewidth": 1.2, "ecolor": "#1E293B"},
    )
    for idx, flag in enumerate(df_mond["flag_lt_200"]):
        if flag:
            b_m[idx].set_hatch("//")

    ax.axhline(
        target * 100.0,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=1.6,
        label=f"{target*100:.0f}% Nominal Target",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=7.8)
    ax.set_ylim(45.0, 104.0)
    ax.set_ylabel("Empirical Test Coverage (%)", fontsize=9.5)
    ax.set_title("Subgroup Coverage Recovery (95% Wilson CIs)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white")
    _style_axis(ax)

    # Right: Cost of Mondrian — Average Set Size & Finite-Sample Beta SD
    ax2 = axes[1]
    b1 = ax2.bar(
        x - width / 2, df_pool["avg_set_size"], width, color=PALETTE["slate"], label="Pooled LAC Set Size"
    )
    b2 = ax2.bar(
        x + width / 2, df_mond["avg_set_size"], width, color=PALETTE["amber"], label="Mondrian LAC Set Size"
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    # Annotate theoretical finite-sample Beta SD on the small subgroup bar
    small_idx = int(np.where(df_mond["group"].to_numpy() == "65+_female")[0][0])
    small_sd = df_var.loc["65+_female", "beta_sd_coverage"] * 100.0
    small_h = float(df_mond.loc[small_idx, "avg_set_size"])
    ax2.annotate(
        f"Small-group cost:\nLarger sets + wide\nBeta SD ≈ ±{small_sd:.1f} pp",
        xy=(small_idx + width / 2, small_h),
        xytext=(max(0, small_idx - 2.1), min(2.85, small_h + 0.42)),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.3),
        fontsize=8.2,
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PALETTE["crimson"], alpha=0.9),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=7.8)
    ax2.set_ylim(0.0, 3.15)
    ax2.set_ylabel("Average Prediction Set Size (1 to 3 classes)", fontsize=9.5)
    ax2.set_title("Efficiency & Variance Cost of Mondrian Conformal", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")
    _style_axis(ax2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_part3_summary(results: Part3Results) -> None:
    """Print marginal, subgroup conditional, and Mondrian diagnostic tables."""
    sep = "=" * 98
    print(sep)
    print(
        f"PART 3 — SPLIT CONFORMAL, CONDITIONAL COVERAGE & MONDRIAN FIX "
        f"(Model: {results.primary_model_key}, alpha={results.alpha:.2f})"
    )
    print(sep)

    print("1. MARGINAL TEST PERFORMANCE (Pooled vs Mondrian, LAC vs APS)")
    print(results.marginal_summary.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print()

    print("2. CONDITIONAL COVERAGE BY SUBGROUP — POOLED LAC (Target = 90.0%)")
    for dim in ("age_band", "sex", "subgroup"):
        print(f"\n   [Pooled LAC grouped by {dim}]")
        print(
            results.conditional_tables["pooled_lac"][dim].to_string(
                index=False, float_format=lambda x: f"{x:0.4f}"
            )
        )

    print("\n3. MITIGATION — MONDRIAN LAC CONDITIONAL COVERAGE BY INTERSECTION")
    print(
        results.conditional_tables["mondrian_lac"]["subgroup"].to_string(
            index=False, float_format=lambda x: f"{x:0.4f}"
        )
    )

    print("\n4. MONDRIAN CALIBRATION DIAGNOSTICS (Quantiles & Analytical Finite-Sample Beta SD)")
    print(results.mondrian_variance_table.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print(sep)


if __name__ == "__main__":
    ensure_directories()
    triage_splits = load_or_generate_splits()
    part3_res = run_conformal_analysis(triage_splits, save_artifacts=True)
    print_part3_summary(part3_res)

    p4 = plot_conditional_coverage_bar_chart(part3_res)
    p5 = plot_mondrian_mitigation_comparison(part3_res)
    print(f"\nSaved Part 3 figures:\n  - {p4}\n  - {p5}")
