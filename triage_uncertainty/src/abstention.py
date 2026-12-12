"""Conformal abstention policies, safety curve sweeps, and clinical cost-model optimisation.

Implements Step 6:
  1. Discrete set-size abstention rules at fixed alpha=0.10:
       - Abstain if |C(x)| > k for k in {0, 1, 2, 3} (note: empty sets |C(x)| == 0
         are ALWAYS treated as abstain/refer because zero plausible labels indicate
         severe ambiguity or out-of-distribution physiology).
       - Note that k=1 is exact "abstain if set contains more than one label"
         (auto-triage ONLY conformal singletons).
  2. Continuous operating-point sweep over conformal alpha in [0.01, 0.40] using
     the singleton abstention rule (for both Pooled LAC and Mondrian LAC), plotting:
       - Referral (abstention) rate
       - Error rate on non-abstained (auto-triaged) cases
       - High-acuity-to-low-acuity auto-misclassification rate (overall & conditional
         on true High Acuity)
  3. Asymmetric clinical expected-cost model parameterised by cost ratio
     R = C_miss / C_ref:
       - Referral cost = C_ref (normalised to 1.0)
       - Catastrophic auto-miss (true High -> predicted Low) = R * C_ref
       - Moderate urgent under-triage (true High -> predicted Medium) = 0.35 * R * C_ref
       - Routine non-urgent auto-error (true Low/Med misclassified) = 0.50 * C_ref
       - Correct auto-triage = 0.0
     Operating point alpha*(R) is selected STRICTLY on `val` (using conformal
     quantiles fit strictly on `cal`) and evaluated on the untouched `test` split.
  4. Sensitivity analysis across cost ratios R in [2, 200] (highlighted at 5, 10,
     20, 50, 100), including break-even vs 100% human triage.

PITFALL GUARDRAILS:
  - Never tune abstention thresholds purely to hit a referral-rate target (e.g.
    "refer <= 20%") without inspecting the High-Acuity-to-Low-Acuity miss rate.
  - Never pick alpha*(R) by minimising cost on the test set (selection optimism);
    fit quantiles on `cal`, pick alpha*(R) on `val`, and report final metrics on `test`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CONFORMAL_ALPHA,
    COST_RATIO_GRID,
    DEFAULT_COST_RATIO,
    FIGURE_DPI,
    FIGURES_DIR,
    PALETTE,
    RANDOM_SEED,
    TARGET_COLUMN,
    ensure_directories,
)
from src.conformal import (
    MondrianConformalClassifier,
    SplitConformalClassifier,
    run_conformal_analysis,
)
from src.data_generation import TriageSplits, load_or_generate_splits
from src.models_and_calibration import load_saved_probabilities

# Default sweep grid of conformal miscoverage levels alpha
ALPHA_SWEEP_GRID: np.ndarray = np.round(np.linspace(0.01, 0.40, 40), 4)
SENSITIVITY_COST_RATIOS: tuple[float, ...] = (
    2.0,
    3.0,
    5.0,
    7.5,
    10.0,
    15.0,
    20.0,
    30.0,
    50.0,
    75.0,
    100.0,
    150.0,
    200.0,
)


@dataclass(frozen=True)
class CostModelConfig:
    """Asymmetric clinical triage cost parameters (in units of C_ref = 1.0)."""

    c_ref: float = 1.0
    cost_ratio: float = DEFAULT_COST_RATIO  # R = C_miss / C_ref
    medium_miss_weight: float = 0.35  # High -> Medium auto-under-triage fraction of C_miss
    minor_error_cost: float = 0.50  # Non-urgent auto-error cost (in C_ref units)

    @property
    def c_miss(self) -> float:
        return self.cost_ratio * self.c_ref


# ---------------------------------------------------------------------------
# Core abstention decisions, safety metrics, and expected cost
# ---------------------------------------------------------------------------
def build_abstention_decisions(
    pred_sets: np.ndarray,
    probs: np.ndarray,
    max_auto_set_size: int = 1,
    abstain_on_empty: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert conformal prediction sets into (abstain_mask, auto_pred_class).

    Parameters
    ----------
    pred_sets : np.ndarray of bool, shape (n, K)
        Conformal prediction set membership matrix.
    probs : np.ndarray of float, shape (n, K)
        Calibrated class probabilities used to pick the highest-probability
        label *inside* the conformal set when max_auto_set_size >= 2.
    max_auto_set_size : int
        Auto-triage when 1 <= |C(x)| <= max_auto_set_size; abstain when |C(x)| > k.
        Setting k=1 implements "abstain if set contains more than one label".
        Setting k=0 abstains on all patients (100% clinician referral).
    abstain_on_empty : bool
        If True (clinical safety default), empty sets |C(x)| == 0 always refer.

    Returns
    -------
    abstain : np.ndarray of bool, shape (n,)
    y_hat : np.ndarray of int, shape (n,)
        Predicted class for non-abstained cases (equals argmax probability among
        included labels, or global argmax when set is empty).
    """
    sets = np.asarray(pred_sets, dtype=bool)
    p = np.asarray(probs, dtype=float)
    sizes = sets.sum(axis=1)

    if max_auto_set_size <= 0:
        abstain = np.ones(len(sizes), dtype=bool)
    else:
        abstain = sizes > max_auto_set_size
        if abstain_on_empty:
            abstain = abstain | (sizes == 0)

    # For non-abstained cases, pick argmax probability restricted to labels in C(x)
    masked_p = np.where(sets, p, -1.0)
    fallback_pred = np.argmax(p, axis=1)
    y_hat = np.where(sizes > 0, np.argmax(masked_p, axis=1), fallback_pred).astype(int)
    return abstain, y_hat


def compute_abstention_metrics(
    y_true: np.ndarray,
    abstain: np.ndarray,
    y_hat: np.ndarray,
    cost_cfg: CostModelConfig = CostModelConfig(),
) -> dict[str, float]:
    """Compute referral rate, selective error, high-acuity miss rates, and expected cost."""
    y = np.asarray(y_true, dtype=int)
    abs_mask = np.asarray(abstain, dtype=bool)
    auto_mask = ~abs_mask
    pred = np.asarray(y_hat, dtype=int)

    n = len(y)
    n_ref = int(np.sum(abs_mask))
    n_auto = int(np.sum(auto_mask))
    n_true_high = int(np.sum(y == 2))

    referral_rate = float(n_ref / n) if n > 0 else float("nan")

    # Error rate strictly among non-abstained (auto-triaged) patients
    auto_errors = auto_mask & (pred != y)
    selective_error_rate = float(np.sum(auto_errors) / n_auto) if n_auto > 0 else float("nan")

    # Catastrophic failure: High acuity (2) auto-misclassified as Low acuity (0)
    high_to_low = auto_mask & (y == 2) & (pred == 0)
    high_to_med = auto_mask & (y == 2) & (pred == 1)
    high_missed_any = high_to_low | high_to_med
    minor_errors = auto_mask & (y != 2) & (pred != y)

    high_to_low_overall = float(np.sum(high_to_low) / n) if n > 0 else float("nan")
    high_to_low_given_high = (
        float(np.sum(high_to_low) / n_true_high) if n_true_high > 0 else float("nan")
    )
    high_missed_any_given_high = (
        float(np.sum(high_missed_any) / n_true_high) if n_true_high > 0 else float("nan")
    )

    # Expected clinical cost per patient (in units of C_ref = 1.0)
    per_patient_cost = np.zeros(n, dtype=float)
    per_patient_cost[abs_mask] = cost_cfg.c_ref
    per_patient_cost[high_to_low] = cost_cfg.c_miss
    per_patient_cost[high_to_med] = cost_cfg.medium_miss_weight * cost_cfg.c_miss
    per_patient_cost[minor_errors] = cost_cfg.minor_error_cost * cost_cfg.c_ref

    expected_cost = float(np.mean(per_patient_cost))

    return {
        "n": float(n),
        "n_referred": float(n_ref),
        "n_auto": float(n_auto),
        "referral_rate": referral_rate,
        "selective_error_rate": selective_error_rate,
        "overall_auto_error_rate": float(np.sum(auto_errors) / n),
        "high_to_low_count": float(np.sum(high_to_low)),
        "high_to_low_overall_rate": high_to_low_overall,
        "high_to_low_given_high_rate": high_to_low_given_high,
        "high_missed_any_given_high_rate": high_missed_any_given_high,
        "expected_cost": expected_cost,
    }


def evaluate_discrete_k_policies(
    pred_sets: np.ndarray,
    probs: np.ndarray,
    y_true: np.ndarray,
    cost_cfg: CostModelConfig = CostModelConfig(),
) -> pd.DataFrame:
    """Compare discrete abstention rules: abstain if |C(x)| > k for k in {0, 1, 2, 3}.

    k=1 corresponds directly to "abstain if set contains more than one label"
    (plus empty sets safely referred).
    """
    rule_names = {
        0: "k=0 (Always refer / 100% clinician)",
        1: "k=1 (Abstain if >1 label or empty)",
        2: "k=2 (Abstain only if all 3 labels)",
        3: "k=3 (Never abstain / full automation)",
    }
    rows = []
    for k in (0, 1, 2, 3):
        abstain, y_hat = build_abstention_decisions(
            pred_sets,
            probs,
            max_auto_set_size=k,
            abstain_on_empty=(k < 3),
        )
        metrics = compute_abstention_metrics(y_true, abstain, y_hat, cost_cfg=cost_cfg)
        rows.append({"k": k, "rule": rule_names[k], **metrics})
    return pd.DataFrame(rows)


def sweep_conformal_abstention(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    groups_cal: np.ndarray,
    probs_eval: np.ndarray,
    y_eval: np.ndarray,
    groups_eval: np.ndarray,
    alpha_grid: np.ndarray = ALPHA_SWEEP_GRID,
    method: str = "mondrian_lac",
    cost_cfg: CostModelConfig = CostModelConfig(),
) -> pd.DataFrame:
    """Sweep conformal alpha under the singleton rule ('abstain if |C_alpha(x)| != 1').

    Why sweep alpha instead of only k in {0, 1, 2, 3}?
    With 3 triage classes, discrete k gives only 4 coarse points. Sweeping the
    conformal miscoverage level alpha (calibrated strictly on `cal`) generates a
    smooth, theoretically grounded safety-vs-workload frontier where every point
    auto-triages ONLY conformal singletons and refers all multi-label sets.
    """
    rows = []
    for alpha in alpha_grid:
        a = float(alpha)
        if method == "pooled_lac":
            cp = SplitConformalClassifier(alpha=a, score_type="lac", seed=RANDOM_SEED)
            cp.fit(probs_cal, y_cal)
            sets = cp.predict_sets(probs_eval)
        elif method == "mondrian_lac":
            cp_m = MondrianConformalClassifier(alpha=a, score_type="lac", seed=RANDOM_SEED)
            cp_m.fit(probs_cal, y_cal, groups_cal)
            sets = cp_m.predict_sets(probs_eval, groups_eval)
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'pooled_lac' or 'mondrian_lac'.")

        abstain, y_hat = build_abstention_decisions(
            sets, probs_eval, max_auto_set_size=1, abstain_on_empty=True
        )
        m = compute_abstention_metrics(y_eval, abstain, y_hat, cost_cfg=cost_cfg)
        m["alpha"] = a
        m["target_coverage"] = 1.0 - a
        m["avg_set_size"] = float(np.mean(sets.sum(axis=1)))
        rows.append(m)

    # Also include the two boundary anchors: full automation (never abstain) & always refer
    df_sweep = pd.DataFrame(rows)
    return df_sweep


def select_optimal_operating_points(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    groups_cal: np.ndarray,
    probs_val: np.ndarray,
    y_val: np.ndarray,
    groups_val: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    groups_test: np.ndarray,
    method: str = "mondrian_lac",
    alpha_grid: np.ndarray = ALPHA_SWEEP_GRID,
    cost_ratios: tuple[float, ...] = SENSITIVITY_COST_RATIOS,
) -> tuple[pd.DataFrame, dict[float, pd.DataFrame]]:
    """Select cost-minimising alpha*(R) on `val` and evaluate strictly on `test`.

    Why select on `val` rather than `test`?
    Selecting alpha*(R) directly on `test` introduces threshold-selection bias.
    Here, conformal quantiles are fit on `cal`, expected cost is minimised on
    `val` (including the 100%-referral option at cost=1.0), and realised safety
    and cost metrics are audited strictly on `test`.
    """
    # Precompute prediction sets on val and test once for every alpha in grid
    val_decisions: list[tuple[float, np.ndarray, np.ndarray]] = []
    test_decisions: list[tuple[float, np.ndarray, np.ndarray]] = []

    for alpha in alpha_grid:
        a = float(alpha)
        if method == "pooled_lac":
            cp = SplitConformalClassifier(alpha=a, score_type="lac", seed=RANDOM_SEED)
            cp.fit(probs_cal, y_cal)
            s_val = cp.predict_sets(probs_val)
            s_test = cp.predict_sets(probs_test)
        else:
            cp_m = MondrianConformalClassifier(alpha=a, score_type="lac", seed=RANDOM_SEED)
            cp_m.fit(probs_cal, y_cal, groups_cal)
            s_val = cp_m.predict_sets(probs_val, groups_val)
            s_test = cp_m.predict_sets(probs_test, groups_test)

        val_decisions.append((a, *build_abstention_decisions(s_val, probs_val, max_auto_set_size=1)))
        test_decisions.append((a, *build_abstention_decisions(s_test, probs_test, max_auto_set_size=1)))

    # Add the two extreme clinical policies: alpha=0.0 (always refer) and alpha=1.0 (never refer)
    val_always_ref = (0.0, np.ones(len(y_val), dtype=bool), np.argmax(probs_val, axis=1))
    test_always_ref = (0.0, np.ones(len(y_test), dtype=bool), np.argmax(probs_test, axis=1))
    val_never_ref = (1.0, np.zeros(len(y_val), dtype=bool), np.argmax(probs_val, axis=1))
    test_never_ref = (1.0, np.zeros(len(y_test), dtype=bool), np.argmax(probs_test, axis=1))

    all_val_candidates = [val_always_ref] + val_decisions + [val_never_ref]
    all_test_candidates = [test_always_ref] + test_decisions + [test_never_ref]

    sensitivity_rows = []
    cost_curves_test: dict[float, pd.DataFrame] = {}

    for ratio in cost_ratios:
        cfg = CostModelConfig(cost_ratio=float(ratio))

        # 1. Pick optimal operating point STRICTLY on `val`
        best_idx = 0
        best_val_cost = float("inf")
        for idx, (a, abs_v, pred_v) in enumerate(all_val_candidates):
            m_v = compute_abstention_metrics(y_val, abs_v, pred_v, cost_cfg=cfg)
            if m_v["expected_cost"] < best_val_cost:
                best_val_cost = m_v["expected_cost"]
                best_idx = idx

        # 2. Evaluate the selected operating point on untouched `test`
        opt_alpha, abs_t, pred_t = all_test_candidates[best_idx]
        m_test = compute_abstention_metrics(y_test, abs_t, pred_t, cost_cfg=cfg)

        # Also evaluate test cost of full automation (never refer) for comparison
        m_never_t = compute_abstention_metrics(
            y_test, test_never_ref[1], test_never_ref[2], cost_cfg=cfg
        )

        policy_label = (
            "Always refer (100% clinician)"
            if opt_alpha == 0.0
            else (
                "Full automation (0% refer)"
                if opt_alpha == 1.0
                else f"Conformal singleton (alpha={opt_alpha:.2f})"
            )
        )
        sensitivity_rows.append(
            {
                "cost_ratio": float(ratio),
                "selected_alpha_val": opt_alpha,
                "policy_label": policy_label,
                "val_expected_cost": best_val_cost,
                "test_expected_cost": m_test["expected_cost"],
                "test_cost_full_automation": m_never_t["expected_cost"],
                "test_cost_always_refer": cfg.c_ref,
                "test_cost_savings_vs_auto": m_never_t["expected_cost"] - m_test["expected_cost"],
                "test_referral_rate": m_test["referral_rate"],
                "test_selective_error_rate": m_test["selective_error_rate"],
                "test_high_to_low_overall": m_test["high_to_low_overall_rate"],
                "test_high_to_low_given_high": m_test["high_to_low_given_high_rate"],
                "test_high_missed_any_given_high": m_test["high_missed_any_given_high_rate"],
            }
        )

        # Store full test cost curve over alpha_grid for key cost ratios
        if ratio in COST_RATIO_GRID:
            curve_rows = []
            for a, abs_c, pred_c in test_decisions:
                mc = compute_abstention_metrics(y_test, abs_c, pred_c, cost_cfg=cfg)
                curve_rows.append({"alpha": a, **mc})
            cost_curves_test[float(ratio)] = pd.DataFrame(curve_rows)

    return pd.DataFrame(sensitivity_rows), cost_curves_test


# ---------------------------------------------------------------------------
# End-to-end Part 4 runner
# ---------------------------------------------------------------------------
@dataclass
class Part4Results:
    """Container for discrete k-rules, sweep curves, and cost-sensitivity tables."""

    primary_model_key: str
    discrete_k_pooled_lac: pd.DataFrame
    discrete_k_mondrian_lac: pd.DataFrame
    sweep_pooled_lac_test: pd.DataFrame
    sweep_mondrian_lac_test: pd.DataFrame
    sensitivity_mondrian_lac: pd.DataFrame
    sensitivity_pooled_lac: pd.DataFrame
    cost_curves_mondrian_test: dict[float, pd.DataFrame]
    recommended_point: dict[str, Any]
    subgroup_abstention_at_recommended: pd.DataFrame


def run_abstention_and_cost_analysis(
    splits: TriageSplits,
    probabilities: dict[str, dict[str, np.ndarray]] | None = None,
    primary_model_key: str = "hgb_temp",
    save_artifacts: bool = True,
    out_dir: Path = ARTIFACTS_DIR,
) -> Part4Results:
    """Run discrete set-size rules, continuous alpha sweeps, and clinical cost optimisation."""
    if probabilities is None:
        probabilities = load_saved_probabilities(out_dir=out_dir)

    p_val = probabilities[primary_model_key]["val"]
    p_cal = probabilities[primary_model_key]["cal"]
    p_test = probabilities[primary_model_key]["test"]

    y_val = splits.val[TARGET_COLUMN].to_numpy(dtype=int)
    y_cal = splits.cal[TARGET_COLUMN].to_numpy(dtype=int)
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=int)

    g_val = splits.val["subgroup"].to_numpy(dtype=str)
    g_cal = splits.cal["subgroup"].to_numpy(dtype=str)
    g_test = splits.test["subgroup"].to_numpy(dtype=str)

    default_cfg = CostModelConfig(cost_ratio=DEFAULT_COST_RATIO)

    # 1. Discrete k-rules at fixed alpha = 0.10
    p3 = run_conformal_analysis(
        splits,
        probabilities=probabilities,
        primary_model_key=primary_model_key,
        alpha=CONFORMAL_ALPHA,
        save_artifacts=False,
        out_dir=out_dir,
    )
    discrete_k_pooled = evaluate_discrete_k_policies(
        p3.test_sets["pooled_lac"], p_test, y_test, cost_cfg=default_cfg
    )
    discrete_k_mondrian = evaluate_discrete_k_policies(
        p3.test_sets["mondrian_lac"], p_test, y_test, cost_cfg=default_cfg
    )

    # 2. Continuous alpha sweep on test (for plotting the 3 safety curves)
    sweep_pooled = sweep_conformal_abstention(
        p_cal, y_cal, g_cal, p_test, y_test, g_test, method="pooled_lac", cost_cfg=default_cfg
    )
    sweep_mondrian = sweep_conformal_abstention(
        p_cal, y_cal, g_cal, p_test, y_test, g_test, method="mondrian_lac", cost_cfg=default_cfg
    )

    # 3. Cost-model operating point selection (selected on val, audited on test)
    sens_mondrian, cost_curves_mondrian = select_optimal_operating_points(
        p_cal, y_cal, g_cal, p_val, y_val, g_val, p_test, y_test, g_test, method="mondrian_lac"
    )
    sens_pooled, _ = select_optimal_operating_points(
        p_cal, y_cal, g_cal, p_val, y_val, g_val, p_test, y_test, g_test, method="pooled_lac"
    )

    # Extract recommended operating point at default clinical cost ratio R = 20
    rec_row = sens_mondrian.loc[
        sens_mondrian["cost_ratio"] == DEFAULT_COST_RATIO
    ].iloc[0].to_dict()

    # Audit subgroup-level referral & miss rates at the recommended operating point
    opt_alpha = float(rec_row["selected_alpha_val"])
    if opt_alpha == 0.0:
        rec_abstain = np.ones(len(y_test), dtype=bool)
        rec_pred = np.argmax(p_test, axis=1)
    elif opt_alpha == 1.0:
        rec_abstain = np.zeros(len(y_test), dtype=bool)
        rec_pred = np.argmax(p_test, axis=1)
    else:
        cp_rec = MondrianConformalClassifier(alpha=opt_alpha, score_type="lac", seed=RANDOM_SEED)
        cp_rec.fit(p_cal, y_cal, g_cal)
        rec_sets = cp_rec.predict_sets(p_test, g_test)
        rec_abstain, rec_pred = build_abstention_decisions(rec_sets, p_test, max_auto_set_size=1)

    sub_rows = []
    for grp in sorted(np.unique(g_test)):
        mask = g_test == grp
        m_g = compute_abstention_metrics(
            y_test[mask], rec_abstain[mask], rec_pred[mask], cost_cfg=default_cfg
        )
        sub_rows.append({"subgroup": grp, **m_g})
    subgroup_abstention_df = pd.DataFrame(sub_rows)

    results = Part4Results(
        primary_model_key=primary_model_key,
        discrete_k_pooled_lac=discrete_k_pooled,
        discrete_k_mondrian_lac=discrete_k_mondrian,
        sweep_pooled_lac_test=sweep_pooled,
        sweep_mondrian_lac_test=sweep_mondrian,
        sensitivity_mondrian_lac=sens_mondrian,
        sensitivity_pooled_lac=sens_pooled,
        cost_curves_mondrian_test=cost_curves_mondrian,
        recommended_point=rec_row,
        subgroup_abstention_at_recommended=subgroup_abstention_df,
    )

    if save_artifacts:
        _save_part4_artifacts(results, out_dir=out_dir)

    return results


def _save_part4_artifacts(results: Part4Results, out_dir: Path = ARTIFACTS_DIR) -> None:
    """Persist Part 4 abstention and cost sensitivity summaries to JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "primary_model_key": results.primary_model_key,
        "default_cost_ratio": DEFAULT_COST_RATIO,
        "recommended_point": results.recommended_point,
        "discrete_k_pooled_lac_alpha10": results.discrete_k_pooled_lac.to_dict(orient="records"),
        "discrete_k_mondrian_lac_alpha10": results.discrete_k_mondrian_lac.to_dict(orient="records"),
        "sensitivity_mondrian_lac": results.sensitivity_mondrian_lac.to_dict(orient="records"),
        "sensitivity_pooled_lac": results.sensitivity_pooled_lac.to_dict(orient="records"),
        "subgroup_abstention_at_recommended": results.subgroup_abstention_at_recommended.to_dict(
            orient="records"
        ),
    }
    (out_dir / "part4_abstention_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Plotting functions (200 dpi, consistent palette, clinician-readable)
# ---------------------------------------------------------------------------
def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color=PALETTE["muted"])


def plot_abstention_safety_curves(
    results: Part4Results,
    out_path: Path = FIGURES_DIR / "fig06_abstention_safety_curves.png",
) -> Path:
    """Figure 6: Three abstention sweep curves (referral, selective error, high->low miss)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_m = results.sweep_mondrian_lac_test
    df_p = results.sweep_pooled_lac_test
    opt_alpha = float(results.recommended_point["selected_alpha_val"])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=FIGURE_DPI)
    fig.suptitle(
        "Conformal Abstention Threshold Sweep — Singleton Auto-Triage Policy (Test Set)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Referral Rate vs alpha
    ax = axes[0]
    ax.plot(df_m["alpha"], df_m["referral_rate"] * 100.0, color=PALETTE["navy"], lw=2.2, label="Mondrian LAC")
    ax.plot(df_p["alpha"], df_p["referral_rate"] * 100.0, color=PALETTE["sky"], lw=1.8, ls="--", label="Pooled LAC")
    if 0.0 < opt_alpha < 1.0:
        ax.axvline(opt_alpha, color=PALETTE["amber"], ls=":", lw=1.7, label=f"Opt alpha*={opt_alpha:.2f} (R=20)")
    ax.set_xlabel("Conformal Miscoverage Level (alpha)", fontsize=9.5)
    ax.set_ylabel("Clinician Referral Rate (%)", fontsize=9.5)
    ax.set_title("1. Clinician Workload (Referral Rate)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")
    _style_axis(ax)

    # Panel 2: Error Rate on Non-Abstained Cases vs alpha
    ax2 = axes[1]
    ax2.plot(
        df_m["alpha"],
        df_m["selective_error_rate"] * 100.0,
        color=PALETTE["teal"],
        lw=2.2,
        label="Mondrian LAC",
    )
    ax2.plot(
        df_p["alpha"],
        df_p["selective_error_rate"] * 100.0,
        color=PALETTE["sky"],
        lw=1.8,
        ls="--",
        label="Pooled LAC",
    )
    if 0.0 < opt_alpha < 1.0:
        ax2.axvline(opt_alpha, color=PALETTE["amber"], ls=":", lw=1.7, label=f"Opt alpha*={opt_alpha:.2f} (R=20)")
    ax2.set_xlabel("Conformal Miscoverage Level (alpha)", fontsize=9.5)
    ax2.set_ylabel("Error Rate on Auto-Triaged Cases (%)", fontsize=9.5)
    ax2.set_title("2. Selective Error on Non-Abstained Cases", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")
    _style_axis(ax2)

    # Panel 3: Catastrophic High-Acuity -> Low-Acuity Auto-Miss Rate vs alpha
    ax3 = axes[2]
    ax3.plot(
        df_m["alpha"],
        df_m["high_to_low_given_high_rate"] * 100.0,
        color=PALETTE["crimson"],
        lw=2.3,
        label="High→Low (% of High Acuity, Mondrian)",
    )
    ax3.plot(
        df_p["alpha"],
        df_p["high_to_low_given_high_rate"] * 100.0,
        color=PALETTE["amber"],
        lw=1.8,
        ls="--",
        label="High→Low (% of High Acuity, Pooled)",
    )
    ax3.plot(
        df_m["alpha"],
        df_m["high_to_low_overall_rate"] * 100.0,
        color=PALETTE["slate"],
        lw=1.5,
        ls="-.",
        label="High→Low (% of All ED Visits, Mondrian)",
    )
    if 0.0 < opt_alpha < 1.0:
        ax3.axvline(opt_alpha, color=PALETTE["amber"], ls=":", lw=1.7)
    ax3.set_xlabel("Conformal Miscoverage Level (alpha)", fontsize=9.5)
    ax3.set_ylabel("Auto-Misclassification Rate (%)", fontsize=9.5)
    ax3.set_title("3. Catastrophic High→Low Auto-Miss Rate", fontsize=10.5, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")
    _style_axis(ax3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cost_model_and_sensitivity(
    results: Part4Results,
    out_path: Path = FIGURES_DIR / "fig07_cost_model_and_sensitivity.png",
) -> Path:
    """Figure 7: Expected cost curves across alpha and sensitivity to C_miss / C_ref."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sens = results.sensitivity_mondrian_lac
    curves = results.cost_curves_mondrian_test

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=FIGURE_DPI)
    fig.suptitle(
        "Clinical Cost Model Optimisation & Cost-Ratio Sensitivity (Mondrian LAC, C_ref = 1.0)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )

    # Left panel: Expected Cost per Patient vs alpha for R in COST_RATIO_GRID
    ax = axes[0]
    ratio_colors = {
        5.0: PALETTE["sky"],
        10.0: PALETTE["teal"],
        20.0: PALETTE["navy"],
        50.0: PALETTE["amber"],
        100.0: PALETTE["crimson"],
    }
    for ratio in COST_RATIO_GRID:
        df_c = curves[float(ratio)]
        col = ratio_colors.get(float(ratio), PALETTE["slate"])
        ax.plot(
            df_c["alpha"],
            df_c["expected_cost"],
            color=col,
            lw=2.0,
            label=f"R = C_miss/C_ref = {int(ratio)}",
        )
        # Mark validation-selected operating point on the test curve
        sel_row = sens.loc[sens["cost_ratio"] == float(ratio)].iloc[0]
        sel_a = float(sel_row["selected_alpha_val"])
        if 0.0 < sel_a < 1.0:
            ax.scatter(
                [sel_a],
                [float(sel_row["test_expected_cost"])],
                color=col,
                s=65,
                zorder=5,
                edgecolor="white",
                linewidth=0.9,
            )

    ax.axhline(
        1.0,
        color=PALETTE["slate"],
        ls="--",
        lw=1.4,
        label="Always Refer (100% Clinician, Cost = 1.0)",
    )
    ax.set_xlabel("Conformal Miscoverage Level (alpha)", fontsize=9.5)
    ax.set_ylabel("Expected Clinical Cost per Patient (C_ref units)", fontsize=9.5)
    ax.set_title("Expected Cost vs Operating Threshold (dots = val-selected opt)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    _style_axis(ax)

    # Right panel: Sensitivity to Cost Ratio R (log-scale x-axis)
    ax2 = axes[1]
    ax2_twin = ax2.twinx()

    l1 = ax2.plot(
        sens["cost_ratio"],
        sens["test_referral_rate"] * 100.0,
        marker="o",
        markersize=4.5,
        lw=2.2,
        color=PALETTE["navy"],
        label="Optimal Referral Rate (%)",
    )
    l2 = ax2_twin.plot(
        sens["cost_ratio"],
        sens["test_high_to_low_given_high"] * 100.0,
        marker="s",
        markersize=4.5,
        lw=2.2,
        color=PALETTE["crimson"],
        label="High→Low Auto-Miss (% of High Acuity)",
    )
    ax2.axvline(
        DEFAULT_COST_RATIO,
        color=PALETTE["amber"],
        ls=":",
        lw=1.6,
        label=f"Baseline Ratio R = {int(DEFAULT_COST_RATIO)}",
    )

    ax2.set_xscale("log")
    ax2.set_xlabel("Cost Ratio R = C_miss / C_ref (log scale)", fontsize=9.5)
    ax2.set_ylabel("Clinician Referral Rate (%)", fontsize=9.5, color=PALETTE["navy"])
    ax2_twin.set_ylabel("High→Low Auto-Miss (% of High Acuity)", fontsize=9.5, color=PALETTE["crimson"])
    ax2.set_ylim(-2.0, 105.0)
    ax2.set_title("Sensitivity of Optimal Operating Point to Cost Ratio", fontsize=10.2, fontweight="bold")

    # Combine legends cleanly across dual y-axes
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center left", fontsize=8.2, frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2_twin.spines["top"].set_visible(False)
    ax2.grid(True, linestyle="--", alpha=0.35, color=PALETTE["muted"])

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_part4_summary(results: Part4Results) -> None:
    """Print discrete set-size rule comparison, sensitivity table, and subgroup breakdown."""
    sep = "=" * 100
    print(sep)
    print("PART 4 — ABSTENTION SWEEP & CLINICAL COST MODEL OPTIMISATION (TEST EVALUATION)")
    print(sep)

    print("1. DISCRETE SET-SIZE RULES AT FIXED alpha=0.10 — MONDRIAN LAC (Default R=20)")
    cols_k = [
        "rule",
        "referral_rate",
        "selective_error_rate",
        "high_to_low_given_high_rate",
        "high_missed_any_given_high_rate",
        "expected_cost",
    ]
    print(results.discrete_k_mondrian_lac[cols_k].to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print()

    print("2. SENSITIVITY TO COST RATIO R = C_miss / C_ref (Selected on val, Evaluated on test)")
    cols_s = [
        "cost_ratio",
        "selected_alpha_val",
        "test_referral_rate",
        "test_selective_error_rate",
        "test_high_to_low_given_high",
        "test_expected_cost",
        "test_cost_full_automation",
    ]
    print(
        results.sensitivity_mondrian_lac[cols_s].to_string(
            index=False, float_format=lambda x: f"{x:0.4f}"
        )
    )
    print()

    rec = results.recommended_point
    print(
        f"3. RECOMMENDED OPERATING POINT (Baseline R={DEFAULT_COST_RATIO:.0f}): "
        f"{rec['policy_label']} | Referral={rec['test_referral_rate']*100:.1f}% | "
        f"Selective Err={rec['test_selective_error_rate']*100:.1f}% | "
        f"High→Low Miss (of High)={rec['test_high_to_low_given_high']*100:.2f}% | "
        f"Expected Cost={rec['test_expected_cost']:.3f} vs Full Auto={rec['test_cost_full_automation']:.3f}"
    )
    print("\n   [Subgroup Referral & Safety Breakdown at Recommended Operating Point]")
    sub_cols = [
        "subgroup",
        "n",
        "referral_rate",
        "selective_error_rate",
        "high_to_low_given_high_rate",
        "expected_cost",
    ]
    print(
        results.subgroup_abstention_at_recommended[sub_cols].to_string(
            index=False, float_format=lambda x: f"{x:0.4f}"
        )
    )
    print(sep)


if __name__ == "__main__":
    ensure_directories()
    triage_splits = load_or_generate_splits()
    part4_res = run_abstention_and_cost_analysis(triage_splits, save_artifacts=True)
    print_part4_summary(part4_res)

    p6 = plot_abstention_safety_curves(part4_res)
    p7 = plot_cost_model_and_sensitivity(part4_res)
    print(f"\nSaved Part 4 figures:\n  - {p6}\n  - {p7}")
