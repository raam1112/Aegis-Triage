"""Shared publication styling and Data Audit overview figure (Figure 0).

Centralising Matplotlib/Seaborn styling guarantees uniform fonts, spine hygiene,
colorblind-safe clinical palette, and 200 dpi output across all 8 figures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import FIGURE_DPI, FIGURES_DIR, MIN_RELIABLE_SUBGROUP_N, PALETTE


def apply_publication_style() -> None:
    """Apply consistent, readable typography and clean clinical figure defaults."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": FIGURE_DPI,
            "savefig.dpi": FIGURE_DPI,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": PALETTE["slate"],
            "axes.linewidth": 0.9,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "font.family": "sans-serif",
            "grid.color": PALETTE["muted"],
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
        }
    )


def plot_data_audit_overview(
    audit: dict[str, Any],
    out_path: Path = FIGURES_DIR / "fig00_data_audit_missingness_and_subgroups.png",
) -> Path:
    """Figure 0: Visual DATA AUDIT — MCAR vs MNAR missingness & subgroup sizes/acuity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    miss_df = audit["missingness"]
    sub_df = audit["subgroups_intersection"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=FIGURE_DPI)
    fig.suptitle(
        "DATA AUDIT — Synthetic ED Triage Cohort (n = 20,000; Seed = 42)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )

    # Left panel: Missingness by acuity (exposes MNAR in pain_score and spo2)
    ax = axes[0]
    miss_nz = miss_df[miss_df["missing_pct"] > 0.0].copy()
    x = np.arange(len(miss_nz))
    width = 0.36

    b_low = ax.bar(
        x - width / 2,
        miss_nz["missing_pct_low_acuity"],
        width,
        color=PALETTE["sky"],
        label="Low Acuity (Class 0)",
    )
    b_high = ax.bar(
        x + width / 2,
        miss_nz["missing_pct_high_acuity"],
        width,
        color=PALETTE["crimson"],
        label="High Acuity (Class 2)",
    )
    for bars in (b_low, b_high):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    x_labels = [f"{r.feature}\n[{r.mechanism}]" for r in miss_nz.itertuples()]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.0)
    ax.set_ylabel("Missing Rate (%)", fontsize=9.5)
    ax.set_title("Feature Missingness by Acuity (MCAR vs MNAR)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right panel: Intersectional subgroup counts (log-friendly bar + High-Acuity % overlay)
    ax2 = axes[1]
    ax2_twin = ax2.twinx()
    xg = np.arange(len(sub_df))

    bar_colors = [
        PALETTE["crimson"] if flag else PALETTE["navy"]
        for flag in sub_df["flag_overall_lt_200"]
    ]
    bars = ax2.bar(xg, sub_df["overall_n"], width=0.55, color=bar_colors, alpha=0.88, label="Subgroup Size (n)")
    for idx, flag in enumerate(sub_df["flag_overall_lt_200"]):
        if flag:
            bars[idx].set_hatch("//")
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    ax2.axhline(
        MIN_RELIABLE_SUBGROUP_N,
        color=PALETTE["crimson"],
        ls="--",
        lw=1.5,
        label=f"Reliability Floor (n = {MIN_RELIABLE_SUBGROUP_N})",
    )
    line_hi = ax2_twin.plot(
        xg,
        sub_df["high_acuity_pct"],
        color=PALETTE["amber"],
        marker="D",
        markersize=6.0,
        lw=2.0,
        label="High-Acuity Prevalence (%)",
    )

    ax2.set_xticks(xg)
    ax2.set_xticklabels(sub_df["group"], rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("Total Cohort Count (n)", fontsize=9.5, color=PALETTE["navy"])
    ax2_twin.set_ylabel("High-Acuity Rate (%)", fontsize=9.5, color=PALETTE["amber"])
    ax2_twin.set_ylim(0.0, 55.0)
    ax2.set_title("Subgroup Sizes & High-Acuity Shift (*hatched: n < 200)", fontsize=10.5, fontweight="bold")

    handles_l, labels_l = ax2.get_legend_handles_labels()
    handles_r, labels_r = ax2_twin.get_legend_handles_labels()
    ax2.legend(handles_l + handles_r, labels_l + labels_r, loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2_twin.spines["top"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path
