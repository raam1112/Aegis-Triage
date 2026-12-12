"""Master end-to-end pipeline script that regenerates every artifact and figure into /figures.

Run from the project root (`triage_uncertainty/`):
    python make_all_figures.py

Optional flags:
    --force-regen   Regenerate synthetic splits even if cached CSVs exist (still seed=42).

Why this script exists:
  Guarantees single-command, fixed-seed (42), CPU-only reproducibility from raw
  synthetic data generation through baselines, calibration, manual split/Mondrian
  conformal prediction, abstention cost-model optimisation, and all 8 figures
  saved at 200 dpi in `figures/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path whether invoked as script or module
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.abstention import (
    plot_abstention_safety_curves,
    plot_cost_model_and_sensitivity,
    print_part4_summary,
    run_abstention_and_cost_analysis,
)
from src.config import (
    ARTIFACTS_DIR,
    CONFORMAL_ALPHA,
    FIGURE_DPI,
    FIGURES_DIR,
    N_SAMPLES,
    RANDOM_SEED,
    SPLIT_RATIOS,
    TARGET_COLUMN,
    ensure_directories,
)
from src.conformal import (
    plot_conditional_coverage_bar_chart,
    plot_mondrian_mitigation_comparison,
    print_part3_summary,
    run_conformal_analysis,
)
from src.data_generation import (
    build_data_audit,
    generate_synthetic_triage_data,
    print_data_audit,
    save_splits_and_audit,
    stratified_four_way_split,
)
from src.models_and_calibration import (
    plot_baseline_reliability_diagrams,
    plot_calibration_before_after,
    plot_subgroup_calibration_audit,
    print_part2_summary,
    run_baselines_and_calibration,
)
from src.plotting import apply_publication_style, plot_data_audit_overview


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate all triage calibration, conformal, and abstention figures into /figures."
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose audit and metric tables (still prints figure manifest).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    ensure_directories()
    apply_publication_style()

    generated_figures: list[Path] = []

    # ------------------------------------------------------------------
    # Stage 1: Synthetic Data Generation, 4-Way Split & DATA AUDIT
    # ------------------------------------------------------------------
    full_df = generate_synthetic_triage_data(n_samples=N_SAMPLES, seed=RANDOM_SEED)
    splits = stratified_four_way_split(full_df, ratios=SPLIT_RATIOS, seed=RANDOM_SEED)
    audit = build_data_audit(full_df, splits)
    save_splits_and_audit(splits, audit, out_dir=ARTIFACTS_DIR)
    if not args.quiet:
        print_data_audit(audit)

    generated_figures.append(plot_data_audit_overview(audit))

    # ------------------------------------------------------------------
    # Stage 2: Baselines & Post-Hoc Calibration (Temp Scaling + OvR Iso)
    # ------------------------------------------------------------------
    part2_res = run_baselines_and_calibration(splits, save_artifacts=True, out_dir=ARTIFACTS_DIR)
    if not args.quiet:
        print_part2_summary(part2_res)

    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=int)
    generated_figures.append(
        plot_baseline_reliability_diagrams(
            y_test,
            part2_res.probabilities["logreg_raw"]["test"],
            part2_res.probabilities["hgb_raw"]["test"],
        )
    )
    generated_figures.append(plot_calibration_before_after(y_test, part2_res))
    generated_figures.append(
        plot_subgroup_calibration_audit(
            splits.test,
            part2_res.probabilities[part2_res.primary_model_key]["test"],
            part2_res.subgroup_tables["subgroup"],
        )
    )

    # ------------------------------------------------------------------
    # Stage 3: Manual Split Conformal (LAC & APS), Subgroup Audit & Mondrian
    # ------------------------------------------------------------------
    part3_res = run_conformal_analysis(
        splits,
        probabilities=part2_res.probabilities,
        primary_model_key=part2_res.primary_model_key,
        alpha=CONFORMAL_ALPHA,
        save_artifacts=True,
        out_dir=ARTIFACTS_DIR,
    )
    if not args.quiet:
        print_part3_summary(part3_res)

    generated_figures.append(plot_conditional_coverage_bar_chart(part3_res))
    generated_figures.append(plot_mondrian_mitigation_comparison(part3_res))

    # ------------------------------------------------------------------
    # Stage 4: Abstention Policy Sweep & Clinical Cost-Model Optimisation
    # ------------------------------------------------------------------
    part4_res = run_abstention_and_cost_analysis(
        splits,
        probabilities=part2_res.probabilities,
        primary_model_key=part2_res.primary_model_key,
        save_artifacts=True,
        out_dir=ARTIFACTS_DIR,
    )
    if not args.quiet:
        print_part4_summary(part4_res)

    generated_figures.append(plot_abstention_safety_curves(part4_res))
    generated_figures.append(plot_cost_model_and_sensitivity(part4_res))

    # ------------------------------------------------------------------
    # Stage 5: Verification Manifest
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - t0
    manifest = {
        "seed": RANDOM_SEED,
        "dpi": FIGURE_DPI,
        "elapsed_seconds": round(elapsed, 2),
        "figures": [],
    }

    print("\n" + "=" * 80)
    print(f"ALL FIGURES REGENERATED ({len(generated_figures)} PNGs at {FIGURE_DPI} dpi in {elapsed:.1f}s)")
    print("=" * 80)
    for fig_path in generated_figures:
        assert fig_path.exists() and fig_path.stat().st_size > 0, (
            f"Expected figure missing or empty: {fig_path}"
        )
        size_kb = fig_path.stat().st_size / 1024.0
        rel = fig_path.relative_to(PROJECT_ROOT)
        print(f"  [OK] {rel} ({size_kb:.1f} KB)")
        manifest["figures"].append({"path": str(rel), "size_kb": round(size_kb, 1)})

    (ARTIFACTS_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(f"\nManifest saved to: {ARTIFACTS_DIR / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
