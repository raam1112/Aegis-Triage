# Does the Model Know What It Doesn't Know?
### Calibration, Conformal Prediction, and Safe Abstention in a Medical Triage Classifier

An end-to-end, reproducible Python 3.11 study examining whether an automated emergency-department (ED) triage classifier's uncertainty estimates can be trusted—particularly for high-risk demographic subgroups—and how to build a clinically defensible **abstain-and-refer** safety layer.

> **Synthetic Data Notice:** Because MIMIC-IV-ED requires PhysioNet credentialed access, this repository generates a **100% synthetic ED triage cohort** (`n = 20,000`, `seed = 42`) with documented physiological rules, explicit MCAR and MNAR missingness mechanisms, latent-risk acuity labels (`0 = Low`, `1 = Medium`, `2 = High`), and a deliberately small, atypical subgroup (`65+_female`, `n < 200`) to expose real-world conditional calibration and coverage gaps. Do not use outputs directly for clinical care without re-calibrating on local hospital data.

---

## Core Design Principles & Safety Guardrails

1. **Protected-Attribute Firewall:** `age_band` and `sex` are strictly forbidden from entering model feature matrices `X`. Enforced at import time, inside `extract_features_and_target()`, and in unit tests (`tests/test_data_and_features.py`). Protected attributes are used **only** for post-hoc fairness/calibration auditing and group-conditional (Mondrian) conformal calibration.
2. **Strict Four-Way Stratified Split (`50 / 15 / 15 / 20`):**

| Split | Proportion | Role | Strict Non-Overlap Rule |
| :--- | :---: | :--- | :--- |
| `train` | 50% (10,000) | Fit base classifiers (`LogisticRegression`, `HistGradientBoosting`) | Never used for calibration, conformal quantiles, or testing |
| `val` | 15% (3,000) | Fit post-hoc calibrators (Temperature Scaling, OvR Isotonic) & select cost-optimal $\alpha^*(R)$ | Disjoint from `train`, `cal`, and `test` |
| `cal` | 15% (3,000) | Compute manual split & Mondrian conformal quantiles $\hat{q}$ | Never touches model training or post-hoc calibration |
| `test` | 20% (4,000) | Untouched final audit of Brier/ECE, conditional coverage, and expected clinical cost | Zero training, fitting, or threshold selection |

3. **Manual Conformal Prediction (Zero External Conformal Dependencies):** Split conformal LAC (`1 - p(y)`), deterministic APS (cumulative sorted probability mass), and group-conditional Mondrian conformal are implemented from scratch in NumPy/SciPy using the exact finite-sample order statistic $k = \lceil (n + 1)(1 - \alpha) \rceil$ (no MAPIE).
4. **CPU-Only & Deterministic (`RANDOM_SEED = 42`):** Runs end-to-end on a standard laptop CPU in under ~30 seconds.

---

## Quick Start (Python 3.11)

```bash
cd triage_uncertainty
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Run the full unit test suite (leakage, protected firewall, conformal quantile, cost model)
pytest -v

# 2. Regenerate all data splits, JSON audits, metrics, and all 8 figures (200 dpi) into /figures
python make_all_figures.py
```

### Running Individual Pipeline Stages

```bash
python -m src.data_generation          # Part 1: Synthetic cohort + 4-way split + DATA AUDIT
python -m src.models_and_calibration   # Part 2: LogReg & HistGB + Temp Scaling + OvR Isotonic + Figs 1-3
python -m src.conformal                # Part 3: Split LAC/APS + Conditional Coverage + Mondrian + Figs 4-5
python -m src.abstention               # Part 4: Abstention sweep + Cost model sensitivity + Figs 6-7
```

---

## Generated Figures Index (`figures/`, all saved at 200 dpi)

| File | Stage | What It Shows |
| :--- | :---: | :--- |
| `figures/fig00_data_audit_missingness_and_subgroups.png` | Part 1 | MCAR vs MNAR missingness by acuity & subgroup counts with `n=200` floor |
| `figures/fig01_reliability_baselines_ovr_and_toplabel.png` | Part 2 | Uncalibrated LogReg vs HistGB reliability diagrams (Top-label + OvR Classes 0, 1, 2) |
| `figures/fig02_calibration_before_after_test.png` | Part 2 | HistGB before/after Temperature Scaling & OvR Isotonic on test (reliability + Brier/ECE) |
| `figures/fig03_subgroup_calibration_ece_and_reliability.png` | Part 2 | Subgroup ECE (`n<200` hatched) & High-Acuity under-triage bias in `65+_female` |
| `figures/fig04_conditional_coverage_and_set_size.png` | Part 3 | Pooled LAC vs APS subgroup coverage (95% Wilson CIs, 90% target) & average set sizes |
| `figures/fig05_mondrian_vs_pooled_comparison.png` | Part 3 | Mondrian conformal coverage recovery vs efficiency & Beta finite-sample variance cost |
| `figures/fig06_abstention_safety_curves.png` | Part 4 | Three safety curves across $\alpha$: referral rate, selective error, High→Low auto-miss |
| `figures/fig07_cost_model_and_sensitivity.png` | Part 4 | Expected clinical cost curves & sensitivity of optimal policy to $R = C_{\text{miss}} / C_{\text{ref}}$ |

---

## Project Structure

```text
triage_uncertainty/
├── requirements.txt
├── README.md
├── make_all_figures.py
├── artifacts/                         # Persisted CSV splits, NPZ predictions/sets, JSON audits
├── figures/                           # All 8 publication-ready PNGs (200 dpi)
├── reports/
│   ├── technical_report.md            # Full 10-12 page technical report
│   ├── clinician_decision_memo.md     # 1-page plain-English decision memo for ED leadership
│   └── presentation_outline.md        # 10-minute mixed-audience slide deck + speaker notes
├── src/
│   ├── config.py                      # Seeds, paths, feature firewall, missingness specs, palette
│   ├── data_generation.py             # Synthetic ED DGP, 4-way split, leakage check, DATA AUDIT
│   ├── metrics.py                     # Multiclass Brier, 15-bin Top-Label & OvR ECE, Wilson CI
│   ├── models_and_calibration.py      # LogReg & HistGB baselines, Temp Scaling, OvR Isotonic
│   ├── conformal.py                   # Manual Split LAC/APS, subgroup audit, Mondrian conformal
│   ├── abstention.py                  # Set-size rules, alpha sweep, cost model & sensitivity
│   └── plotting.py                    # Unified Matplotlib/Seaborn style & Figure 0
└── tests/
    ├── test_data_and_features.py      # Protected-attribute firewall & zero-leakage split tests
    ├── test_calibration_and_metrics.py# Brier, ECE, Wilson CI, Temp Scaling & Isotonic tests
    ├── test_conformal.py              # Exact conformal quantile formula, APS & Mondrian tests
    └── test_abstention.py             # Cost arithmetic, discrete k-rules & monotonicity tests
```

---

## Reports & Clinical Governance Deliverables (`reports/`)
- `reports/technical_report.md`: Full methodological report referencing every figure (`fig00`–`fig07`) and artifact JSON.
- `reports/clinician_decision_memo.md`: One-page plain-English deployment brief explaining recommended threshold, expected workload, high-acuity miss risk, and exchangeability assumptions (emphasising that 90% coverage is a long-run average over exchangeable cases, **not** an individual-patient guarantee).
- `reports/presentation_outline.md`: 10-minute presentation outline with speaker notes tailored to both data scientists and ED clinicians.
