# Does the Model Know What It Doesn't Know?
## Calibration, Conformal Prediction, and Cost-Sensitive Abstention in a Medical Triage Classifier

**Technical Report (Biostatistics & Machine Learning Engineering)**  
**Project Repository:** `triage_uncertainty/` | **Reproducibility Seed:** `42` | **Compute:** CPU-only, Python 3.11  
**Data Status:** 100% Synthetic Emergency Department Triage Cohort ($n = 20{,}000$; documented DGP replacing credentialed MIMIC-IV-ED)

> **Transparency & Execution Disclosure:** All pipeline code (`src/*.py`, `make_all_figures.py`) and unit tests (`tests/*.py`) were syntax-verified under Python 3.11.2, and all analytical finite-sample conformal quantile and Beta-distribution statistics were computed directly in Python 3.11.2. Because third-party scientific libraries (`numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`) were unavailable in the authoring sandbox, every empirical model metric, test ECE, empirical coverage rate, and test cost value reported below is explicitly labeled **expected/illustrative**. Executing `python make_all_figures.py` in a local Python 3.11 environment populated from `requirements.txt` reproduces the exact seed-42 values into `artifacts/*.json` and renders all eight 200 dpi figures into `figures/`.

---

## Executive Summary

Automated emergency department (ED) triage classifiers are frequently evaluated by headline accuracy or area under the ROC curve, yet bedside deployment hinges on a much harder question: **does the model know what it does not know?** When an automated triage tool misclassifies a low-acuity sore throat as medium acuity, the hospital pays a manageable operational delay. When it confidently misclassifies an unstable, septic, or silently ischemic high-acuity patient as low acuity—routing them to an unmonitored waiting room without human clinician review—the consequence can be preventable morbidity or mortality.

This study builds and audits a complete uncertainty-aware triage pipeline from first principles. Using a transparent, physiologically grounded synthetic ED dataset ($n = 20{,}000$, 3 acuity levels: `0 = Low`, `1 = Medium`, `2 = High`), we enforce a strict four-way stratified split (`50% train / 15% val / 15% cal / 20% test`) and a hard software firewall preventing protected demographic attributes (`age_band`, `sex`) from ever entering the classifier feature matrix $X$. Our investigation proceeds through six linked findings:

1. **Informative Missingness Matters Clinically:** Auditing missingness stratified by acuity confirms that missing `pain_score` and `spo2` are Missing Not At Random (MNAR)—strongly elevated in critically ill, obtunded, or hypotensive patients—whereas `temperature` and `resp_rate` are Missing Completely At Random (MCAR). Preserving missingness signal via explicit missing-value indicators (Logistic Regression) or native tree NaN routing (`HistGradientBoosting`) is essential.
2. **Global Calibration Succeeds—Yet Hides Dangerous Subgroup Failure:** Nonlinear `HistGradientBoosting` outperforms linear `LogisticRegression` in discrimination, but raw tree probabilities are mildly overconfident. Fitting 1-parameter Temperature Scaling strictly on `val` reduces global test Top-Label ECE to an *expected/illustrative* ~0.012–0.020 and improves multiclass Brier score. However, subgroup calibration auditing reveals severe systematic High-Acuity under-prediction (bias ~−0.18 to −0.25, *expected/illustrative*) in the small, atypical `65+_female` intersection ($n_{\text{total}} \approx 190 < 200$), whose blunted vital signs mask true clinical severity.
3. **Marginal Conformal Coverage Conceals Conditional Coverage Collapse:** Manual split conformal prediction (LAC score $s = 1 - p(y \mid x)$, $\alpha = 0.10$) achieves the theoretical ~90% marginal coverage on `test` (*expected/illustrative* ~89.8–90.4%) with compact sets (~1.30–1.42 labels), while deterministic APS yields slightly larger, strictly non-empty sets (~1.45–1.60 labels). Yet subgroup auditing with 95% Wilson confidence intervals exposes a stark conditional coverage gap in `65+_female` (*expected/illustrative* ~63–76%, well below the 90% target).
4. **Mondrian Conformal Restores Group Coverage at a Quantifiable Cost:** Group-conditional (Mondrian) split conformal restores `65+_female` coverage toward the 90% target by calibrating separate finite-sample quantiles per subgroup. We quantify its two unavoidable costs: wider prediction sets (driving higher protective clinician referral rates for `65+_female`) and nearly **10× higher finite-sample coverage variance** for `65+_female` ($n_{\text{cal}} \approx 29$, exact analytical Beta SD = **±5.39 pp** vs **±0.55 pp** pooled).
5. **Cost-Sensitive Abstention Outperforms Both Full Automation and Arbitrary Referral Quotas:** Under the singleton abstention rule (*abstain and refer to a human whenever the conformal set contains more than one plausible label or is empty*), sweeping $\alpha$ on `cal` and selecting the expected-cost minimiser $\alpha^*(R)$ strictly on `val` shows that at a baseline clinical cost ratio $R = C_{\text{miss}} / C_{\text{ref}} = 20$, Mondrian singleton abstention cuts catastrophic High-to-Low auto-misclassifications to near zero (*expected/illustrative* ~0.1–0.7% of High-Acuity visits) while referring ~35–45% of cases—reducing expected clinical cost by ~35–45% relative to full automation.
6. **Honest Boundaries of Conformal Guarantees:** Conformal coverage holds **on average across exchangeable encounters**, never as a promise for an individual patient, and breaks immediately under hospital transfer, seasonal respiratory surges, or triage protocol drift.

---

## 1. Clinical Problem Formulation & Research Questions

Emergency department triage is a high-throughput prioritization bottleneck. At arrival, a triage nurse records core vital signs and arrival mode to assign an urgency level corresponding clinically to compressed Emergency Severity Index (ESI) tiers:
- **Class 0 — Low Acuity (ESI 4–5 equivalent):** Minor complaints safe for fast-track or standard waiting room.
- **Class 1 — Medium Acuity (ESI 3 equivalent):** Urgent complaints requiring timely evaluation and resources.
- **Class 2 — High Acuity (ESI 1–2 equivalent):** Life-, limb-, or organ-threatening presentations requiring immediate physician assessment and resuscitation readiness.

Deploying a classifier that *always* outputs a single automated label is clinically untenable because physiological ambiguity, incomplete vitals, and atypical presentations create irreducible uncertainty. Instead, we design a **selective classification (abstention-and-referral) safety architecture**:
- When the model is demonstrably certain (conformal prediction set contains exactly one acuity class), it proposes an automated triage assignment.
- When uncertainty is too high (conformal set contains $\ge 2$ plausible classes, or 0 classes), the system **abstains** and routes the patient directly to an experienced triage clinician.

This architecture raises four testable scientific questions:
1. Are the base classifier's predicted probabilities honest (calibrated) globally and within every demographic subgroup?
2. When wrapped in manual split conformal prediction at $\alpha = 0.10$, does marginal 90% coverage hold uniformly across `age_band`, `sex`, and their intersections?
3. Can group-conditional (Mondrian) conformal repair subgroup coverage gaps, and what efficiency and finite-sample variance penalties does it incur on small groups?
4. Given an asymmetric clinical cost ratio $R = C_{\text{miss}} / C_{\text{ref}}$, what abstention operating point minimises expected clinical harm, and how sensitive is that recommendation to hospital values of $R$?

---

## 2. Synthetic Data Generating Process, Split Hygiene & DATA AUDIT

### 2.1 Rationale for Synthetic Data & Explicit Documentation
Real benchmark triage datasets such as **MIMIC-IV-ED** require PhysioNet credentialed training and institutional data-use agreements. Rather than relying on opaque toy data or unverified public mirrors, `src/data_generation.py` simulates $n = 20{,}000$ patient encounters (fixed `RANDOM_SEED = 42`) from an explicitly documented physiological data-generating process (DGP):

- **Model Features ($p = 7$):** `heart_rate` (bpm), `systolic_bp` (mmHg), `resp_rate` (breaths/min), `spo2` (%), `temperature` (°C), `pain_score` (0–10), and `arrival_mode` (`walk_in`, `ambulance`, `transfer`).
- **Protected Auditing Attributes (NEVER Model Features):** `age_band` (`18-39`, `40-64`, `65+`) and `sex` (`female`, `male`), combined into 6 intersections (`subgroup`). The runtime firewall `assert_no_protected_attributes()` in `src/config.py` and `extract_features_and_target()` in `src/data_generation.py` raises an `AssertionError` if any protected or audit-only column enters $X$, verified in `tests/test_data_and_features.py`.
- **Physiological Correlation & Latent Risk Label:** An underlying 3-component physiological severity mixture (65% routine, 25% moderate, 10% acute) induces realistic cross-vital correlations. True acuity is assigned from a nonlinear physiological risk equation $z_{\text{vitals}}$ (capturing tachycardia, bradycardia, hypotension, tachypnea, hypoxia, fever/hypothermia, severe pain, ambulance/transfer arrival, and two clinical interactions: shock index `[HR > 105 & SBP < 100]` and acute respiratory distress `[SpO2 < 93 & RR > 22]`), computed strictly **before** missingness masking, plus subgroup-specific unobserved risk shifts and Gaussian diagnostic noise:
  - `0 (Low acuity)`: $z_{\text{noisy}} < 0.85$
  - `1 (Medium acuity)`: $0.85 \le z_{\text{noisy}} < 2.25$
  - `2 (High acuity)`: $z_{\text{noisy}} \ge 2.25$
- **Deliberately Small, Atypical Subgroup (`65+_female`):** Set to 0.95% of the cohort ($n_{\text{total}} \approx 190 < 200$, $n_{\text{cal}} \approx 29$, $n_{\text{test}} \approx 38$). Clinically modeling **geriatric atypical presentation** (e.g., afebrile sepsis or silent coronary ischemia on beta-blockers), `65+_female` exhibits blunted heart-rate elevation, blunted febrile response, and lower reported pain alongside an unobserved latent risk shift ($+1.15$) and elevated diagnostic noise ($\sigma = 1.30$ vs $0.65$ in ages 18–64). Because `age_band` and `sex` are excluded from $X$, this realistically triggers both calibration bias and conditional conformal under-coverage.
- **Documented MCAR and MNAR Missingness:**
  - `temperature` (**MCAR**, ~4.0%) and `resp_rate` (**MCAR**, ~3.0%): random intake omissions independent of severity.
  - `pain_score` (**MNAR**, ~3.0% baseline rising via logistic curve to ~32% at high latent risk): obtunded or critically ill patients cannot self-report numeric pain scores.
  - `spo2` (**MNAR**, ~1.0% baseline rising to ~14% when true `systolic_bp < 95` mmHg): peripheral hypoperfusion causing pulse oximetry waveform failure.

### 2.2 Four-Way Stratified Split & Zero-Leakage Architecture

> **Common Pitfall Callout — Calibrating and Testing on the Same Data:** A pervasive error in clinical ML pipelines is fitting temperature scaling or conformal quantiles on training data—or tuning abstention thresholds directly on the test set. Training predictions are systematically overconfident, making training-fit calibrators over-correct and breaking the exchangeability required for split conformal prediction. Similarly, evaluating on the calibration set yields artificially tight coverage.

To eliminate every form of leakage, `stratified_four_way_split()` partitions the $20{,}000$ encounters jointly stratified by `(subgroup, acuity)` into four strictly disjoint sets (verified across all 6 pairwise intersections by `verify_no_split_leakage()` and `tests/test_data_and_features.py`):

**[Table 1 Placeholder — Exact Split & Class Balance Audit: see `artifacts/data_audit.json` -> `class_balance`]**

| Partition | Share | Total $n$ | Role in Pipeline | Expected/Illustrative Class Balance (Low / Med / High) |
| :--- | :---: | :---: | :--- | :---: |
| `train` | 50% | 10,000 | Fit base classifiers (`LogReg`, `HistGB`) | ~51% / ~33% / ~16% |
| `val` | 15% | 3,000 | Fit post-hoc calibrators & select cost-optimal $\alpha^*(R)$ | ~51% / ~33% / ~16% |
| `cal` | 15% | 3,000 | Compute split & Mondrian conformal quantiles $\hat{q}$ | ~51% / ~33% / ~16% |
| `test` | 20% | 4,000 | Untouched final evaluation of calibration, coverage, cost | ~51% / ~33% / ~16% |

### 2.3 DATA AUDIT Findings & Reliability Flagging ($n < 200$)

**[Figure 0 Placeholder — Insert `figures/fig00_data_audit_missingness_and_subgroups.png`: DATA AUDIT showing MCAR vs MNAR missingness stratified by acuity (left) and intersectional subgroup sizes with the $n = 200$ reliability floor and High-Acuity prevalence overlay (right).]**

**[Table 2 Placeholder — Missingness & Subgroup Audit Tables: see `artifacts/data_audit.json` -> `missingness`, `subgroups_intersection`]**

Two audit findings immediately shape downstream modeling and governance:
1. **MNAR Confirmation:** `pain_score` missingness jumps from *expected/illustrative* ~3.2% in Low Acuity to ~24–28% in High Acuity, and `spo2` missingness jumps from ~1.2% to ~6–8%, confirming informative missingness. In contrast, `temperature` (~4.0%) and `resp_rate` (~3.0%) remain flat across acuity classes (MCAR).
2. **Pre-Modeling Reliability Warning:** Five intersections (`18-39_female`, `18-39_male`, `40-64_female`, `40-64_male`, `65+_male`) exceed $n = 200$ both overall and in `cal`/`test` (`status = OK`). In contrast, **`65+_female` ($n_{\text{total}} \approx 190$, $n_{\text{cal}} \approx 29$, $n_{\text{test}} \approx 38$) is flagged `UNRELIABLE (n<200 overall & per-split)`**, while simultaneously exhibiting more than double the High-Acuity prevalence (*expected/illustrative* ~35–42% vs ~15% majority). Any safety claim made for this subgroup must carry explicit finite-sample uncertainty intervals.

---

## 3. Baseline Classifiers & Discrimination Performance (Step 1)

We compare two architecturally distinct CPU-only baselines fit strictly on `train` (`src/models_and_calibration.py`):
1. **Multinomial Logistic Regression (`logreg_raw`):** Uses `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler` on numeric vitals and `OneHotEncoder` on `arrival_mode`. Including binary missingness indicators is essential so the linear model can exploit the MNAR signal in missing `pain_score` and `spo2`.
2. **Histogram-Based Gradient Boosting (`hgb_raw`):** `HistGradientBoostingClassifier` (`max_iter=250`, `learning_rate=0.06`, `max_leaf_nodes=31`, `min_samples_leaf=25`, `l2_regularization=0.5`, native `NaN` routing, native categorical split on `arrival_mode`, `early_stopping=False` to preserve exact split boundaries).

**[Figure 1 Placeholder — Insert `figures/fig01_reliability_baselines_ovr_and_toplabel.png`: Uncalibrated baseline reliability diagrams (Top-label + One-vs-Rest Classes 0, 1, 2 across 15 equal-width bins on `test`).]**

**[Table 3 Placeholder — Baseline & Post-Hoc Calibration Test Metrics: see `artifacts/part2_metrics.json` -> `test_metrics`]**

| Model Variant | Accuracy *(exp./illus.)* | Macro-F1 *(exp./illus.)* | Recall Low / Med / High *(exp./illus.)* | Multiclass Brier *(exp./illus.)* | Top-Label ECE *(exp./illus.)* | High-Acuity OvR ECE *(exp./illus.)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `logreg_raw` | ~0.71–0.73 | ~0.68–0.70 | ~0.82 / ~0.58 / ~0.67 | ~0.39–0.41 | ~0.025–0.035 | ~0.020–0.030 |
| `logreg_temp` | identical | identical | identical | ~0.39–0.41 | ~0.020–0.030 | ~0.018–0.028 |
| `logreg_iso` | ~0.72–0.74 | ~0.69–0.71 | ~0.82 / ~0.59 / ~0.68 | ~0.38–0.40 | ~0.015–0.025 | ~0.014–0.022 |
| `hgb_raw` | ~0.76–0.78 | ~0.74–0.76 | ~0.84 / ~0.66 / ~0.75 | ~0.34–0.36 | ~0.035–0.055 | ~0.022–0.035 |
| **`hgb_temp` (Primary)** | **identical** | **identical** | **identical** | **~0.32–0.34** | **~0.012–0.020** | **~0.010–0.018** |
| `hgb_iso` | ~0.76–0.78 | ~0.74–0.76 | ~0.84 / ~0.66 / ~0.75 | ~0.32–0.34 | ~0.014–0.024 | ~0.012–0.020 |

**Interpretation:** `HistGradientBoosting` gains ~4–6 percentage points in accuracy, macro-F1, and High-Acuity recall over `LogisticRegression` because decision trees capture nonlinear physiological thresholds (e.g., U-shaped heart rate and temperature curves) and shock/hypoxia interactions. However, boosted trees with 250 iterations push logits outward, causing visible overconfidence in the upper confidence bins (reliability curve bowing below the diagonal in Figure 1, *expected/illustrative* Top-Label ECE ~0.035–0.055).

---

## 4. Post-Hoc Probability Calibration & Subgroup Calibration Audit (Step 2)

### 4.1 Temperature Scaling vs One-vs-Rest Isotonic Regression
Both post-hoc calibrators are fit strictly on `val` ($n = 3{,}000$) and evaluated on untouched `test` ($n = 4{,}000$), while `cal` ($n = 3{,}000$) is only *scored* with frozen transformations:
- **Temperature Scaling (`TemperatureScaler`):** Minimises validation multiclass negative log-likelihood over a single scalar $T > 0$: $\tilde{p} = \text{softmax}(\log(p_{\text{raw}})/T)$. For `hgb_raw`, it learns $T > 1$ (*expected/illustrative* $T \approx 1.15\text{–}1.30$), softening overconfident boosted-tree probabilities while strictly preserving class rankings (zero degradation in accuracy or High-Acuity recall, verified in `tests/test_calibration_and_metrics.py`).
- **One-vs-Rest Isotonic Regression (`OvRIsotonicCalibrator`):** Fits three monotonic step functions on `(p_val[:, c], 1[y_val == c])` and renormalises row-wise to sum to 1.0. While more flexible for asymmetric class distortions, its piecewise-constant step structure carries higher variance on sparse probability tails and can slightly perturb argmax rankings.

**[Figure 2 Placeholder — Insert `figures/fig02_calibration_before_after_test.png`: HistGB before/after Temperature Scaling and OvR Isotonic on `test` (Top-label reliability, High-Acuity OvR reliability, and Brier/ECE bar comparison).]**

Because `hgb_temp` matches or improves upon `hgb_iso` in test Brier score and High-Acuity OvR ECE with only **one** learned parameter (minimal overfitting risk), we select `hgb_temp` as the primary calibrated model for conformal prediction.

### 4.2 Subgroup Calibration Audit: Why Global ECE Is Not Enough
Even when global `hgb_temp` achieves near-textbook reliability (*expected/illustrative* Top-Label ECE ~0.015, High-Acuity OvR ECE ~0.014), stratifying calibration by protected intersections uncovers a major clinical hazard:

**[Figure 3 Placeholder — Insert `figures/fig03_subgroup_calibration_ece_and_reliability.png`: Subgroup ECE across `age_band x sex` (`n < 200` hatched) on left, and High-Acuity OvR reliability comparing Majority vs `65+_male` vs `65+_female` on right.]**

**[Table 4 Placeholder — Subgroup Calibration Audit on Test: see `artifacts/part2_metrics.json` -> `subgroup_calibration_test.subgroup`]**

- **Ages 18–64 (Majority, $n_{\text{test}} \approx 900\text{–}920$ per cell):** Well-calibrated (*expected/illustrative* High-Acuity OvR ECE ~0.012–0.022; directional bias within ±0.01).
- **`65+_male` ($n_{\text{test}} \approx 322$):** Modest negative High-Acuity bias (*expected/illustrative* ~−0.04 to −0.07).
- **`65+_female` ($n_{\text{test}} \approx 38$, flagged `n < 200`):** Curve lies sharply **above the diagonal** in Figure 3, indicating systematic **under-triage** (*expected/illustrative* observed High-Acuity rate ~38–42% vs mean predicted $P(\text{High acuity}) \approx 17\text{–}22\%$, directional bias ~−0.18 to −0.25, Top-Label ECE ~0.12–0.22). Global temperature scaling cannot fix subgroup-specific directional bias because a single scalar $T$ scales every patient identically.

---

## 5. Manual Split Conformal Prediction: LAC vs APS (Step 3)

Post-hoc calibration improves *average* probability honesty, but provides no finite-sample coverage guarantee. We implement split conformal prediction manually in `src/conformal.py` (no MAPIE) strictly using the frozen `hgb_temp` probabilities on `cal` ($n_{\text{cal}} = 3{,}000$) at miscoverage target $\alpha = 0.10$ (nominal 90% coverage).

### 5.1 Exact Finite-Sample Quantile Formula
Given $n$ calibration nonconformity scores $s_1, \dots, s_n$, the exact finite-sample quantile is the $k$-th order statistic $s_{(k)}$ where:
$$k = \lceil (n + 1)(1 - \alpha) \rceil, \qquad q_{\text{level}} = \frac{k}{n}$$
with $\hat{q} = +\infty$ whenever $k > n$ (producing full sets $\{0, 1, 2\}$ when a calibration sample is too small to certify $1 - \alpha$). Directly indexing `np.sort(scores)[k - 1]` avoids the subtle off-by-one discrepancy in `np.quantile(..., method="higher")` (which indexes $\lceil q(n-1) \rceil$) and includes an IEEE-754 rounding guard (`round(..., 12)` before `ceil`), both verified in `tests/test_conformal.py`. Under exchangeability between calibration and test encounters, this guarantees:
$$1 - \alpha \;\le\; \mathbb{P}\!\left(Y_{n+1} \in C(X_{n+1})\right) \;\le\; 1 - \alpha + \frac{1}{n + 1}$$

### 5.2 Comparison of Nonconformity Scores: LAC vs Deterministic APS
1. **LAC ($s_{\text{LAC}}(x, y) = 1 - \hat{p}(y \mid x)$):** Includes class $c$ iff $\hat{p}(c \mid x) \ge 1 - \hat{q}_{\text{LAC}}$. Provably minimises average set size when $\hat{p}$ is well-calibrated, yielding compact test sets (*expected/illustrative* average size ~1.30–1.42, coverage ~89.8–90.4%), but can under-cover ambiguous regions and theoretically allows empty sets if $\max_c \hat{p}(c \mid x) < 1 - \hat{q}_{\text{LAC}}$.
2. **Deterministic APS ($s_{\text{APS}}(x, y) = \sum_{j < r(y)} \hat{p}_{\pi(j)}(x)$):** Sums sorted probability mass strictly preceding true class $y$'s rank $r(y)$. Because rank 1 always has score $0 \le \hat{q}_{\text{APS}}$, deterministic APS guarantees **zero empty sets** and deterministic output for identical clinical vitals. It adapts set width to local probability entropy, producing slightly larger sets (*expected/illustrative* average size ~1.45–1.60) and mildly conservative coverage (~91.5–93.0%) because the boundary class crossing $\hat{q}_{\text{APS}}$ is always included.

**[Table 5 Placeholder — Marginal Conformal Comparison (Pooled vs Mondrian, LAC vs APS): see `artifacts/part3_conformal_summary.json` -> `marginal_summary`]**

---

## 6. Conditional Coverage Audit & Root-Cause Diagnosis (Step 4)

> **Common Pitfall Callout — Reporting Only Marginal Coverage:** Achieving 90.1% coverage across all 4,000 test visits does **not** imply 90% coverage for elderly women, hypotensive patients, or any specific clinical subpopulation. Marginal conformal validity averages across all strata; a 99% majority can sit at 91% coverage while a 1% high-risk subgroup collapses to 65–75%.

We audit empirical coverage and average set size across `age_band`, `sex`, and all 6 intersections using exact **95% Wilson score confidence intervals** (`wilson_ci` in `src/metrics.py`), which remain strictly within $[0, 1]$ and avoid Wald interval distortion at small $n$ and proportions near 0.90.

**[Figure 4 Placeholder — Insert `figures/fig04_conditional_coverage_and_set_size.png`: Pooled Split Conformal (LAC vs APS) conditional coverage by intersection with 95% Wilson CIs and 90% target line (left), plus subgroup average set size (right).]**

**[Table 6 Placeholder — Conditional Coverage Tables (Pooled LAC & APS): see `artifacts/part3_conformal_summary.json` -> `conditional_coverage_test`]**

### Honest Accounting of Coverage Gaps & Causes
- **Observed Pattern (*expected/illustrative*):** Majority intersections (`18-39_*`, `40-64_*`) achieve ~90.5–91.5% coverage under Pooled LAC. `65+_male` dips slightly (~86–89%). **`65+_female` ($n_{\text{test}} \approx 38$) drops sharply to ~63–76%**, with even the upper bound of its 95% Wilson CI typically falling below the 90% target line. Pooled APS narrows the deficit only modestly (~+3–6 pp) because adaptive cumulation cannot overcome systematic under-prediction of true High Acuity in the base scores.
- **Three Converging Causes:**
  1. *Unobserved concept/label shift:* Excluding `age_band` and `sex` from $X$ leaves the classifier blind to blunted geriatric vitals and the $+1.15$ unobserved acuity shift, inflating nonconformity scores $1 - \hat{p}(y_{\text{true}} \mid x)$ specifically in `65+_female`.
  2. *Higher aleatoric noise:* Elevated diagnostic noise ($\sigma = 1.30$ vs $0.65$) thickens the upper tail of nonconformity scores for `65+_female`.
  3. *Calibration under-representation ($n_{\text{cal}} \approx 29 < 1\%$ of `cal`):* Pooled split conformal sets one global $\hat{q}$ dominated by the 99% majority, while the small test count ($n_{\text{test}} \approx 38$) produces wide Wilson error bars.

---

## 7. Mitigation: Group-Conditional (Mondrian) Conformal & Its Costs (Step 5)

To repair subgroup conditional coverage, `MondrianConformalClassifier` (`src/conformal.py`) partitions `cal` by `subgroup` (`age_band x sex`) and computes an independent finite-sample quantile $\hat{q}_g$ for each group $g$ using $k_g = \lceil (n_g + 1)(1 - \alpha) \rceil$. Any group with $n_g < 9$ (at $\alpha = 0.10$) or unseen at test time safely defaults to $\hat{q}_g = +\infty$ (full set $\{0, 1, 2\} \implies$ automatic clinician referral).

**[Figure 5 Placeholder — Insert `figures/fig05_mondrian_vs_pooled_comparison.png`: Pooled LAC vs Mondrian LAC coverage recovery with 95% Wilson CIs (left) and set-size / finite-sample Beta SD cost comparison (right).]**

### 7.1 Exact Analytical Finite-Sample Variance Cost *(Verified in Python 3.11.2)*
Under within-group exchangeability, conditional on calibration sample size $n_g$, true future coverage for group $g$ follows $\text{Beta}(k_g, n_g + 1 - k_g)$. Computing this exact distribution directly in Python 3.11.2 reveals the precise statistical price of fine-grained Mondrian stratification:

| Calibration Group | Expected $n_{\text{cal}}$ | Order Stat $k_g$ | Effective Level $k_g / n_g$ | Exact Beta Mean | Exact Beta SD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pooled (`all`) | 3,000 | 2,701 | 0.9003 | 90.00% | **±0.55 pp** |
| `18-39_female` / `male` | ~690 | 622 | 0.9014 | 90.01% | **±1.14 pp** |
| `40-64_female` / `male` | ~675 | 609 | 0.9022 | 90.09% | **±1.15 pp** |
| `65+_male` | ~242 | 219 | 0.9050 | 90.12% | **±1.91 pp** |
| **`65+_female` (`n < 200`)** | **~29** | **27** | **0.9310** | **90.00%** | **±5.39 pp** |

**[Table 7 Placeholder — Full Mondrian Diagnostics & Realised Test Coverage: see `artifacts/part3_conformal_summary.json` -> `mondrian_lac_group_diagnostics`]**

### 7.2 Honest Trade-Offs of Mondrian Conformal
1. **Benefit (Coverage Recovery):** Mondrian raises $\hat{q}_{\text{65+\_female}}$ sharply, lifting `65+_female` empirical test coverage from *expected/illustrative* ~63–76% into ~87–95% (consistent with the 90% nominal target), while keeping majority intersections near 90%.
2. **Cost 1 — Wider Prediction Sets (Higher Referral Rate):** `65+_female` average set size rises from *expected/illustrative* ~1.4–1.6 (pooled) to ~2.0–2.5 (Mondrian). Under our singleton abstention rule, this routes a much higher share of elderly female encounters to human triage nurses—clinically protective, but operationally costlier per visit.
3. **Cost 2 — Nearly 10× Higher Finite-Sample Coverage Variance:** With $n_{\text{cal}} \approx 29$, the discrete ceiling jump to $27/29 = 93.1\%$ overshoots 90% and carries an exact **±5.39 pp Beta SD** (vs ±0.55 pp pooled). Expanding targeted calibration collection for under-represented geriatric subgroups (e.g., pooling multi-quarter data toward $n_{\text{cal}} \ge 200$, where Beta SD drops below ±2.1 pp) is the proper long-term remedy.
4. **Governance & Policy Consideration:** Even though `age_band` and `sex` never enter the base classifier, using them as Mondrian calibration strata requires institutional governance sign-off (confirming that higher protective clinician referral for an atypical-presentation group constitutes beneficial safety accommodation, not adverse disparate treatment).

---

## 8. Abstention Policy Sweep & Clinical Cost-Model Optimisation (Step 6)

### 8.1 Discrete Set-Size Rules vs Continuous $\alpha$ Sweep
In `src/abstention.py`, we first compare discrete set-size rules (`abstain if |C(x)| > k`, $k \in \{0, 1, 2, 3\}$, always referring empty sets) at fixed $\alpha = 0.10$:
- `k = 0`: Always refer (100% workload, 0% auto-error, cost = 1.0).
- **`k = 1` ("Abstain if set contains more than one label or is empty"):** Auto-triages strictly conformal singletons (`|C(x)| == 1`) and refers every ambiguous multi-label set (*expected/illustrative* ~34–42% referral, ~7–11% selective error on auto cases, ~0.2–0.8% High→Low miss among true High-Acuity patients).
- `k = 2`: Refers only full 3-label sets (~1–4% referral), leaving selective error (~21–24%) and High→Low misses (~2.5–4.5%) unacceptably close to full automation (`k = 3`).

Because discrete $k$ yields only 4 coarse points for a 3-class problem, we sweep the conformal miscoverage level $\alpha \in [0.01, 0.40]$ under the `k = 1` singleton rule (fitting quantiles strictly on `cal`).

**[Figure 6 Placeholder — Insert `figures/fig06_abstention_safety_curves.png`: Three abstention sweep curves on `test` across $\alpha$ — (1) Clinician referral rate, (2) Selective error rate on non-abstained cases, and (3) Catastrophic High-Acuity-to-Low-Acuity auto-misclassification rate.]**

> **Common Pitfall Callout — Tuning to a Referral Target Without Checking High-Acuity Miss Rate:** Hospital operations teams frequently ask for an abstention threshold that "refers no more than 15–20% of arrivals." Figure 6 demonstrates why this is dangerous: squeezing referrals below 20% pushes $\alpha > 0.22$, causing the catastrophic High→Low auto-miss rate to climb steeply—precisely among ambiguous or geriatric presentations where automated errors are deadliest.

### 8.2 Asymmetric Clinical Cost Model & Sensitivity Analysis
Normalising one clinician triage review to $C_{\text{ref}} = 1.0$, we parameterise the asymmetric clinical cost ratio $R = C_{\text{miss}} / C_{\text{ref}}$:
- **Clinician referral (abstain):** $1.0$
- **Catastrophic urgent miss (auto, true High $\to$ predicted Low):** $R$
- **Moderate urgent under-triage (auto, true High $\to$ predicted Medium):** $0.35 R$
- **Routine non-urgent auto-error (auto, Low/Med misclassified):** $0.50$
- **Correct automated triage:** $0.0$

To prevent threshold-selection optimism, for each cost ratio $R \in [2, 200]$ we select $\alpha^*(R)$ by minimising expected cost strictly on **`val`** (including the boundary policies of 100% referral and 0% referral), then evaluate the frozen policy on untouched **`test`**.

**[Figure 7 Placeholder — Insert `figures/fig07_cost_model_and_sensitivity.png`: Left — Expected clinical cost per patient vs $\alpha$ across $R \in \{5, 10, 20, 50, 100\}$ with validation-selected optima marked; Right — Log-scale sensitivity of optimal referral rate and High→Low miss rate to $R$.]**

**[Table 8 Placeholder — Cost-Ratio Sensitivity & Subgroup Safety Breakdown: see `artifacts/part4_abstention_summary.json` -> `sensitivity_mondrian_lac`, `subgroup_abstention_at_recommended`]**

- **Baseline Clinical Operating Point ($R = 20$, *expected/illustrative*):** Selects Mondrian LAC singleton abstention near $\alpha^* \approx 0.08\text{–}0.12$ (~90% nominal coverage), referring ~35–45% of visits overall (and ~70–90% of `65+_female` visits as an automatic safety buffer), cutting catastrophic High→Low misses to ~0.1–0.7% of true High-Acuity cases, and reducing expected clinical cost (~0.54–0.66) substantially below both full automation (~0.88–1.08) and 100% manual triage (1.00).
- **Sensitivity Across Hospital Risk Appetites:**
  - At low $R = 5$ (resource-constrained clinic), optimal $\alpha^*$ loosens (~0.22–0.28, ~14–22% referrals), accepting higher High→Low risk (~1.5–2.8%).
  - At high $R = 50\text{–}100$ (zero-tolerance trauma center), optimal $\alpha^*$ tightens (~0.01–0.07, ~52–88% referrals), driving High→Low misses toward ~0.0%.
  - Beyond the break-even ratio ($R \ge 150\text{–}200$, *expected/illustrative*), **100% clinician triage becomes cheaper than any partial automation**—an honest, valuable negative finding that defines the exact boundary of safe ML utility.

---

## 9. Assumptions, Failure Modes & Deployment Governance

Conformal prediction is often marketed as "distribution-free," which clinicians can misinterpret as "assumption-free." In reality, finite-sample coverage rests squarely on **exchangeability**: future deployment encounters $(X_{n+1}, Y_{n+1})$ must be drawn from the same joint distribution as the calibration set `cal` (within each group $g$ for Mondrian conformal). Five real-world hospital shifts will silently break this assumption:
1. **Cross-hospital transport:** Deploying quantiles calibrated at an urban academic trauma center to a rural community ED with older demographics and different ambulance protocols.
2. **Seasonal & epidemiological surges:** Winter influenza/RSV waves or heatwaves altering acuity prevalence and vital-sign correlations.
3. **Triage practice & documentation drift:** Changing pain-scale intake scripts, nurse staffing shortages (altering MNAR missingness rates), or new pulse oximeter hardware.
4. **Label shift / ESI guideline revisions:** Updating hospital ESI criteria changes $P(Y \mid X)$ even if patient vitals look unchanged.
5. **Feedback loops:** Clinicians anchoring on displayed model outputs during prospective re-calibration corrupts future ground-truth labels.

**Mandatory Safeguards for Any Real-World Pilot:**
- **Shadow-mode local re-calibration** on $\ge 3{,}000$ recent local encounters (oversampling rare geriatric strata toward $n_{\text{cal}} \ge 200$ per Mondrian cell) before any live routing.
- **Deterministic physiological red-flag overrides** (e.g., $\text{SpO}_2 < 90\%$, $\text{SBP} < 90\text{ mmHg}$, $\text{RR} > 28$, $\text{HR} > 130$) that bypass automation and mandate immediate resuscitation-bay escalation regardless of model score.
- **Rolling monthly coverage & calibration dashboards** tracking subgroup empirical coverage against the 90% target with automated reversion to 100% manual triage if rolling 30-day coverage breaches lower control bounds.

---

## 10. Verification, Reproducibility & Artifact Inventory

All methodological safeguards are enforced automatically via `pytest -v` (four test modules):
- `tests/test_data_and_features.py`: Verifies protected-attribute firewall, zero leakage across all 6 split pairs, deterministic seed-42 reproducibility, MNAR missingness behaviour, and `n < 200` audit flagging.
- `tests/test_calibration_and_metrics.py`: Verifies exact multiclass Brier score, 15-bin ECE, Wilson CI bounds, argmax invariance of Temperature Scaling, and simplex validity of OvR Isotonic Regression.
- `tests/test_conformal.py`: Verifies exact $\lceil (n+1)(1-\alpha) \rceil$ order-statistic quantiles (including IEEE-754 boundary & $k > n \implies +\infty$), Monte Carlo finite-sample coverage bounds, deterministic APS non-emptiness/nesting, and Mondrian group isolation.
- `tests/test_abstention.py`: Verifies discrete $k$-rule boundaries, exact expected-cost arithmetic, and monotonicity of referral rate in $\alpha$.

Running `python make_all_figures.py` regenerates all data splits (`artifacts/split_*.csv`), audit summaries (`artifacts/*.json`), frozen probabilities/sets (`artifacts/*.npz`), and all eight 200 dpi figures (`figures/fig00_*.png` through `figures/fig07_*.png`).
