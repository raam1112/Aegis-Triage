# CLINICAL DECISION MEMO
**To:** Emergency Department Medical Director, Chief Nursing Officer & Clinical AI Governance Committee  
**From:** Clinical Data Science & Biostatistics Team  
**Subject:** Recommendation on Safe Abstention ("Refer-to-Clinician") Threshold for Automated ED Triage Support  
**Status:** Pre-Deployment Policy Brief *(Based on Synthetic Validation Cohort, $n = 20{,}000$; Local Shadow Calibration Required Before Go-Live)*

---

## 1. Bottom-Line Recommendation
We recommend deploying the calibrated triage classifier (`HistGradientBoosting` + Temperature Scaling) **only** behind a **Group-Conditional (Mondrian) Conformal Abstention Layer** using the **singleton rule**:
- **Auto-triage ONLY** when the safety layer narrows the patient's plausible urgency to **one single acuity level** (Low, Medium, or High).
- **Automatically refer to a triage nurse** whenever **two or more acuity levels remain plausible** (or when physiology is so unusual that zero labels fit), AND always trigger hard bedside red-flag overrides (e.g., $\text{SpO}_2 < 90\%$, $\text{SBP} < 90\text{ mmHg}$, $\text{RR} > 28$).
- **Recommended Operating Threshold:** Conformal error tolerance **$\alpha^* \approx 0.10$** (90% nominal coverage target), selected to minimise expected clinical harm assuming missing a High-Acuity patient is **20× costlier** than an extra triage nurse review ($C_{\text{miss}} / C_{\text{ref}} = 20$).

---

## 2. Expected Operational Workload & Patient Safety Impact
*(All figures below are **expected/illustrative** from our synthetic benchmark; exact site metrics must be confirmed during a 4-week local shadow pilot before clinical activation.)*

| Metric | Full Automation (No Safety Layer) | **Recommended Policy ($\alpha^* \approx 0.10$, Mondrian Singleton)** | 100% Manual Nurse Triage |
| :--- | :---: | :---: | :---: |
| **Patients Referred to Triage Nurse** | 0% | **~35% – 45%** *(~55–65% auto-triaged)* | 100% |
| **Error Rate Among Auto-Triaged Patients** | ~22% – 24% | **~6% – 10%** *(cut by >60%)* | N/A |
| **High-Acuity Patients Auto-Sent to Low Acuity** | ~3.0% – 5.0% | **~0.1% – 0.7%** *(near-eliminated)* | 0% (human baseline) |
| **Elderly Female (`65+_female`) Referral Rate** | 0% *(high under-triage risk)* | **~70% – 90%** *(protective safety buffer)* | 100% |

**Why Group-Conditional (Mondrian) Calibration Is Essential:** Standard ("pooled") safety thresholds achieved ~90% overall coverage while dropping to **~63–76%** (*expected/illustrative*) for women aged 65+—because older female patients frequently present with blunted fever, heart rate, or pain despite serious illness. Mondrian calibration corrects this blind spot by automatically referring a higher fraction of elderly female patients to a human nurse instead of risking silent under-triage. Because our calibration count for `65+_female` was small ($n_{\text{cal}} \approx 29$), its statistical uncertainty remains wide (±5.4 percentage points); local shadow data should collect at least **200 encounters per age-sex group** prior to full launch.

**Sensitivity to Clinical Risk Tolerance:** If leadership judges a missed urgent patient to be **50×–100×** costlier than a nurse review, the optimal threshold tightens to $\alpha^* \approx 0.02\text{–}0.06$ (referring ~55–85% of visits, pushing catastrophic High→Low misses toward ~0.0%). Beyond a ratio of ~150–200×, automated triage no longer saves expected cost over 100% human triage.

---

## 3. What "90% Coverage" Means—And What It Does NOT Mean

> **CRITICAL PATIENT-SAFETY INTERPRETATION:**  
> **90% conformal coverage is a long-run statistical average across exchangeable patient encounters—it is NOT a 90% guarantee for any individual patient standing at the triage desk.** Even when the system works exactly as designed, roughly 1 in 10 encounters on average will have a true acuity outside the model's prediction set, and an individual patient with an unusual presentation (e.g., silent MI, occult sepsis, rare toxidrome) may carry much higher personal risk. Clinicians retain full override authority on every encounter.

---

## 4. Assumptions Behind the Guarantee & What Would Break It
The safety layer's mathematical guarantee depends on **exchangeability**: new patients arriving tomorrow must look statistically like the historical calibration patients used to set the thresholds. **The guarantee breaks immediately under any of the following real-world changes:**
1. **Moving to a New Hospital or Satellite Clinic:** Different patient demographics, ambulance transfer patterns, or community disease prevalence invalidate prior thresholds.
2. **Seasonal & Outbreak Shifts:** Winter flu/RSV surges, summer heatwaves, or mass-casualty events alter both vital-sign patterns and true High-Acuity rates.
3. **Changed Triage Practice or Equipment:** Switching pulse oximeter vendors, altering how nurses record pain scores, or adopting updated ESI acuity definitions shifts the relationship between vitals and urgency.
4. **Staffing-Induced Missingness Changes:** During overcrowded shifts, skipped vital-sign entries behave differently from baseline calibration shifts.

**Required Go-Live Guardrails:** (1) Re-calibrate strictly on recent local hospital data in silent shadow mode; (2) enforce hard physiological red-flag overrides; (3) audit subgroup coverage monthly with an automatic fail-safe reverting to 100% manual triage if rolling coverage drops below 85% overall or in any demographic stratum.
