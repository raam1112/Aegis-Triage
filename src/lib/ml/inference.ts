/**
 * Live Single-Patient Triage Inference Engine.
 *
 * Executes the EXACT same fitted preprocessing, classifier (Gradient Boosting or
 * Logistic Regression), post-hoc calibrator (None / Temperature / Isotonic),
 * finite-sample conformal quantile (Standard pooled or Mondrian group-conditional),
 * and k-threshold abstention rule used across the dashboard.
 *
 * Hard firewall: protected attributes (`age_band`, `sex`) NEVER enter the
 * classifier or calibrator—they are used solely to look up the group-specific
 * Mondrian conformal quantile `q_hat_g` when `conformalMode === 'mondrian'`.
 *
 * Audit isolation: custom cases are pure stateless evaluations and never mutate
 * cohort splits, calibration scores, or audit statistics.
 */

import { buildAbstentionDecisions } from './abstention';
import { PredSet, computeLacScores, setCardinality } from './conformal';
import {
  AgeBand,
  SexValue,
  assertNoProtectedAttributes,
} from './data';
import { ProbVec, argmax3 } from './metrics';
import {
  ClinicalInput,
  HistGradientBoostingTriage,
  LogisticRegressionTriage,
  OvRIsotonicCalibrator,
  SerializedInferenceBundle,
  applyTemperatureToProbs,
} from './models';
import { TriageDashboardData } from './pipeline';
import { CalMethodChoice, CalModelChoice, quantileFromSorted } from './clientEval';

export type ConformalMode = 'standard' | 'mondrian';

export interface ActivePipelineSettings {
  classifierModel: CalModelChoice;
  calibrationMethod: CalMethodChoice;
  temperatureT: number;
  conformalMode: ConformalMode;
  alpha: number;
  setSizeK: number;
}

export interface HydratedInferenceEngine {
  logreg: LogisticRegressionTriage;
  gboost: HistGradientBoostingTriage;
  logregIsotonic: OvRIsotonicCalibrator;
  gboostIsotonic: OvRIsotonicCalibrator;
}

export interface ActiveCalibrationScorePool {
  allSorted: number[];
  byGroupSorted: Record<string, number[]>;
}

export interface SingleCasePrediction {
  rawProbs: ProbVec;
  calibratedProbs: ProbVec;
  firstChoice: 0 | 1 | 2;
  nonconformityScores: ProbVec;
  qHat: number;
  predSet: PredSet;
  setSize: number;
  finalAction: 'auto' | 'refer';
  autoUrgency: 0 | 1 | 2 | null;
  reason: string;
  conformalMode: ConformalMode;
  effectiveGroup: string | null;
  nCalUsed: number;
  painMissing: boolean;
}

const URGENCY_NAMES: Record<0 | 1 | 2, string> = {
  0: 'Low',
  1: 'Medium',
  2: 'High',
};

// WeakMap cache so rehydrating a TriageDashboardData bundle happens once per payload
const engineCache = new WeakMap<SerializedInferenceBundle, HydratedInferenceEngine>();

export function hydrateInferenceEngine(bundle: SerializedInferenceBundle): HydratedInferenceEngine {
  const cached = engineCache.get(bundle);
  if (cached) return cached;
  const hydrated: HydratedInferenceEngine = {
    logreg: LogisticRegressionTriage.fromSerialized(bundle.logreg),
    gboost: HistGradientBoostingTriage.fromSerialized(bundle.gboost),
    logregIsotonic: OvRIsotonicCalibrator.fromSerialized(bundle.logregIsotonic),
    gboostIsotonic: OvRIsotonicCalibrator.fromSerialized(bundle.gboostIsotonic),
  };
  engineCache.set(bundle, hydrated);
  return hydrated;
}

/**
 * Compute calibration-split LAC nonconformity scores (`s = 1 - p(y_true)`) for the
 * active `(classifierModel, calibrationMethod, temperatureT)` so conformal cutoffs
 * remain mathematically matched to whichever classifier/calibrator is active.
 */
export function computeActiveCalScoresSorted(
  data: TriageDashboardData,
  classifierModel: CalModelChoice,
  calibrationMethod: CalMethodChoice,
  temperatureT: number,
): ActiveCalibrationScorePool {
  // Fast path: default dashboard pipeline (gboost + optimal T*) uses pre-sorted buffers
  if (
    classifierModel === 'gboost' &&
    calibrationMethod === 'temperature' &&
    Math.abs(temperatureT - data.temperatures.gboost) < 1e-6
  ) {
    return {
      allSorted: data.calLacScoresSorted,
      byGroupSorted: data.calGroupLacScoresSorted,
    };
  }

  const raw = classifierModel === 'gboost' ? data.gboostCalRaw : data.logregCalRaw;
  const iso = classifierModel === 'gboost' ? data.gboostCalIso : data.logregCalIso;

  let calProbs: ProbVec[];
  if (calibrationMethod === 'none') {
    calProbs = raw;
  } else if (calibrationMethod === 'isotonic') {
    calProbs = iso;
  } else {
    calProbs = applyTemperatureToProbs(raw, temperatureT);
  }

  const n = data.calLabels.length;
  const allSorted = new Array<number>(n);
  const byGroupSorted: Record<string, number[]> = {};
  for (let i = 0; i < n; i++) {
    const s = 1 - calProbs[i][data.calLabels[i]];
    allSorted[i] = s;
    const g = data.calSubgroups[i];
    if (!byGroupSorted[g]) byGroupSorted[g] = [];
    byGroupSorted[g].push(s);
  }
  allSorted.sort((a, b) => a - b);
  for (const grp of Object.keys(byGroupSorted)) {
    byGroupSorted[grp].sort((a, b) => a - b);
  }
  return { allSorted, byGroupSorted };
}

/**
 * Run exact fitted-model classification + calibration for a single patient.
 * Protected attributes are strictly forbidden from `clinicalInput`.
 */
export function predictCalibratedSingle(
  bundle: SerializedInferenceBundle,
  clinicalInput: ClinicalInput,
  classifierModel: CalModelChoice,
  calibrationMethod: CalMethodChoice,
  temperatureT: number,
): { rawProbs: ProbVec; calibratedProbs: ProbVec } {
  // Hard runtime firewall: guarantee no protected attribute is attached to clinicalInput
  assertNoProtectedAttributes(Object.keys(clinicalInput));

  // Build clean 7-feature clinical payload explicitly
  const cleanClinical: ClinicalInput = {
    heart_rate: clinicalInput.heart_rate,
    systolic_bp: clinicalInput.systolic_bp,
    resp_rate: clinicalInput.resp_rate,
    spo2: clinicalInput.spo2,
    temperature: clinicalInput.temperature,
    pain_score: clinicalInput.pain_score,
    arrival_mode: clinicalInput.arrival_mode,
  };

  const engine = hydrateInferenceEngine(bundle);
  const rawProbs =
    classifierModel === 'gboost'
      ? engine.gboost.predictProbaSingle(cleanClinical)
      : engine.logreg.predictProbaSingle(cleanClinical);

  let calibratedProbs: ProbVec;
  if (calibrationMethod === 'none') {
    calibratedProbs = [rawProbs[0], rawProbs[1], rawProbs[2]];
  } else if (calibrationMethod === 'isotonic') {
    calibratedProbs =
      classifierModel === 'gboost'
        ? engine.gboostIsotonic.transformSingle(rawProbs)
        : engine.logregIsotonic.transformSingle(rawProbs);
  } else {
    calibratedProbs = applyTemperatureToProbs([rawProbs], temperatureT)[0];
  }

  return { rawProbs, calibratedProbs };
}

/**
 * End-to-end single-case triage inference:
 * Preprocessing -> Classifier -> Calibration -> Split/Mondrian Conformal -> Abstention Policy.
 */
export function predictSingleCase(
  data: TriageDashboardData,
  clinicalInput: ClinicalInput,
  settings: ActivePipelineSettings,
  mondrianSubgroup?: { ageBand: AgeBand; sex: SexValue },
): SingleCasePrediction {
  const { rawProbs, calibratedProbs } = predictCalibratedSingle(
    data.inferenceBundle,
    clinicalInput,
    settings.classifierModel,
    settings.calibrationMethod,
    settings.temperatureT,
  );

  const firstChoice = argmax3(calibratedProbs);
  const nonconformityScores = computeLacScores(calibratedProbs);

  const scorePool = computeActiveCalScoresSorted(
    data,
    settings.classifierModel,
    settings.calibrationMethod,
    settings.temperatureT,
  );

  let qHat: number;
  let effectiveGroup: string | null = null;
  let nCalUsed = scorePool.allSorted.length;

  if (settings.conformalMode === 'mondrian' && mondrianSubgroup) {
    effectiveGroup = `${mondrianSubgroup.ageBand}_${mondrianSubgroup.sex}`;
    const groupScores = scorePool.byGroupSorted[effectiveGroup];
    if (groupScores && groupScores.length > 0) {
      qHat = quantileFromSorted(groupScores, settings.alpha);
      nCalUsed = groupScores.length;
    } else {
      qHat = Number.POSITIVE_INFINITY;
      nCalUsed = 0;
    }
  } else {
    qHat = quantileFromSorted(scorePool.allSorted, settings.alpha);
  }

  const thr = qHat + 1e-12;
  const predSet: PredSet = [
    nonconformityScores[0] <= thr,
    nonconformityScores[1] <= thr,
    nonconformityScores[2] <= thr,
  ];
  const setSize = setCardinality(predSet);

  // Use the exact same abstention decision function as the Abstention Console
  const k = settings.setSizeK;
  const { abstain, yHat } = buildAbstentionDecisions(
    [predSet],
    [calibratedProbs],
    k,
    k < 3,
  );
  const referred = abstain[0];
  const decidedClass = yHat[0];

  let reason: string;
  if (k <= 0) {
    reason = 'Abstention cutoff k = 0 routes all cases to a clinician.';
  } else if (referred && setSize === 0) {
    reason = `Empty prediction set: no urgency class met the active conformal cutoff (q̂ = ${
      Number.isFinite(qHat) ? qHat.toFixed(3) : '∞'
    }).`;
  } else if (referred) {
    reason = `Prediction set contains ${setSize} plausible labels, exceeding the k = ${k} cutoff.`;
  } else if (k >= 3) {
    reason = `Abstention is off (k = 3), so the model's top choice (${URGENCY_NAMES[decidedClass]}) is accepted automatically.`;
  } else if (setSize === 1) {
    reason = `Exactly one label (${URGENCY_NAMES[decidedClass]}) qualifies under the k = ${k} rule.`;
  } else {
    reason = `Prediction set size (${setSize}) is within the active k = ${k} auto-triage limit.`;
  }

  return {
    rawProbs,
    calibratedProbs,
    firstChoice,
    nonconformityScores,
    qHat,
    predSet,
    setSize,
    finalAction: referred ? 'refer' : 'auto',
    autoUrgency: referred ? null : decidedClass,
    reason,
    conformalMode: settings.conformalMode,
    effectiveGroup,
    nCalUsed,
    painMissing: clinicalInput.pain_score === null,
  };
}
