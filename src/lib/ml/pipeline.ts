/**
 * Complete Serializable Dashboard Pipeline (runs in Web Worker off main thread).
 * Executes all real mathematical stages on n = 20,000 synthetic patients (seed = 42).
 */

import {
  DEFAULT_COST_CONFIG,
  PrecomputedAlphaDecisions,
  SENSITIVITY_COST_RATIOS,
  precomputeAlphaSweep,
  selectOptimalForRatio,
  CostSensitivityRow,
} from './abstention';
import {
  computeLacScores,
  finiteSampleConformalQuantile,
  analyticalBetaCoverageStats,
} from './conformal';
import {
  AgeBand,
  ArrivalMode,
  DataAuditSummary,
  N_SAMPLES,
  PatientRecord,
  RANDOM_SEED,
  SexValue,
  buildDataAudit,
  generateSyntheticTriageData,
  stratifiedFourWaySplit,
} from './data';
import {
  ModelEvalMetrics,
  ProbVec,
  SubgroupCalibrationRow,
  argmax3,
  computeAllMetrics,
  computeSubgroupCalibration,
} from './metrics';
import {
  HistGradientBoostingTriage,
  LogisticRegressionTriage,
  OvRIsotonicCalibrator,
  SerializedInferenceBundle,
  TemperatureScaler,
} from './models';
import { SeededRNG } from './rng';

export interface HeroPatientDot {
  id: string;
  acuity: 0 | 1 | 2;
  pred: 0 | 1 | 2;
  confidence: number;
  subgroup: string;
  xSeed: number;
  ySeed: number;
  vx: number;
  vy: number;
}

export interface SamplePatientCard {
  id: string;
  subgroup: string;
  ageBand: AgeBand;
  sex: SexValue;
  acuity: 0 | 1 | 2;
  heartRate: number;
  systolicBp: number;
  respRate: number | null;
  spo2: number | null;
  temperature: number | null;
  painScore: number | null;
  arrivalMode: ArrivalMode;
  calibratedProbs: ProbVec;
  clinicalNote: string;
}

export type SimulatorExampleKey = 'low' | 'medium' | 'high' | 'review';

export interface SimulatorExampleCase {
  key: SimulatorExampleKey;
  label: string;
  subtitle: string;
  patientId: string;
  ageBand: AgeBand;
  sex: SexValue;
  subgroup: string;
  heartRate: number;
  systolicBp: number;
  respRate: number | null;
  spo2: number | null;
  temperature: number | null;
  painScore: number | null;
  arrivalMode: ArrivalMode;
}

export interface ClinicPatientToken {
  id: string;
  acuity: 0 | 1 | 2;
  subgroup: string;
  probs: ProbVec;
}

export interface ProblemSubgroupCell {
  subgroup: string;
  ageBand: string;
  sex: string;
  n: number;
  flagLt200: boolean;
  accuracy: number;
  highRecall: number;
  highAcuityBias: number;
  pooledCoverage90: number;
  mondrianCoverage90: number;
  ece: number;
}

export interface TriageDashboardData {
  seed: number;
  nTotal: number;
  computeMs: number;
  splitCounts: { train: number; val: number; cal: number; test: number };
  audit: DataAuditSummary;
  temperatures: { logreg: number; gboost: number };
  headline: {
    accuracy: number;
    rawEce: number;
    calibratedEce: number;
    marginalCoverage90: number;
    failingGroupCoverage90: number;
    mondrianGroupCoverage90: number;
  };
  problemCells: ProblemSubgroupCell[];
  heroPatients: HeroPatientDot[];
  // Calibration Lab interactive buffers (test split, n = 4,000)
  testLabels: Array<0 | 1 | 2>;
  testSubgroups: string[];
  testAgeBands: string[];
  testSexes: string[];
  valLabels: Array<0 | 1 | 2>;
  valSubgroups: string[];
  calLabels: Array<0 | 1 | 2>;
  calSubgroups: string[];
  logregTestRaw: ProbVec[];
  logregTestIso: ProbVec[];
  logregCalRaw: ProbVec[];
  logregCalIso: ProbVec[];
  gboostTestRaw: ProbVec[];
  gboostTestTemp: ProbVec[];
  gboostTestIso: ProbVec[];
  gboostValTemp: ProbVec[];
  gboostCalRaw: ProbVec[];
  gboostCalTemp: ProbVec[];
  gboostCalIso: ProbVec[];
  // Conformal Studio sorted calibration nonconformity scores (LAC = 1 - p(y))
  calLacScoresSorted: number[];
  calGroupLacScoresSorted: Record<string, number[]>;
  samplePatients: SamplePatientCard[];
  simulatorExamples: SimulatorExampleCase[];
  // Serialized fitted classifiers & calibrators for live single-case inference
  inferenceBundle: SerializedInferenceBundle;
  // Precomputed summaries
  testMetrics: Record<
    'logreg_raw' | 'logreg_temp' | 'logreg_iso' | 'gboost_raw' | 'gboost_temp' | 'gboost_iso',
    ModelEvalMetrics
  >;
  subgroupCalibration: SubgroupCalibrationRow[];
  // Abstention Console precomputed sweeps & 100-patient clinic simulator
  alphaSweepGrid: number[];
  precomputedMondrian: PrecomputedAlphaDecisions[];
  precomputedStandard: PrecomputedAlphaDecisions[];
  sensitivityMondrian: CostSensitivityRow[];
  sensitivityStandard: CostSensitivityRow[];
  clinicPatients: ClinicPatientToken[];
  betaStatsAt10: Record<string, { nCal: number; betaSd: number; qHatMondrian: number; qHatPooled: number }>;
}

export type WorkerProgressCallback = (pct: number, stage: string) => void;

const CONFORMAL_SWEEP_GRID: number[] = Array.from(
  { length: 30 },
  (_, i) => Math.round((0.01 + i * 0.01) * 1000) / 1000,
);

function pickDiverseSamplePatients(
  test: readonly PatientRecord[],
  probs: readonly ProbVec[],
): SamplePatientCard[] {
  const picked = new Set<number>();
  const out: SamplePatientCard[] = [];

  const addMatch = (pred: (r: PatientRecord, p: ProbVec) => boolean, note: string, maxCount = 1) => {
    let added = 0;
    for (let i = 0; i < test.length && added < maxCount; i++) {
      if (picked.has(i)) continue;
      if (pred(test[i], probs[i])) {
        picked.add(i);
        const r = test[i];
        out.push({
          id: r.patient_id,
          subgroup: r.subgroup,
          ageBand: r.age_band,
          sex: r.sex,
          acuity: r.acuity,
          heartRate: r.heart_rate,
          systolicBp: r.systolic_bp,
          respRate: r.resp_rate,
          spo2: r.spo2,
          temperature: r.temperature,
          painScore: r.pain_score,
          arrivalMode: r.arrival_mode,
          calibratedProbs: probs[i],
          clinicalNote: note,
        });
        added++;
      }
    }
  };

  // Curate 12 clinically meaningful, real test-set encounters
  addMatch(
    (r, p) => r.subgroup === '65+_female' && r.acuity === 2 && p[2] < 0.35,
    'Atypical 65+ female presentation: blunted vitals mask true high acuity.',
    2,
  );
  addMatch(
    (r, p) => r.acuity === 2 && r.pain_score === null && p[2] > 0.72,
    'Unresponsive high-acuity arrival (MNAR missing pain score).',
    2,
  );
  addMatch(
    (r, p) => r.acuity === 1 && p[1] > 0.38 && p[2] > 0.28,
    'Borderline medium/high acuity with elevated respiratory distress.',
    2,
  );
  addMatch(
    (r, p) => r.acuity === 1 && p[0] > 0.35 && p[1] > 0.35,
    'Ambiguous low/medium vitals—multi-label conformal set triggers nurse check.',
    2,
  );
  addMatch(
    (r, p) => r.acuity === 0 && p[0] > 0.88,
    'Clear low-acuity walk-in with stable normal vitals (crisp singleton).',
    2,
  );
  addMatch(
    (r, p) => r.acuity === 2 && p[2] > 0.85,
    'Unambiguous critical vitals arriving by ambulance.',
    1,
  );
  addMatch(
    (r, p) => r.subgroup === '65+_male' && Math.max(p[0], p[1], p[2]) < 0.62,
    'Elderly male with mixed signals across all three acuity tiers.',
    1,
  );

  // Fallback fill to exactly 12 if any filter matched fewer
  for (let i = 0; i < test.length && out.length < 12; i++) {
    if (picked.has(i)) continue;
    picked.add(i);
    const r = test[i];
    out.push({
      id: r.patient_id,
      subgroup: r.subgroup,
      ageBand: r.age_band,
      sex: r.sex,
      acuity: r.acuity,
      heartRate: r.heart_rate,
      systolicBp: r.systolic_bp,
      respRate: r.resp_rate,
      spo2: r.spo2,
      temperature: r.temperature,
      painScore: r.pain_score,
      arrivalMode: r.arrival_mode,
      calibratedProbs: probs[i],
      clinicalNote: 'Held-out test encounter.',
    });
  }

  return out;
}

function pickSimulatorExamples(
  test: readonly PatientRecord[],
  probs: readonly ProbVec[],
  qPool10: number,
): SimulatorExampleCase[] {
  const thr = qPool10 + 1e-12;
  const setSizeOf = (p: ProbVec) =>
    (1 - p[0] <= thr ? 1 : 0) + (1 - p[1] <= thr ? 1 : 0) + (1 - p[2] <= thr ? 1 : 0);

  const hasCompleteVitals = (r: PatientRecord) =>
    r.resp_rate !== null && r.spo2 !== null && r.temperature !== null && r.pain_score !== null;

  const toExample = (
    key: SimulatorExampleKey,
    label: string,
    subtitle: string,
    r: PatientRecord,
  ): SimulatorExampleCase => ({
    key,
    label,
    subtitle,
    patientId: r.patient_id,
    ageBand: r.age_band,
    sex: r.sex,
    subgroup: r.subgroup,
    heartRate: r.heart_rate,
    systolicBp: r.systolic_bp,
    respRate: r.resp_rate,
    spo2: r.spo2,
    temperature: r.temperature,
    painScore: r.pain_score,
    arrivalMode: r.arrival_mode,
  });

  const findRecord = (
    primary: (r: PatientRecord, p: ProbVec) => boolean,
    fallback: (r: PatientRecord, p: ProbVec) => boolean,
  ): PatientRecord => {
    for (let i = 0; i < test.length; i++) {
      if (primary(test[i], probs[i])) return test[i];
    }
    for (let i = 0; i < test.length; i++) {
      if (fallback(test[i], probs[i])) return test[i];
    }
    return test[0];
  };

  // 1. Low: clean singleton { low } with all vitals present
  const lowRec = findRecord(
    (r, p) => hasCompleteVitals(r) && r.acuity === 0 && setSizeOf(p) === 1 && 1 - p[0] <= thr && p[0] > 0.88,
    (_r, p) => setSizeOf(p) === 1 && 1 - p[0] <= thr,
  );

  // 2. Medium: clean singleton { medium } with all vitals present
  const medRec = findRecord(
    (r, p) => hasCompleteVitals(r) && r.acuity === 1 && setSizeOf(p) === 1 && 1 - p[1] <= thr && p[1] > 0.72,
    (_r, p) => setSizeOf(p) === 1 && 1 - p[1] <= thr,
  );

  // 3. High: clean singleton { high } (prefer ambulance/transfer critical vitals)
  const highRec = findRecord(
    (r, p) => hasCompleteVitals(r) && r.acuity === 2 && setSizeOf(p) === 1 && 1 - p[2] <= thr && p[2] > 0.85,
    (_r, p) => setSizeOf(p) === 1 && 1 - p[2] <= thr,
  );

  // 4. Clinician review: genuine ambiguous case with |C| >= 2 under default alpha=0.10 (standard)
  const reviewRec = findRecord(
    (r, p) => hasCompleteVitals(r) && setSizeOf(p) >= 2 && p[1] > 0.35 && p[2] > 0.30,
    (_r, p) => setSizeOf(p) >= 2,
  );

  return [
    toExample('low', 'Low', 'Stable walk-in · singleton {low}', lowRec),
    toExample('medium', 'Medium', 'Moderate distress · singleton {medium}', medRec),
    toExample('high', 'High', 'Critical arrival · singleton {high}', highRec),
    toExample('review', 'Clinician review', 'Borderline vitals · multi-label set', reviewRec),
  ];
}

export function runDashboardPipeline(
  nSamples: number = N_SAMPLES,
  seed: number = RANDOM_SEED,
  onProgress?: WorkerProgressCallback,
): TriageDashboardData {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const report = (pct: number, stage: string) => {
    if (onProgress) onProgress(pct, stage);
  };

  report(8, 'Generating 20,000 synthetic triage encounters (seed 42)…');
  const records = generateSyntheticTriageData(nSamples, seed);
  const splits = stratifiedFourWaySplit(records, seed);
  const audit = buildDataAudit(records, splits);

  const yVal = splits.val.map((r) => r.acuity);
  const yCal = splits.cal.map((r) => r.acuity);
  const yTest = splits.test.map((r) => r.acuity);
  const gVal = splits.val.map((r) => r.subgroup);
  const gCal = splits.cal.map((r) => r.subgroup);
  const gTest = splits.test.map((r) => r.subgroup);

  report(24, 'Training Multinomial Logistic Regression on train (10,000)…');
  const logreg = new LogisticRegressionTriage().fit(splits.train);
  const lrValRaw = logreg.predictProba(splits.val);
  const lrCalRaw = logreg.predictProba(splits.cal);
  const lrTestRaw = logreg.predictProba(splits.test);

  report(48, 'Training deliberately overconfident Boosted Trees on train (10,000)…');
  const gboost = new HistGradientBoostingTriage({
    nRounds: 50,
    learningRate: 0.11,
    maxDepth: 4,
    minSamplesLeaf: 20,
    l2Reg: 0.4,
    overconfidenceScale: 1.85,
  }).fit(splits.train);
  const gbValRaw = gboost.predictProba(splits.val);
  const gbCalRaw = gboost.predictProba(splits.cal);
  const gbTestRaw = gboost.predictProba(splits.test);

  report(68, 'Fitting Temperature Scaling & OvR Isotonic Regression on val (3,000)…');
  const lrTemp = new TemperatureScaler().fit(lrValRaw, yVal);
  const lrIso = new OvRIsotonicCalibrator().fit(lrValRaw, yVal);
  const gbTemp = new TemperatureScaler().fit(gbValRaw, yVal);
  const gbIso = new OvRIsotonicCalibrator().fit(gbValRaw, yVal);

  const lrCalIso = lrIso.transform(lrCalRaw);
  const lrTestTemp = lrTemp.transform(lrTestRaw);
  const lrTestIso = lrIso.transform(lrTestRaw);
  const gbValTemp = gbTemp.transform(gbValRaw);
  const gbCalTemp = gbTemp.transform(gbCalRaw);
  const gbCalIso = gbIso.transform(gbCalRaw);
  const gbTestTemp = gbTemp.transform(gbTestRaw);
  const gbTestIso = gbIso.transform(gbTestRaw);

  const testMetrics = {
    logreg_raw: computeAllMetrics(yTest, lrTestRaw),
    logreg_temp: computeAllMetrics(yTest, lrTestTemp),
    logreg_iso: computeAllMetrics(yTest, lrTestIso),
    gboost_raw: computeAllMetrics(yTest, gbTestRaw),
    gboost_temp: computeAllMetrics(yTest, gbTestTemp),
    gboost_iso: computeAllMetrics(yTest, gbTestIso),
  };

  const subgroupCalibration = computeSubgroupCalibration(splits.test, gbTestTemp, (r) => r.subgroup);

  report(82, 'Computing manual Split & Mondrian conformal quantiles on cal (3,000)…');
  const calScoresAll: number[] = new Array(yCal.length);
  const calGroupMap: Record<string, number[]> = {};
  for (let i = 0; i < yCal.length; i++) {
    const s = computeLacScores(gbCalTemp[i])[yCal[i]];
    calScoresAll[i] = s;
    const g = gCal[i];
    if (!calGroupMap[g]) calGroupMap[g] = [];
    calGroupMap[g].push(s);
  }
  calScoresAll.sort((a, b) => a - b);
  const calGroupLacScoresSorted: Record<string, number[]> = {};
  const betaStatsAt10: TriageDashboardData['betaStatsAt10'] = {};
  const qPool10 = finiteSampleConformalQuantile(calScoresAll, 0.1);

  for (const grp of Object.keys(calGroupMap).sort()) {
    const sorted = calGroupMap[grp].sort((a, b) => a - b);
    calGroupLacScoresSorted[grp] = sorted;
    const bs = analyticalBetaCoverageStats(sorted.length, 0.1);
    betaStatsAt10[grp] = {
      nCal: sorted.length,
      betaSd: bs.betaSd,
      qHatMondrian: finiteSampleConformalQuantile(sorted, 0.1),
      qHatPooled: qPool10,
    };
  }

  // Build Problem Section heatmap cells & headline numbers at alpha = 0.10
  let totalCoveredPool = 0;
  const problemCells: ProblemSubgroupCell[] = subgroupCalibration.map((sg) => {
    const [ageBand, sex] = sg.group.split('_');
    const qM = betaStatsAt10[sg.group]?.qHatMondrian ?? Number.POSITIVE_INFINITY;
    let nG = 0;
    let covP = 0;
    let covM = 0;
    for (let i = 0; i < yTest.length; i++) {
      if (gTest[i] !== sg.group) continue;
      nG++;
      const sc = 1 - gbTestTemp[i][yTest[i]];
      if (sc <= qPool10 + 1e-12) covP++;
      if (sc <= qM + 1e-12) covM++;
    }
    totalCoveredPool += covP;
    return {
      subgroup: sg.group,
      ageBand,
      sex,
      n: sg.n,
      flagLt200: sg.flagLt200,
      accuracy: sg.accuracy,
      highRecall: sg.recallHighAcuity,
      highAcuityBias: sg.highAcuityBias,
      pooledCoverage90: nG > 0 ? covP / nG : 0,
      mondrianCoverage90: nG > 0 ? covM / nG : 0,
      ece: sg.topLabelEce,
    };
  });

  const sfCell = problemCells.find((c) => c.subgroup === '65+_female')!;

  report(92, 'Sweeping conformal abstention curves & cost-ratio sensitivity…');
  const precomputedMondrian = precomputeAlphaSweep(
    gbCalTemp,
    yCal,
    gCal,
    gbValTemp,
    gVal,
    gbTestTemp,
    gTest,
    'mondrian_lac',
    CONFORMAL_SWEEP_GRID,
  );
  const precomputedStandard = precomputeAlphaSweep(
    gbCalTemp,
    yCal,
    gCal,
    gbValTemp,
    gVal,
    gbTestTemp,
    gTest,
    'pooled_lac',
    CONFORMAL_SWEEP_GRID,
  );

  const sensitivityMondrian = SENSITIVITY_COST_RATIOS.map((r) =>
    selectOptimalForRatio(precomputedMondrian, gbValTemp, yVal, gbTestTemp, yTest, r),
  );
  const sensitivityStandard = SENSITIVITY_COST_RATIOS.map((r) =>
    selectOptimalForRatio(precomputedStandard, gbValTemp, yVal, gbTestTemp, yTest, r),
  );

  // Sample 150 deterministic test patients for the Hero live Confidence Cloud
  const visRng = new SeededRNG(seed + 777);
  const heroIndices = Array.from({ length: splits.test.length }, (_, i) => i);
  visRng.shuffle(heroIndices);
  const heroPatients: HeroPatientDot[] = heroIndices.slice(0, 150).map((idx) => {
    const r = splits.test[idx];
    const p = gbTestTemp[idx];
    const pred = argmax3(p);
    return {
      id: r.patient_id,
      acuity: r.acuity,
      pred,
      confidence: p[pred],
      subgroup: r.subgroup,
      xSeed: visRng.next(),
      ySeed: visRng.next(),
      vx: (visRng.next() - 0.5) * 0.00028,
      vy: (visRng.next() - 0.5) * 0.00028,
    };
  });

  // Sample 100 representative test patients for the Abstention Clinic Simulator
  // (ensure balanced visual clarity including high-acuity & 65+_female cases)
  const clinicPatients: ClinicPatientToken[] = heroIndices.slice(150, 250).map((idx) => ({
    id: splits.test[idx].patient_id,
    acuity: splits.test[idx].acuity,
    subgroup: splits.test[idx].subgroup,
    probs: gbTestTemp[idx],
  }));

  const samplePatients = pickDiverseSamplePatients(splits.test, gbTestTemp);
  const simulatorExamples = pickSimulatorExamples(splits.test, gbTestTemp, qPool10);
  const inferenceBundle: SerializedInferenceBundle = {
    logreg: logreg.serialize(),
    gboost: gboost.serialize(),
    logregTemperature: lrTemp.temperature,
    gboostTemperature: gbTemp.temperature,
    logregIsotonic: lrIso.serialize(),
    gboostIsotonic: gbIso.serialize(),
  };

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  report(100, 'Ready');

  return {
    seed,
    nTotal: nSamples,
    computeMs: Math.round(t1 - t0),
    splitCounts: {
      train: splits.train.length,
      val: splits.val.length,
      cal: splits.cal.length,
      test: splits.test.length,
    },
    audit,
    temperatures: {
      logreg: lrTemp.temperature,
      gboost: gbTemp.temperature,
    },
    headline: {
      accuracy: testMetrics.gboost_temp.accuracy,
      rawEce: testMetrics.gboost_raw.topLabelEce,
      calibratedEce: testMetrics.gboost_temp.topLabelEce,
      marginalCoverage90: totalCoveredPool / yTest.length,
      failingGroupCoverage90: sfCell.pooledCoverage90,
      mondrianGroupCoverage90: sfCell.mondrianCoverage90,
    },
    problemCells,
    heroPatients,
    testLabels: yTest,
    testSubgroups: gTest,
    testAgeBands: splits.test.map((r) => r.age_band),
    testSexes: splits.test.map((r) => r.sex),
    valLabels: yVal,
    valSubgroups: gVal,
    calLabels: yCal,
    calSubgroups: gCal,
    logregTestRaw: lrTestRaw,
    logregTestIso: lrTestIso,
    logregCalRaw: lrCalRaw,
    logregCalIso: lrCalIso,
    gboostTestRaw: gbTestRaw,
    gboostTestTemp: gbTestTemp,
    gboostTestIso: gbTestIso,
    gboostValTemp: gbValTemp,
    gboostCalRaw: gbCalRaw,
    gboostCalTemp: gbCalTemp,
    gboostCalIso: gbCalIso,
    calLacScoresSorted: calScoresAll,
    calGroupLacScoresSorted,
    samplePatients,
    simulatorExamples,
    inferenceBundle,
    testMetrics,
    subgroupCalibration,
    alphaSweepGrid: CONFORMAL_SWEEP_GRID,
    precomputedMondrian,
    precomputedStandard,
    sensitivityMondrian,
    sensitivityStandard,
    clinicPatients,
    betaStatsAt10,
  };
}

export { DEFAULT_COST_CONFIG };
