import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MODEL_FEATURES,
  N_SAMPLES,
  PROTECTED_ATTRIBUTES,
  RANDOM_SEED,
  assertNoProtectedAttributes,
  generateSyntheticTriageData,
  stratifiedFourWaySplit,
  verifyNoSplitLeakage,
} from './data';
import {
  analyticalBetaCoverageStats,
  finiteSampleConformalQuantile,
} from './conformal';
import {
  evaluateCalibrationLab,
  evaluateConformalStudio,
  evaluateSubgroupAudit,
  evaluateAbstentionConsole,
} from './clientEval';
import { runDashboardPipeline } from './pipeline';
import { ActivePipelineSettings, predictSingleCase } from './inference';

test('protected attributes (age_band, sex) are strictly excluded from model features', () => {
  assert.doesNotThrow(() => assertNoProtectedAttributes(MODEL_FEATURES));
  for (const attr of PROTECTED_ATTRIBUTES) {
    assert.ok(!MODEL_FEATURES.includes(attr as never));
    assert.throws(() => assertNoProtectedAttributes([...MODEL_FEATURES, attr]), /leaked/);
  }
  assert.throws(() => assertNoProtectedAttributes([...MODEL_FEATURES, 'subgroup']), /leaked/);
});

test('four-way stratified split (50/15/15/20) has zero train/val/cal/test leakage', () => {
  const data = generateSyntheticTriageData(N_SAMPLES, RANDOM_SEED);
  const splits = stratifiedFourWaySplit(data, RANDOM_SEED);
  assert.doesNotThrow(() => verifyNoSplitLeakage(splits, N_SAMPLES));
  assert.ok(Math.abs(splits.train.length - 10_000) <= 5);
  assert.ok(Math.abs(splits.val.length - 3_000) <= 5);
  assert.ok(Math.abs(splits.cal.length - 3_000) <= 5);
  assert.ok(Math.abs(splits.test.length - 4_000) <= 5);

  const leaked = { ...splits, cal: [...splits.cal.slice(0, -1), splits.train[0]] };
  assert.throws(() => verifyNoSplitLeakage(leaked), /DATA LEAKAGE DETECTED/);
});

test('finite-sample split conformal quantile formula ceil((n+1)(1-alpha))/n matches exact order statistics', () => {
  assert.equal(finiteSampleConformalQuantile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.1), 10);
  const s19 = Array.from({ length: 19 }, (_, i) => i + 1);
  assert.equal(finiteSampleConformalQuantile(s19, 0.1), 18);
  // IEEE-754 floating-point edge case: 10 * (1 - 0.3) = 7.000000000000001 -> must still select 7
  assert.equal(finiteSampleConformalQuantile([1, 2, 3, 4, 5, 6, 7, 8, 9], 0.3), 7);
  // k = ceil(6 * 0.90) = 6 > 5 => +Infinity
  assert.equal(finiteSampleConformalQuantile([0.1, 0.2, 0.3, 0.4, 0.5], 0.1), Number.POSITIVE_INFINITY);

  const betaSmall = analyticalBetaCoverageStats(30, 0.1);
  assert.ok(betaSmall.betaSd > 0.05 && betaSmall.betaSd < 0.06);
});

test('end-to-end dashboard pipeline and live single-case inference parity, missing pain, Mondrian firewall, and verified examples', () => {
  const data = runDashboardPipeline(N_SAMPLES, RANDOM_SEED);
  assert.equal(data.heroPatients.length, 150);
  assert.equal(data.samplePatients.length, 12);
  assert.equal(data.clinicPatients.length, 100);
  assert.equal(data.simulatorExamples.length, 4);

  // Overconfident GBoost raw ECE is meaningfully reduced by Temperature Scaling on test
  const rawEval = evaluateCalibrationLab(data, 'gboost', 'none', 1.0, 'top');
  const tempEval = evaluateCalibrationLab(data, 'gboost', 'temperature', data.temperatures.gboost, 'top');
  assert.ok(data.temperatures.gboost > 1.4, `expected T* > 1.4, got ${data.temperatures.gboost}`);
  assert.ok(tempEval.topEce < rawEval.topEce * 0.5, `expected sharp ECE drop: ${rawEval.topEce} -> ${tempEval.topEce}`);
  assert.ok(tempEval.brier < rawEval.brier);

  // Conformal Studio at alpha=0.10 achieves ~90% marginal coverage
  const conf10 = evaluateConformalStudio(data, 0.1);
  assert.ok(conf10.coverage >= 0.88 && conf10.coverage <= 0.93);

  // Subgroup Audit exposes 65+_female gap under standard conformal and Mondrian recovery
  const stdAudit = evaluateSubgroupAudit(data, 0.1, 'standard', 'intersection');
  const mondAudit = evaluateSubgroupAudit(data, 0.1, 'mondrian', 'intersection');
  const sfStd = stdAudit.find((r) => r.group === '65+_female')!;
  const sfMond = mondAudit.find((r) => r.group === '65+_female')!;
  assert.ok(sfStd.belowTarget);
  assert.ok(sfMond.coverage > sfStd.coverage + 0.15);
  assert.ok(sfMond.avgSetSize > sfStd.avgSetSize);

  // Abstention Console at R=50 beats full automation
  const abs50 = evaluateAbstentionConsole(data, 0.1, 1, 50, 'mondrian');
  assert.ok(abs50.activeMetrics.expectedCost < abs50.fullAutoCostTest);
  assert.equal(abs50.clinicDecisions.length, 100);

  // --- Single-case inference tests ---
  const defaultSettings: ActivePipelineSettings = {
    classifierModel: 'gboost',
    calibrationMethod: 'temperature',
    temperatureT: data.temperatures.gboost,
    conformalMode: 'standard',
    alpha: 0.1,
    setSizeK: 1,
  };

  // 1. Exact reproduction of ALL 12 Conformal Studio patient cards
  for (let i = 0; i < data.samplePatients.length; i++) {
    const sp = data.samplePatients[i];
    const res = predictSingleCase(
      data,
      {
        heart_rate: sp.heartRate,
        systolic_bp: sp.systolicBp,
        resp_rate: sp.respRate,
        spo2: sp.spo2,
        temperature: sp.temperature,
        pain_score: sp.painScore,
        arrival_mode: sp.arrivalMode,
      },
      defaultSettings,
      { ageBand: sp.ageBand, sex: sp.sex },
    );
    for (let c = 0; c < 3; c++) {
      assert.ok(
        Math.abs(res.calibratedProbs[c] - sp.calibratedProbs[c]) < 1e-12,
        `Card ${sp.id} class ${c} prob mismatch: ${res.calibratedProbs[c]} vs ${sp.calibratedProbs[c]}`,
      );
    }
    assert.deepEqual(res.predSet, conf10.sampleSets[i], `Card ${sp.id} prediction set mismatch`);
  }

  // 2. Editing vitals re-runs fitted model and changes probabilities in clinically expected direction
  const lowEx = data.simulatorExamples.find((e) => e.key === 'low')!;
  const calmPred = predictSingleCase(
    data,
    {
      heart_rate: lowEx.heartRate,
      systolic_bp: lowEx.systolicBp,
      resp_rate: lowEx.respRate,
      spo2: lowEx.spo2,
      temperature: lowEx.temperature,
      pain_score: lowEx.painScore,
      arrival_mode: lowEx.arrivalMode,
    },
    defaultSettings,
  );
  const criticalPred = predictSingleCase(
    data,
    {
      heart_rate: 152,
      systolic_bp: 82,
      resp_rate: 31,
      spo2: 83,
      temperature: 39.4,
      pain_score: null,
      arrival_mode: 'ambulance',
    },
    defaultSettings,
  );
  assert.ok(criticalPred.calibratedProbs[2] > calmPred.calibratedProbs[2] + 0.5);
  assert.equal(criticalPred.firstChoice, 2);

  // 3. Missing pain ("Cannot report") is preserved separately from pain = 0
  const baseClinical = {
    heart_rate: 112,
    systolic_bp: 98,
    resp_rate: 23,
    spo2: 93.5,
    temperature: 38.2,
    arrival_mode: 'ambulance' as const,
  };
  const withPainZero = predictSingleCase(data, { ...baseClinical, pain_score: 0 }, defaultSettings);
  const withPainMissing = predictSingleCase(data, { ...baseClinical, pain_score: null }, defaultSettings);
  assert.equal(withPainZero.painMissing, false);
  assert.equal(withPainMissing.painMissing, true);
  assert.ok(
    Math.abs(withPainMissing.calibratedProbs[2] - withPainZero.calibratedProbs[2]) > 1e-3,
    'Missing pain must produce different probabilities from pain = 0',
  );

  // Also verify Logistic Regression distinguishes missing pain via MNAR indicator
  const lrSettings: ActivePipelineSettings = {
    ...defaultSettings,
    classifierModel: 'logreg',
    temperatureT: data.temperatures.logreg,
  };
  const lrZero = predictSingleCase(data, { ...baseClinical, pain_score: 0 }, lrSettings);
  const lrMissing = predictSingleCase(data, { ...baseClinical, pain_score: null }, lrSettings);
  assert.ok(Math.abs(lrMissing.calibratedProbs[2] - lrZero.calibratedProbs[2]) > 1e-3);

  // 4. Mondrian mode keeps age_band & sex outside classifier inputs while updating group cutoff qHat
  const mondrianSettings: ActivePipelineSettings = { ...defaultSettings, conformalMode: 'mondrian' };
  const mondYoungMale = predictSingleCase(
    data,
    { ...baseClinical, pain_score: 5 },
    mondrianSettings,
    { ageBand: '18-39', sex: 'male' },
  );
  const mondSeniorFemale = predictSingleCase(
    data,
    { ...baseClinical, pain_score: 5 },
    mondrianSettings,
    { ageBand: '65+', sex: 'female' },
  );
  assert.deepEqual(mondYoungMale.rawProbs, mondSeniorFemale.rawProbs);
  assert.deepEqual(mondYoungMale.calibratedProbs, mondSeniorFemale.calibratedProbs);
  assert.equal(mondYoungMale.firstChoice, mondSeniorFemale.firstChoice);
  assert.ok(mondSeniorFemale.qHat > mondYoungMale.qHat, '65+_female Mondrian cutoff should be wider than 18-39_male');

  // 5. All 4 synthetic cohort examples verified under default settings
  const byKey = Object.fromEntries(
    data.simulatorExamples.map((ex) => [
      ex.key,
      predictSingleCase(
        data,
        {
          heart_rate: ex.heartRate,
          systolic_bp: ex.systolicBp,
          resp_rate: ex.respRate,
          spo2: ex.spo2,
          temperature: ex.temperature,
          pain_score: ex.painScore,
          arrival_mode: ex.arrivalMode,
        },
        defaultSettings,
        { ageBand: ex.ageBand, sex: ex.sex },
      ),
    ]),
  );
  assert.equal(byKey.low.finalAction, 'auto');
  assert.equal(byKey.low.autoUrgency, 0);
  assert.equal(byKey.medium.finalAction, 'auto');
  assert.equal(byKey.medium.autoUrgency, 1);
  assert.equal(byKey.high.finalAction, 'auto');
  assert.equal(byKey.high.autoUrgency, 2);
  assert.equal(byKey.review.finalAction, 'refer');
  assert.ok(byKey.review.setSize >= 2);

  // 6. Abstention k=1 refers empty set (alpha=0.30 on ambiguous case or very high alpha) and k=0 always refers
  const k0Res = predictSingleCase(
    data,
    {
      heart_rate: lowEx.heartRate,
      systolic_bp: lowEx.systolicBp,
      resp_rate: lowEx.respRate,
      spo2: lowEx.spo2,
      temperature: lowEx.temperature,
      pain_score: lowEx.painScore,
      arrival_mode: lowEx.arrivalMode,
    },
    { ...defaultSettings, setSizeK: 0 },
  );
  assert.equal(k0Res.finalAction, 'refer');

  const k3Res = predictSingleCase(
    data,
    { ...baseClinical, pain_score: 5 },
    { ...defaultSettings, setSizeK: 3 },
  );
  assert.equal(k3Res.finalAction, 'auto');
});
