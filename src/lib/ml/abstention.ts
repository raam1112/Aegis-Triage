/**
 * Conformal Abstention Policies, 3-Curve Safety Sweep, and Clinical Cost-Model Optimisation.
 *
 * Operating threshold alpha*(R) is ALWAYS selected strictly on `val` (using conformal
 * quantiles fit strictly on `cal`) and audited strictly on untouched `test`.
 */

import {
  MondrianConformalClassifier,
  PredSet,
  SplitConformalClassifier,
  setCardinality,
} from './conformal';
import { ProbVec, argmax3 } from './metrics';

export interface CostModelConfig {
  cRef: number;
  costRatio: number; // R = C_miss / C_ref
  mediumMissWeight: number;
  minorErrorCost: number;
}

export const DEFAULT_COST_CONFIG: CostModelConfig = {
  cRef: 1.0,
  costRatio: 20.0,
  mediumMissWeight: 0.35,
  minorErrorCost: 0.5,
};

export const ALPHA_SWEEP_GRID: readonly number[] = Array.from(
  { length: 40 },
  (_, i) => Math.round((0.01 + i * 0.01) * 1000) / 1000,
);

export const SENSITIVITY_COST_RATIOS: readonly number[] = [
  2, 3, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 150, 200,
];

export interface AbstentionMetrics {
  n: number;
  nReferred: number;
  nAuto: number;
  referralRate: number;
  selectiveErrorRate: number;
  highToLowCount: number;
  highToLowOverallRate: number;
  highToLowGivenHighRate: number;
  highMissedAnyGivenHighRate: number;
  expectedCost: number;
}

export interface DiscreteKRow extends AbstentionMetrics {
  k: number;
  rule: string;
}

export interface SweepPoint extends AbstentionMetrics {
  alpha: number;
  targetCoverage: number;
  avgSetSize: number;
}

export interface CostSensitivityRow {
  costRatio: number;
  selectedAlphaVal: number;
  policyLabel: string;
  valExpectedCost: number;
  testExpectedCost: number;
  testCostFullAutomation: number;
  testCostAlwaysRefer: number;
  testReferralRate: number;
  testSelectiveErrorRate: number;
  testHighToLowGivenHigh: number;
  testHighMissedAnyGivenHigh: number;
}

export interface SubgroupAbstentionRow extends AbstentionMetrics {
  subgroup: string;
}

export function buildAbstentionDecisions(
  predSets: readonly PredSet[],
  probs: readonly ProbVec[],
  maxAutoSetSize: number = 1,
  abstainOnEmpty: boolean = true,
): { abstain: boolean[]; yHat: Array<0 | 1 | 2> } {
  const n = predSets.length;
  const abstain = new Array<boolean>(n);
  const yHat = new Array<0 | 1 | 2>(n);

  for (let i = 0; i < n; i++) {
    const set = predSets[i];
    const sz = setCardinality(set);
    if (maxAutoSetSize <= 0) {
      abstain[i] = true;
    } else {
      abstain[i] = sz > maxAutoSetSize || (abstainOnEmpty && sz === 0);
    }

    if (sz > 0) {
      let bestC: 0 | 1 | 2 = 0;
      let bestP = -1;
      for (let c = 0; c < 3; c++) {
        if (set[c] && probs[i][c] > bestP) {
          bestP = probs[i][c];
          bestC = c as 0 | 1 | 2;
        }
      }
      yHat[i] = bestC;
    } else {
      yHat[i] = argmax3(probs[i]);
    }
  }
  return { abstain, yHat };
}

export function computeAbstentionMetrics(
  yTrue: readonly number[],
  abstain: readonly boolean[],
  yHat: readonly number[],
  cfg: CostModelConfig = DEFAULT_COST_CONFIG,
): AbstentionMetrics {
  const n = yTrue.length;
  const cMiss = cfg.costRatio * cfg.cRef;
  let nRef = 0;
  let nAuto = 0;
  let autoErrors = 0;
  let nTrueHigh = 0;
  let highToLow = 0;
  let highToMed = 0;
  let costSum = 0;

  for (let i = 0; i < n; i++) {
    const y = yTrue[i];
    if (y === 2) nTrueHigh++;

    if (abstain[i]) {
      nRef++;
      costSum += cfg.cRef;
    } else {
      nAuto++;
      const pred = yHat[i];
      if (pred !== y) {
        autoErrors++;
        if (y === 2 && pred === 0) {
          highToLow++;
          costSum += cMiss;
        } else if (y === 2 && pred === 1) {
          highToMed++;
          costSum += cfg.mediumMissWeight * cMiss;
        } else {
          costSum += cfg.minorErrorCost * cfg.cRef;
        }
      }
    }
  }

  return {
    n,
    nReferred: nRef,
    nAuto,
    referralRate: n > 0 ? nRef / n : Number.NaN,
    selectiveErrorRate: nAuto > 0 ? autoErrors / nAuto : Number.NaN,
    highToLowCount: highToLow,
    highToLowOverallRate: n > 0 ? highToLow / n : Number.NaN,
    highToLowGivenHighRate: nTrueHigh > 0 ? highToLow / nTrueHigh : Number.NaN,
    highMissedAnyGivenHighRate: nTrueHigh > 0 ? (highToLow + highToMed) / nTrueHigh : Number.NaN,
    expectedCost: n > 0 ? costSum / n : Number.NaN,
  };
}

export function evaluateDiscreteKPolicies(
  predSets: readonly PredSet[],
  probs: readonly ProbVec[],
  yTrue: readonly number[],
  cfg: CostModelConfig = DEFAULT_COST_CONFIG,
): DiscreteKRow[] {
  const labels: Record<number, string> = {
    0: 'k = 0 (Always refer / 100% clinician)',
    1: 'k = 1 (Abstain if >1 label or empty)',
    2: 'k = 2 (Abstain only if all 3 labels)',
    3: 'k = 3 (Never abstain / full automation)',
  };
  return [0, 1, 2, 3].map((k) => {
    const { abstain, yHat } = buildAbstentionDecisions(predSets, probs, k, k < 3);
    const m = computeAbstentionMetrics(yTrue, abstain, yHat, cfg);
    return { k, rule: labels[k], ...m };
  });
}

export interface PrecomputedAlphaDecisions {
  alpha: number;
  valAbstain: boolean[];
  valPred: Array<0 | 1 | 2>;
  testAbstain: boolean[];
  testPred: Array<0 | 1 | 2>;
  testAvgSetSize: number;
}

export function precomputeAlphaSweep(
  probsCal: readonly ProbVec[],
  yCal: readonly number[],
  groupsCal: readonly string[],
  probsVal: readonly ProbVec[],
  groupsVal: readonly string[],
  probsTest: readonly ProbVec[],
  groupsTest: readonly string[],
  method: 'pooled_lac' | 'mondrian_lac',
  alphaGrid: readonly number[] = ALPHA_SWEEP_GRID,
): PrecomputedAlphaDecisions[] {
  return alphaGrid.map((alpha) => {
    let sVal: PredSet[];
    let sTest: PredSet[];
    if (method === 'pooled_lac') {
      const cp = new SplitConformalClassifier(alpha, 'lac').fit(probsCal, yCal);
      sVal = cp.predictSets(probsVal);
      sTest = cp.predictSets(probsTest);
    } else {
      const cp = new MondrianConformalClassifier(alpha, 'lac').fit(probsCal, yCal, groupsCal);
      sVal = cp.predictSets(probsVal, groupsVal);
      sTest = cp.predictSets(probsTest, groupsTest);
    }
    const dVal = buildAbstentionDecisions(sVal, probsVal, 1, true);
    const dTest = buildAbstentionDecisions(sTest, probsTest, 1, true);
    let sizeSum = 0;
    for (let i = 0; i < sTest.length; i++) sizeSum += setCardinality(sTest[i]);
    return {
      alpha,
      valAbstain: dVal.abstain,
      valPred: dVal.yHat,
      testAbstain: dTest.abstain,
      testPred: dTest.yHat,
      testAvgSetSize: sizeSum / sTest.length,
    };
  });
}

export function evaluateSweepAtCost(
  precomputed: readonly PrecomputedAlphaDecisions[],
  yTest: readonly number[],
  cfg: CostModelConfig,
): SweepPoint[] {
  return precomputed.map((item) => {
    const m = computeAbstentionMetrics(yTest, item.testAbstain, item.testPred, cfg);
    return {
      alpha: item.alpha,
      targetCoverage: 1 - item.alpha,
      avgSetSize: item.testAvgSetSize,
      ...m,
    };
  });
}

export function selectOptimalForRatio(
  precomputed: readonly PrecomputedAlphaDecisions[],
  probsVal: readonly ProbVec[],
  yVal: readonly number[],
  probsTest: readonly ProbVec[],
  yTest: readonly number[],
  costRatio: number,
): CostSensitivityRow {
  const cfg: CostModelConfig = { ...DEFAULT_COST_CONFIG, costRatio };
  const valArgmax = probsVal.map(argmax3);
  const testArgmax = probsTest.map(argmax3);
  const valAlways = new Array<boolean>(yVal.length).fill(true);
  const testAlways = new Array<boolean>(yTest.length).fill(true);
  const valNever = new Array<boolean>(yVal.length).fill(false);
  const testNever = new Array<boolean>(yTest.length).fill(false);

  const candidates = [
    { alpha: 0.0, valAbstain: valAlways, valPred: valArgmax, testAbstain: testAlways, testPred: testArgmax },
    ...precomputed,
    { alpha: 1.0, valAbstain: valNever, valPred: valArgmax, testAbstain: testNever, testPred: testArgmax },
  ];

  let bestIdx = 0;
  let bestValCost = Number.POSITIVE_INFINITY;
  for (let i = 0; i < candidates.length; i++) {
    const mv = computeAbstentionMetrics(yVal, candidates[i].valAbstain, candidates[i].valPred, cfg);
    if (mv.expectedCost < bestValCost) {
      bestValCost = mv.expectedCost;
      bestIdx = i;
    }
  }

  const chosen = candidates[bestIdx];
  const mTest = computeAbstentionMetrics(yTest, chosen.testAbstain, chosen.testPred, cfg);
  const mFullAuto = computeAbstentionMetrics(yTest, testNever, testArgmax, cfg);

  const policyLabel =
    chosen.alpha === 0
      ? 'Always refer (100% clinician)'
      : chosen.alpha === 1
        ? 'Full automation (0% refer)'
        : `Conformal singleton (α = ${chosen.alpha.toFixed(2)})`;

  return {
    costRatio,
    selectedAlphaVal: chosen.alpha,
    policyLabel,
    valExpectedCost: bestValCost,
    testExpectedCost: mTest.expectedCost,
    testCostFullAutomation: mFullAuto.expectedCost,
    testCostAlwaysRefer: cfg.cRef,
    testReferralRate: mTest.referralRate,
    testSelectiveErrorRate: mTest.selectiveErrorRate,
    testHighToLowGivenHigh: mTest.highToLowGivenHighRate,
    testHighMissedAnyGivenHigh: mTest.highMissedAnyGivenHighRate,
  };
}
