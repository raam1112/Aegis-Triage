/**
 * Manual Split Conformal Prediction (LAC & Deterministic APS),
 * Subgroup Conditional Coverage Audit (95% Wilson CIs), and
 * Group-Conditional (Mondrian) Conformal Mitigation.
 */

import { MIN_RELIABLE_SUBGROUP_N, PatientRecord } from './data';
import { ProbVec, wilsonCI } from './metrics';

export type ConformalScoreType = 'lac' | 'aps';
export type PredSet = [boolean, boolean, boolean];

export interface BetaCoverageStats {
  nCal: number;
  kOrderStat: number;
  effectiveLevel: number;
  betaMean: number;
  betaSd: number;
}

export interface SetEvalSummary {
  n: number;
  coverage: number;
  ciLower: number;
  ciUpper: number;
  avgSetSize: number;
  emptyRate: number;
  singletonRate: number;
  size2Rate: number;
  size3Rate: number;
}

export interface ConditionalCoverageRow extends SetEvalSummary {
  group: string;
  flagLt200: boolean;
  gapVsTarget: number;
  ciBelowTarget: boolean;
}

export interface MondrianGroupDiagnostic extends BetaCoverageStats {
  subgroup: string;
  qHatMondrian: number;
  qHatPooled: number;
  flagCalLt200: boolean;
}

/**
 * Exact finite-sample conformal quantile:
 *   k = ceil(round((n + 1) * (1 - alpha), 12))
 *   q_hat = sorted[k - 1] (or Infinity if k > n)
 */
export function finiteSampleConformalQuantile(scores: readonly number[], alpha: number): number {
  if (scores.length === 0) throw new Error('Calibration scores must be non-empty.');
  if (!(alpha > 0 && alpha < 1)) throw new Error(`alpha must be in (0, 1), got ${alpha}`);

  const n = scores.length;
  const raw = Math.round((n + 1) * (1 - alpha) * 1e12) / 1e12;
  const k = Math.ceil(raw);
  if (k > n) return Number.POSITIVE_INFINITY;

  const sorted = [...scores].sort((a, b) => a - b);
  if (k <= 1) return sorted[0];
  return sorted[k - 1];
}

/** Analytical Beta(k, n+1-k) finite-sample coverage mean & standard deviation. */
export function analyticalBetaCoverageStats(nCal: number, alpha: number): BetaCoverageStats {
  const raw = Math.round((nCal + 1) * (1 - alpha) * 1e12) / 1e12;
  const k = Math.ceil(raw);
  if (k > nCal) {
    return { nCal, kOrderStat: k, effectiveLevel: 1, betaMean: 1, betaSd: 0 };
  }
  const a = k;
  const b = nCal + 1 - k;
  const mean = a / (a + b);
  const variance = (a * b) / (Math.pow(a + b, 2) * (a + b + 1));
  return {
    nCal,
    kOrderStat: k,
    effectiveLevel: k / nCal,
    betaMean: mean,
    betaSd: Math.sqrt(variance),
  };
}

export function computeLacScores(p: ProbVec): ProbVec {
  return [1 - p[0], 1 - p[1], 1 - p[2]];
}

/**
 * Deterministic APS score: s_APS(x, c) = sum of probabilities strictly before c's rank.
 * Guarantees exact >= 1 - alpha validity AND strictly non-empty prediction sets (|C(x)| >= 1).
 */
export function computeApsScores(p: ProbVec): ProbVec {
  const order: Array<0 | 1 | 2> = [0, 1, 2].sort((a, b) => p[b] - p[a]) as Array<0 | 1 | 2>;
  const scores: ProbVec = [0, 0, 0];
  let cum = 0;
  for (let r = 0; r < 3; r++) {
    const cls = order[r];
    scores[cls] = cum;
    cum += p[cls];
  }
  return scores;
}

export function computeScoreVec(p: ProbVec, scoreType: ConformalScoreType): ProbVec {
  return scoreType === 'lac' ? computeLacScores(p) : computeApsScores(p);
}

export class SplitConformalClassifier {
  public qHat = Number.POSITIVE_INFINITY;
  public nCal = 0;
  public readonly alpha: number;
  public readonly scoreType: ConformalScoreType;

  constructor(alpha: number = 0.1, scoreType: ConformalScoreType = 'lac') {
    this.alpha = alpha;
    this.scoreType = scoreType;
  }

  fit(probsCal: readonly ProbVec[], yCal: readonly number[]): this {
    const scores = new Array<number>(yCal.length);
    for (let i = 0; i < yCal.length; i++) {
      scores[i] = computeScoreVec(probsCal[i], this.scoreType)[yCal[i]];
    }
    this.nCal = yCal.length;
    this.qHat = finiteSampleConformalQuantile(scores, this.alpha);
    return this;
  }

  predictSingleSet(p: ProbVec): PredSet {
    const s = computeScoreVec(p, this.scoreType);
    const thr = this.qHat + 1e-12;
    return [s[0] <= thr, s[1] <= thr, s[2] <= thr];
  }

  predictSets(probs: readonly ProbVec[]): PredSet[] {
    return probs.map((p) => this.predictSingleSet(p));
  }
}

export class MondrianConformalClassifier {
  public groupQuantiles = new Map<string, number>();
  public groupSizes = new Map<string, number>();
  public groupBetaStats = new Map<string, BetaCoverageStats>();
  public readonly alpha: number;
  public readonly scoreType: ConformalScoreType;

  constructor(alpha: number = 0.1, scoreType: ConformalScoreType = 'lac') {
    this.alpha = alpha;
    this.scoreType = scoreType;
  }

  fit(probsCal: readonly ProbVec[], yCal: readonly number[], groupsCal: readonly string[]): this {
    const groupedScores = new Map<string, number[]>();
    for (let i = 0; i < yCal.length; i++) {
      const s = computeScoreVec(probsCal[i], this.scoreType)[yCal[i]];
      const g = groupsCal[i];
      const arr = groupedScores.get(g);
      if (arr) arr.push(s);
      else groupedScores.set(g, [s]);
    }

    this.groupQuantiles.clear();
    this.groupSizes.clear();
    this.groupBetaStats.clear();

    for (const grp of Array.from(groupedScores.keys()).sort()) {
      const sc = groupedScores.get(grp)!;
      this.groupSizes.set(grp, sc.length);
      this.groupQuantiles.set(grp, finiteSampleConformalQuantile(sc, this.alpha));
      this.groupBetaStats.set(grp, analyticalBetaCoverageStats(sc.length, this.alpha));
    }
    return this;
  }

  predictSingleSet(p: ProbVec, group: string): PredSet {
    const s = computeScoreVec(p, this.scoreType);
    const q = this.groupQuantiles.get(group) ?? Number.POSITIVE_INFINITY;
    const thr = q + 1e-12;
    return [s[0] <= thr, s[1] <= thr, s[2] <= thr];
  }

  predictSets(probs: readonly ProbVec[], groups: readonly string[]): PredSet[] {
    const out: PredSet[] = new Array(probs.length);
    for (let i = 0; i < probs.length; i++) {
      out[i] = this.predictSingleSet(probs[i], groups[i]);
    }
    return out;
  }
}

export function setCardinality(s: PredSet): number {
  return (s[0] ? 1 : 0) + (s[1] ? 1 : 0) + (s[2] ? 1 : 0);
}

export function evaluatePredictionSets(
  predSets: readonly PredSet[],
  yTrue: readonly number[],
): SetEvalSummary {
  const n = yTrue.length;
  let covered = 0;
  let sizeSum = 0;
  let c0 = 0;
  let c1 = 0;
  let c2 = 0;
  let c3 = 0;

  for (let i = 0; i < n; i++) {
    const set = predSets[i];
    if (set[yTrue[i]]) covered++;
    const sz = setCardinality(set);
    sizeSum += sz;
    if (sz === 0) c0++;
    else if (sz === 1) c1++;
    else if (sz === 2) c2++;
    else c3++;
  }

  const w = wilsonCI(covered, n);
  return {
    n,
    coverage: w.rate,
    ciLower: w.lower,
    ciUpper: w.upper,
    avgSetSize: sizeSum / n,
    emptyRate: c0 / n,
    singletonRate: c1 / n,
    size2Rate: c2 / n,
    size3Rate: c3 / n,
  };
}

export function evaluateConditionalCoverage(
  records: readonly PatientRecord[],
  predSets: readonly PredSet[],
  groupGetter: (r: PatientRecord) => string,
  targetCoverage: number,
): ConditionalCoverageRow[] {
  const groups = Array.from(new Set(records.map(groupGetter))).sort();
  return groups.map((grp) => {
    const setsG: PredSet[] = [];
    const yG: number[] = [];
    for (let i = 0; i < records.length; i++) {
      if (groupGetter(records[i]) === grp) {
        setsG.push(predSets[i]);
        yG.push(records[i].acuity);
      }
    }
    const stats = evaluatePredictionSets(setsG, yG);
    return {
      group: grp,
      ...stats,
      flagLt200: stats.n < MIN_RELIABLE_SUBGROUP_N,
      gapVsTarget: stats.coverage - targetCoverage,
      ciBelowTarget: stats.ciUpper < targetCoverage,
    };
  });
}
