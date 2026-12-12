/**
 * Discrimination, Multiclass Brier Score, 15-Bin Top-Label & OvR ECE,
 * Subgroup Calibration Audit, and Exact 95% Wilson Score Confidence Intervals.
 */

import { MIN_RELIABLE_SUBGROUP_N, N_CLASSES, PatientRecord } from './data';

export const ECE_N_BINS = 15;
export const WILSON_Z = 1.959963984540054;

export type ProbVec = [number, number, number];

export interface ReliabilityBin {
  index: number;
  left: number;
  right: number;
  center: number;
  count: number;
  meanConf: number | null;
  meanAcc: number | null;
}

export interface ReliabilityResult {
  bins: ReliabilityBin[];
  ece: number;
}

export interface ModelEvalMetrics {
  n: number;
  accuracy: number;
  macroF1: number;
  recallClass0: number;
  recallClass1: number;
  recallClass2: number;
  brierScore: number;
  logLoss: number;
  topLabelEce: number;
  ovrEceClass0: number;
  ovrEceClass1: number;
  ovrEceClass2: number;
  macroOvrEce: number;
  topReliability: ReliabilityResult;
  ovrReliability: [ReliabilityResult, ReliabilityResult, ReliabilityResult];
}

export interface SubgroupCalibrationRow {
  group: string;
  n: number;
  flagLt200: boolean;
  accuracy: number;
  recallHighAcuity: number;
  brierScore: number;
  topLabelEce: number;
  ovrEceHighAcuity: number;
  meanPredHighAcuity: number;
  empiricalHighAcuity: number;
  highAcuityBias: number;
  highReliability: ReliabilityResult;
}

export function argmax3(p: ProbVec): 0 | 1 | 2 {
  if (p[0] >= p[1] && p[0] >= p[2]) return 0;
  return p[1] >= p[2] ? 1 : 2;
}

export function multiclassBrierScore(yTrue: readonly number[], probs: readonly ProbVec[]): number {
  const n = yTrue.length;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const y = yTrue[i];
    const p = probs[i];
    for (let c = 0; c < N_CLASSES; c++) {
      const diff = p[c] - (y === c ? 1 : 0);
      sum += diff * diff;
    }
  }
  return sum / n;
}

export function computeReliabilityBins(
  confidences: readonly number[],
  outcomes: readonly number[],
  nBins: number = ECE_N_BINS,
): ReliabilityResult {
  const n = confidences.length;
  const counts = new Int32Array(nBins);
  const confSums = new Float64Array(nBins);
  const accSums = new Float64Array(nBins);

  for (let i = 0; i < n; i++) {
    const c = Math.max(0, Math.min(1, confidences[i]));
    let b = Math.floor(c * nBins);
    if (b >= nBins) b = nBins - 1;
    counts[b]++;
    confSums[b] += c;
    accSums[b] += outcomes[i];
  }

  let ece = 0;
  const bins: ReliabilityBin[] = [];
  for (let b = 0; b < nBins; b++) {
    const left = b / nBins;
    const right = (b + 1) / nBins;
    const count = counts[b];
    if (count > 0) {
      const meanConf = confSums[b] / count;
      const meanAcc = accSums[b] / count;
      ece += (count / n) * Math.abs(meanAcc - meanConf);
      bins.push({ index: b, left, right, center: 0.5 * (left + right), count, meanConf, meanAcc });
    } else {
      bins.push({ index: b, left, right, center: 0.5 * (left + right), count: 0, meanConf: null, meanAcc: null });
    }
  }

  return { bins, ece };
}

export function topLabelEce(
  yTrue: readonly number[],
  probs: readonly ProbVec[],
  nBins: number = ECE_N_BINS,
): ReliabilityResult {
  const confs = new Array<number>(yTrue.length);
  const outs = new Array<number>(yTrue.length);
  for (let i = 0; i < yTrue.length; i++) {
    const p = probs[i];
    const pred = argmax3(p);
    confs[i] = p[pred];
    outs[i] = pred === yTrue[i] ? 1 : 0;
  }
  return computeReliabilityBins(confs, outs, nBins);
}

export function ovrEce(
  yTrue: readonly number[],
  probs: readonly ProbVec[],
  classIdx: 0 | 1 | 2,
  nBins: number = ECE_N_BINS,
): ReliabilityResult {
  const confs = new Array<number>(yTrue.length);
  const outs = new Array<number>(yTrue.length);
  for (let i = 0; i < yTrue.length; i++) {
    confs[i] = probs[i][classIdx];
    outs[i] = yTrue[i] === classIdx ? 1 : 0;
  }
  return computeReliabilityBins(confs, outs, nBins);
}

export function computeAllMetrics(
  yTrue: readonly number[],
  probs: readonly ProbVec[],
  nBins: number = ECE_N_BINS,
): ModelEvalMetrics {
  const n = yTrue.length;
  const tp = [0, 0, 0];
  const fp = [0, 0, 0];
  const fn = [0, 0, 0];
  let correct = 0;
  let nllSum = 0;

  for (let i = 0; i < n; i++) {
    const y = yTrue[i];
    const p = probs[i];
    const pred = argmax3(p);
    if (pred === y) {
      correct++;
      tp[y]++;
    } else {
      fp[pred]++;
      fn[y]++;
    }
    nllSum += -Math.log(Math.max(1e-12, Math.min(1 - 1e-12, p[y])));
  }

  const recalls = [0, 1, 2].map((c) => (tp[c] + fn[c] > 0 ? tp[c] / (tp[c] + fn[c]) : 0));
  const f1s = [0, 1, 2].map((c) => {
    const prec = tp[c] + fp[c] > 0 ? tp[c] / (tp[c] + fp[c]) : 0;
    const rec = recalls[c];
    return prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
  });

  const topRel = topLabelEce(yTrue, probs, nBins);
  const ovr0 = ovrEce(yTrue, probs, 0, nBins);
  const ovr1 = ovrEce(yTrue, probs, 1, nBins);
  const ovr2 = ovrEce(yTrue, probs, 2, nBins);

  return {
    n,
    accuracy: correct / n,
    macroF1: (f1s[0] + f1s[1] + f1s[2]) / 3,
    recallClass0: recalls[0],
    recallClass1: recalls[1],
    recallClass2: recalls[2],
    brierScore: multiclassBrierScore(yTrue, probs),
    logLoss: nllSum / n,
    topLabelEce: topRel.ece,
    ovrEceClass0: ovr0.ece,
    ovrEceClass1: ovr1.ece,
    ovrEceClass2: ovr2.ece,
    macroOvrEce: (ovr0.ece + ovr1.ece + ovr2.ece) / 3,
    topReliability: topRel,
    ovrReliability: [ovr0, ovr1, ovr2],
  };
}

export function computeSubgroupCalibration(
  records: readonly PatientRecord[],
  probs: readonly ProbVec[],
  groupGetter: (r: PatientRecord) => string,
  nBins: number = ECE_N_BINS,
): SubgroupCalibrationRow[] {
  const groups = Array.from(new Set(records.map(groupGetter))).sort();
  return groups.map((grp) => {
    const yG: number[] = [];
    const pG: ProbVec[] = [];
    for (let i = 0; i < records.length; i++) {
      if (groupGetter(records[i]) === grp) {
        yG.push(records[i].acuity);
        pG.push(probs[i]);
      }
    }
    const nG = yG.length;
    let correct = 0;
    let highTp = 0;
    let highTotal = 0;
    let predHighSum = 0;

    for (let i = 0; i < nG; i++) {
      const pred = argmax3(pG[i]);
      if (pred === yG[i]) correct++;
      if (yG[i] === 2) {
        highTotal++;
        if (pred === 2) highTp++;
      }
      predHighSum += pG[i][2];
    }

    const topRel = topLabelEce(yG, pG, nBins);
    const highRel = ovrEce(yG, pG, 2, nBins);
    // For tiny subgroups (< 100), also keep a 5-bin curve for cleaner visual plotting while reporting exact 15-bin ECE
    const plotHighRel = nG < 100 ? ovrEce(yG, pG, 2, 5) : ovrEce(yG, pG, 2, 10);
    const empHigh = highTotal / nG;
    const meanPredHigh = predHighSum / nG;

    return {
      group: grp,
      n: nG,
      flagLt200: nG < MIN_RELIABLE_SUBGROUP_N,
      accuracy: correct / nG,
      recallHighAcuity: highTotal > 0 ? highTp / highTotal : 0,
      brierScore: multiclassBrierScore(yG, pG),
      topLabelEce: topRel.ece,
      ovrEceHighAcuity: highRel.ece,
      meanPredHighAcuity: meanPredHigh,
      empiricalHighAcuity: empHigh,
      highAcuityBias: meanPredHigh - empHigh,
      highReliability: plotHighRel,
    };
  });
}

/** Exact 95% Wilson score confidence interval (remains strictly inside [0, 1] for small n). */
export function wilsonCI(
  successes: number,
  n: number,
  z: number = WILSON_Z,
): { rate: number; lower: number; upper: number } {
  if (n <= 0) return { rate: Number.NaN, lower: Number.NaN, upper: Number.NaN };
  const p = successes / n;
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const half = (z / denom) * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n));
  return {
    rate: p,
    lower: Math.max(0, center - half),
    upper: Math.min(1, center + half),
  };
}
