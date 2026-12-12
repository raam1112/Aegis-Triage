/**
 * Synthetic ED Triage Data Generator (n = 20,000, seed = 42),
 * Protected-Attribute Firewall, Four-Way Stratified Split (50/15/15/20),
 * Zero-Leakage Verifier, and Structured DATA AUDIT.
 *
 * Mirrors triage_uncertainty/src/data_generation.py one-to-one so every chart
 * and table in the live workbench reflects exact executed calculations.
 */

import { SeededRNG } from './rng';

export const RANDOM_SEED = 42;
export const N_SAMPLES = 20_000;
export const MIN_RELIABLE_SUBGROUP_N = 200;
export const N_CLASSES = 3;

export const CLASS_LABELS = ['Low acuity', 'Medium acuity', 'High acuity'] as const;
export const ARRIVAL_MODES = ['walk_in', 'ambulance', 'transfer'] as const;
export type ArrivalMode = (typeof ARRIVAL_MODES)[number];

export const AGE_BANDS = ['18-39', '40-64', '65+'] as const;
export type AgeBand = (typeof AGE_BANDS)[number];

export const SEX_VALUES = ['female', 'male'] as const;
export type SexValue = (typeof SEX_VALUES)[number];

export const NUMERIC_FEATURES = [
  'heart_rate',
  'systolic_bp',
  'resp_rate',
  'spo2',
  'temperature',
  'pain_score',
] as const;

export const MODEL_FEATURES = [
  'heart_rate',
  'systolic_bp',
  'resp_rate',
  'spo2',
  'temperature',
  'pain_score',
  'arrival_mode',
] as const;

export const PROTECTED_ATTRIBUTES = ['age_band', 'sex'] as const;
export const AUDIT_ONLY_COLUMNS = [
  'patient_id',
  'acuity',
  'age_band',
  'sex',
  'subgroup',
  'latent_risk_true',
] as const;

export const SPLIT_RATIOS = {
  train: 0.50,
  val: 0.15,
  cal: 0.15,
  test: 0.20,
} as const;

export const ACUITY_THRESHOLDS: readonly [number, number] = [0.85, 2.25];

export interface PatientRecord {
  patient_id: string;
  heart_rate: number;
  systolic_bp: number;
  resp_rate: number | null;
  spo2: number | null;
  temperature: number | null;
  pain_score: number | null;
  arrival_mode: ArrivalMode;
  age_band: AgeBand;
  sex: SexValue;
  subgroup: string;
  latent_risk_true: number;
  acuity: 0 | 1 | 2;
}

export interface TriageSplits {
  train: PatientRecord[];
  val: PatientRecord[];
  cal: PatientRecord[];
  test: PatientRecord[];
}

export interface ClassBalanceRow {
  classId: number;
  className: string;
  overallN: number;
  overallPct: number;
  trainN: number;
  valN: number;
  calN: number;
  testN: number;
}

export interface MissingnessAuditRow {
  feature: string;
  mechanism: 'MCAR' | 'MNAR' | 'None';
  description: string;
  missingN: number;
  missingPct: number;
  missingPctLow: number;
  missingPctHigh: number;
}

export interface SubgroupAuditRow {
  group: string;
  overallN: number;
  overallPct: number;
  highAcuityPct: number;
  trainN: number;
  valN: number;
  calN: number;
  testN: number;
  flagOverallLt200: boolean;
  flagCalOrTestLt200: boolean;
  reliabilityStatus: string;
}

export interface DataAuditSummary {
  isSynthetic: true;
  nTotal: number;
  seed: number;
  classBalance: ClassBalanceRow[];
  missingness: MissingnessAuditRow[];
  subgroupsAgeBand: SubgroupAuditRow[];
  subgroupsSex: SubgroupAuditRow[];
  subgroupsIntersection: SubgroupAuditRow[];
  leakageVerified: boolean;
}

const SUBGROUP_SPECS: ReadonlyArray<{ age: AgeBand; sex: SexValue; prob: number }> = [
  { age: '18-39', sex: 'female', prob: 0.23 },
  { age: '18-39', sex: 'male', prob: 0.23 },
  { age: '40-64', sex: 'female', prob: 0.225 },
  { age: '40-64', sex: 'male', prob: 0.225 },
  { age: '65+', sex: 'male', prob: 0.0805 },
  { age: '65+', sex: 'female', prob: 0.0095 },
];

const MISSINGNESS_DOCS: Record<string, { mechanism: 'MCAR' | 'MNAR' | 'None'; description: string }> = {
  temperature: {
    mechanism: 'MCAR',
    description: '4.0% random oral probe omission during routine intake (independent of severity).',
  },
  resp_rate: {
    mechanism: 'MCAR',
    description: '3.0% random manual respiratory count omission (independent of severity).',
  },
  pain_score: {
    mechanism: 'MNAR',
    description: '3.0% baseline rising to ~32% at high latent risk (obtunded/critical patients cannot self-report).',
  },
  spo2: {
    mechanism: 'MNAR',
    description: '1.0% baseline rising to ~14% when systolic BP < 95 mmHg (hypoperfusion oximetry dropout).',
  },
  heart_rate: { mechanism: 'None', description: 'Always recorded at ED arrival.' },
  systolic_bp: { mechanism: 'None', description: 'Always recorded at ED arrival.' },
  arrival_mode: { mechanism: 'None', description: 'Always recorded at ED arrival.' },
};

/** Hard runtime firewall: throws Error if any protected or audit-only column leaks into X. */
export function assertNoProtectedAttributes(featureCols: readonly string[]): void {
  const forbidden = new Set<string>([...PROTECTED_ATTRIBUTES, ...AUDIT_ONLY_COLUMNS]);
  const leaked = featureCols.filter((c) => forbidden.has(c));
  if (leaked.length > 0) {
    throw new Error(
      `Protected or audit-only columns leaked into model features: [${leaked.join(', ')}]. ` +
        `Protected attributes [${PROTECTED_ATTRIBUTES.join(', ')}] may ONLY be used for post-hoc auditing.`,
    );
  }
}

function clip(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function softmax3(l0: number, l1: number, l2: number): [number, number, number] {
  const m = Math.max(l0, l1, l2);
  const e0 = Math.exp(l0 - m);
  const e1 = Math.exp(l1 - m);
  const e2 = Math.exp(l2 - m);
  const s = e0 + e1 + e2;
  return [e0 / s, e1 / s, e2 / s];
}

/** Generate n_samples synthetic ED triage encounters with fixed seed. */
export function generateSyntheticTriageData(
  nSamples: number = N_SAMPLES,
  seed: number = RANDOM_SEED,
): PatientRecord[] {
  assertNoProtectedAttributes(MODEL_FEATURES);
  const rng = new SeededRNG(seed);
  const subgroupProbs = SUBGROUP_SPECS.map((s) => s.prob);
  const compProbs = [0.65, 0.25, 0.10];
  const compMeans = [0.0, 1.30, 2.75];
  const compStds = [0.65, 0.70, 0.80];

  const rows: PatientRecord[] = new Array(nSamples);
  const [lowCut, highCut] = ACUITY_THRESHOLDS;

  for (let i = 0; i < nSamples; i++) {
    const sgSpec = SUBGROUP_SPECS[rng.choice(subgroupProbs)];
    const age = sgSpec.age;
    const sex = sgSpec.sex;
    const subgroup = `${age}_${sex}`;

    const isSenior = age === '65+';
    const isSeniorFemale = isSenior && sex === 'female';
    const isSeniorMale = isSenior && sex === 'male';

    const comp = rng.choice(compProbs);
    let sPhys = rng.normal(compMeans[comp], compStds[comp]);
    if (isSeniorMale) sPhys += 0.25;
    if (isSeniorFemale) sPhys += 0.35;
    const u = Math.max(0.0, sPhys);

    const hr = clip(
      78.0 + 14.0 * u - (isSeniorFemale ? 6.5 * u : 0.0) + rng.normal(0, 12.0),
      38.0,
      195.0,
    );
    const sbp = clip(
      124.0 + (isSenior ? 10.0 : 0.0) - 9.5 * u + rng.normal(0, 16.0),
      60.0,
      225.0,
    );
    const rr = clip(15.5 + 3.2 * u + rng.normal(0, 2.5), 8.0, 44.0);
    const spo2 = clip(98.2 - 2.3 * u + rng.normal(0, 1.4), 72.0, 100.0);
    const temp = clip(
      36.9 + 0.45 * u - (isSeniorFemale ? 0.35 * u : 0.0) + rng.normal(0, 0.55),
      34.5,
      41.2,
    );
    const pain = clip(
      Math.round(2.5 + 1.75 * u - (isSeniorFemale ? 1.0 : 0.0) + rng.normal(0, 2.0)),
      0,
      10,
    );

    const arrivalProbs = softmax3(0.0, -2.10 + 1.15 * u, -3.40 + 1.25 * u);
    const arrivalMode = ARRIVAL_MODES[rng.choice(arrivalProbs)];

    // True physiological risk computed BEFORE missingness masking
    const zVitals =
      0.030 * Math.max(hr - 95.0, 0.0) +
      0.045 * Math.max(55.0 - hr, 0.0) +
      0.055 * Math.max(100.0 - sbp, 0.0) +
      0.020 * Math.max(sbp - 175.0, 0.0) +
      0.140 * Math.max(rr - 20.0, 0.0) +
      0.220 * Math.max(10.0 - rr, 0.0) +
      0.280 * Math.max(95.0 - spo2, 0.0) +
      0.550 * Math.max(temp - 38.0, 0.0) +
      0.700 * Math.max(35.8 - temp, 0.0) +
      0.140 * Math.max(pain - 5.0, 0.0) +
      (arrivalMode === 'ambulance' ? 0.90 : arrivalMode === 'transfer' ? 1.20 : 0.0) +
      (hr > 105.0 && sbp < 100.0 ? 0.85 : 0.0) +
      (spo2 < 93.0 && rr > 22.0 ? 0.75 : 0.0);

    const subgroupShift = isSeniorFemale ? 1.15 : isSeniorMale ? 0.30 : 0.0;
    const subgroupNoiseSd = isSeniorFemale ? 1.30 : isSeniorMale ? 0.75 : 0.65;
    const latentRiskTrue = zVitals + subgroupShift;
    const zNoisy = latentRiskTrue + rng.normal(0, subgroupNoiseSd);

    const acuity: 0 | 1 | 2 = zNoisy < lowCut ? 0 : zNoisy < highCut ? 1 : 2;

    // Documented MCAR & MNAR missingness
    const tempObs = rng.next() < 0.04 ? null : Math.round(temp * 100) / 100;
    const rrObs = rng.next() < 0.03 ? null : Math.round(rr * 10) / 10;

    const pMissPain = 0.03 + 0.29 / (1.0 + Math.exp(-2.2 * (latentRiskTrue - 2.4)));
    const painObs = rng.next() < pMissPain ? null : pain;

    const pMissSpo2 = sbp < 95.0 ? 0.14 : 0.01;
    const spo2Obs = rng.next() < pMissSpo2 ? null : Math.round(spo2 * 10) / 10;

    rows[i] = {
      patient_id: `ED-${String(i).padStart(6, '0')}`,
      heart_rate: Math.round(hr * 10) / 10,
      systolic_bp: Math.round(sbp * 10) / 10,
      resp_rate: rrObs,
      spo2: spo2Obs,
      temperature: tempObs,
      pain_score: painObs,
      arrival_mode: arrivalMode,
      age_band: age,
      sex,
      subgroup,
      latent_risk_true: Math.round(latentRiskTrue * 10000) / 10000,
      acuity,
    };
  }

  return rows;
}

/** Verify strictly zero overlap across train/val/cal/test and exact row conservation. */
export function verifyNoSplitLeakage(splits: TriageSplits, expectedTotal?: number): void {
  const entries: Array<[string, PatientRecord[]]> = [
    ['train', splits.train],
    ['val', splits.val],
    ['cal', splits.cal],
    ['test', splits.test],
  ];
  const idSets = new Map<string, Set<string>>();

  for (const [name, list] of entries) {
    const s = new Set<string>();
    for (const r of list) {
      if (s.has(r.patient_id)) {
        throw new Error(`Duplicate patient_id '${r.patient_id}' inside '${name}' split.`);
      }
      s.add(r.patient_id);
    }
    idSets.set(name, s);
  }

  for (let i = 0; i < entries.length; i++) {
    for (let j = i + 1; j < entries.length; j++) {
      const [aName] = entries[i];
      const [bName] = entries[j];
      const aSet = idSets.get(aName)!;
      const bSet = idSets.get(bName)!;
      for (const id of aSet) {
        if (bSet.has(id)) {
          throw new Error(`DATA LEAKAGE DETECTED: patient_id '${id}' shared between '${aName}' and '${bName}'.`);
        }
      }
    }
  }

  if (expectedTotal !== undefined) {
    const total = splits.train.length + splits.val.length + splits.cal.length + splits.test.length;
    if (total !== expectedTotal) {
      throw new Error(`Split sum (${total}) != expected total (${expectedTotal}).`);
    }
  }
}

/** Exact deterministic four-way stratified split (50 / 15 / 15 / 20) on (subgroup, acuity). */
export function stratifiedFourWaySplit(
  records: readonly PatientRecord[],
  seed: number = RANDOM_SEED,
): TriageSplits {
  const rng = new SeededRNG(seed + 101);
  const buckets = new Map<string, PatientRecord[]>();

  for (const r of records) {
    const key = `${r.subgroup}__y${r.acuity}`;
    const list = buckets.get(key);
    if (list) list.push(r);
    else buckets.set(key, [r]);
  }

  const train: PatientRecord[] = [];
  const val: PatientRecord[] = [];
  const cal: PatientRecord[] = [];
  const test: PatientRecord[] = [];

  // Allocate each stratum proportionally with largest-remainder rounding so global totals hit 50/15/15/20 closely
  const sortedKeys = Array.from(buckets.keys()).sort();
  let fracVal = 0;
  let fracCal = 0;
  let fracTest = 0;

  for (const key of sortedKeys) {
    const grp = rng.shuffle([...buckets.get(key)!]);
    const m = grp.length;

    const exactVal = m * SPLIT_RATIOS.val + fracVal;
    const nVal = Math.floor(exactVal);
    fracVal = exactVal - nVal;

    const exactCal = m * SPLIT_RATIOS.cal + fracCal;
    const nCal = Math.floor(exactCal);
    fracCal = exactCal - nCal;

    const exactTest = m * SPLIT_RATIOS.test + fracTest;
    const nTest = Math.floor(exactTest);
    fracTest = exactTest - nTest;

    const nTrain = m - nVal - nCal - nTest;

    let cursor = 0;
    for (let i = 0; i < nTrain; i++) train.push(grp[cursor++]);
    for (let i = 0; i < nVal; i++) val.push(grp[cursor++]);
    for (let i = 0; i < nCal; i++) cal.push(grp[cursor++]);
    for (let i = 0; i < nTest; i++) test.push(grp[cursor++]);
  }

  const splits: TriageSplits = {
    train: rng.shuffle(train),
    val: rng.shuffle(val),
    cal: rng.shuffle(cal),
    test: rng.shuffle(test),
  };

  verifyNoSplitLeakage(splits, records.length);
  return splits;
}

/** Build full DATA AUDIT tables (class balance, MCAR/MNAR missingness, subgroup reliability). */
export function buildDataAudit(records: readonly PatientRecord[], splits: TriageSplits): DataAuditSummary {
  const n = records.length;

  const classBalance: ClassBalanceRow[] = [0, 1, 2].map((cid) => {
    const overallN = records.filter((r) => r.acuity === cid).length;
    return {
      classId: cid,
      className: CLASS_LABELS[cid],
      overallN,
      overallPct: (overallN / n) * 100,
      trainN: splits.train.filter((r) => r.acuity === cid).length,
      valN: splits.val.filter((r) => r.acuity === cid).length,
      calN: splits.cal.filter((r) => r.acuity === cid).length,
      testN: splits.test.filter((r) => r.acuity === cid).length,
    };
  });

  const lowRows = records.filter((r) => r.acuity === 0);
  const highRows = records.filter((r) => r.acuity === 2);

  const missingness: MissingnessAuditRow[] = MODEL_FEATURES.map((feat) => {
    const isMissing = (r: PatientRecord): boolean => {
      const v = r[feat];
      return v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));
    };
    const missingN = records.filter(isMissing).length;
    const missLow = lowRows.filter(isMissing).length;
    const missHigh = highRows.filter(isMissing).length;
    const doc = MISSINGNESS_DOCS[feat];
    return {
      feature: feat,
      mechanism: doc.mechanism,
      description: doc.description,
      missingN,
      missingPct: (missingN / n) * 100,
      missingPctLow: lowRows.length > 0 ? (missLow / lowRows.length) * 100 : 0,
      missingPctHigh: highRows.length > 0 ? (missHigh / highRows.length) * 100 : 0,
    };
  });

  const auditGroup = (getter: (r: PatientRecord) => string): SubgroupAuditRow[] => {
    const keys = Array.from(new Set(records.map(getter))).sort();
    return keys.map((grp) => {
      const allG = records.filter((r) => getter(r) === grp);
      const trainN = splits.train.filter((r) => getter(r) === grp).length;
      const valN = splits.val.filter((r) => getter(r) === grp).length;
      const calN = splits.cal.filter((r) => getter(r) === grp).length;
      const testN = splits.test.filter((r) => getter(r) === grp).length;
      const highAcuityPct =
        allG.length > 0 ? (allG.filter((r) => r.acuity === 2).length / allG.length) * 100 : 0;
      const flagOverallLt200 = allG.length < MIN_RELIABLE_SUBGROUP_N;
      const flagCalOrTestLt200 = calN < MIN_RELIABLE_SUBGROUP_N || testN < MIN_RELIABLE_SUBGROUP_N;
      const reliabilityStatus = flagOverallLt200
        ? 'Unreliable (n < 200 overall & per-split)'
        : flagCalOrTestLt200
          ? 'Caution (n < 200 in cal/test)'
          : 'Reliable';
      return {
        group: grp,
        overallN: allG.length,
        overallPct: (allG.length / n) * 100,
        highAcuityPct,
        trainN,
        valN,
        calN,
        testN,
        flagOverallLt200,
        flagCalOrTestLt200,
        reliabilityStatus,
      };
    });
  };

  return {
    isSynthetic: true,
    nTotal: n,
    seed: RANDOM_SEED,
    classBalance,
    missingness,
    subgroupsAgeBand: auditGroup((r) => r.age_band),
    subgroupsSex: auditGroup((r) => r.sex),
    subgroupsIntersection: auditGroup((r) => r.subgroup),
    leakageVerified: true,
  };
}
