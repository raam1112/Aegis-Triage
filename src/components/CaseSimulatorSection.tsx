import React, { useEffect, useMemo, useState } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FlaskConical,
  Play,
  ShieldCheck,
  Stethoscope,
} from 'lucide-react';
import {
  AGE_BANDS,
  AgeBand,
  ArrivalMode,
  SEX_VALUES,
  SexValue,
} from '../lib/ml/data';
import {
  ActivePipelineSettings,
  ConformalMode,
  SingleCasePrediction,
  predictSingleCase,
} from '../lib/ml/inference';
import { ClinicalInput } from '../lib/ml/models';
import {
  SamplePatientCard,
  SimulatorExampleCase,
  SimulatorExampleKey,
  TriageDashboardData,
} from '../lib/ml/pipeline';

interface CaseSimulatorSectionProps {
  data: TriageDashboardData;
  settings: ActivePipelineSettings;
  onChangeConformalMode: (mode: ConformalMode) => void;
  externalCase?: { patient: SamplePatientCard; seq: number } | null;
}

interface SimulatorFormState {
  heartRate: string;
  systolicBp: string;
  respRate: string;
  respRateMissing: boolean;
  spo2: string;
  spo2Missing: boolean;
  temperature: string;
  temperatureMissing: boolean;
  painScore: string;
  painCannotReport: boolean;
  arrivalMode: ArrivalMode;
  ageBand: AgeBand;
  sex: SexValue;
}

const CLASS_META = [
  {
    idx: 0 as const,
    name: 'Low',
    chipLabel: 'low',
    bg: 'bg-emerald-500/15',
    text: 'text-emerald-600 dark:text-emerald-300',
    border: 'border-emerald-500/40',
    bar: 'bg-emerald-500',
  },
  {
    idx: 1 as const,
    name: 'Medium',
    chipLabel: 'medium',
    bg: 'bg-amber-500/15',
    text: 'text-amber-700 dark:text-amber-300',
    border: 'border-amber-500/40',
    bar: 'bg-amber-500',
  },
  {
    idx: 2 as const,
    name: 'High',
    chipLabel: 'high',
    bg: 'bg-rose-500/15',
    text: 'text-rose-600 dark:text-rose-300',
    border: 'border-rose-500/40',
    bar: 'bg-rose-500',
  },
] as const;

const EXAMPLE_ACCENT: Record<SimulatorExampleKey, string> = {
  low: 'border-emerald-500/40 text-emerald-700 dark:text-emerald-300 bg-emerald-500/10 hover:bg-emerald-500/20',
  medium: 'border-amber-500/40 text-amber-700 dark:text-amber-300 bg-amber-500/10 hover:bg-amber-500/20',
  high: 'border-rose-500/40 text-rose-700 dark:text-rose-300 bg-rose-500/10 hover:bg-rose-500/20',
  review: 'border-cyan-500/40 text-cyan-700 dark:text-cyan-300 bg-cyan-500/10 hover:bg-cyan-500/20',
};

const ARRIVAL_OPTIONS: ReadonlyArray<{ value: ArrivalMode; label: string }> = [
  { value: 'walk_in', label: 'Walk-in' },
  { value: 'ambulance', label: 'Ambulance' },
  { value: 'transfer', label: 'Transfer' },
];

function formFromMeasurements(src: {
  heartRate: number;
  systolicBp: number;
  respRate: number | null;
  spo2: number | null;
  temperature: number | null;
  painScore: number | null;
  arrivalMode: ArrivalMode;
  ageBand: AgeBand;
  sex: SexValue;
}): SimulatorFormState {
  return {
    heartRate: String(src.heartRate),
    systolicBp: String(src.systolicBp),
    respRate: src.respRate !== null ? String(src.respRate) : '16',
    respRateMissing: src.respRate === null,
    spo2: src.spo2 !== null ? String(src.spo2) : '97',
    spo2Missing: src.spo2 === null,
    temperature: src.temperature !== null ? String(src.temperature) : '37.0',
    temperatureMissing: src.temperature === null,
    painScore: src.painScore !== null ? String(src.painScore) : '3',
    painCannotReport: src.painScore === null,
    arrivalMode: src.arrivalMode,
    ageBand: src.ageBand,
    sex: src.sex,
  };
}

function parseFormToClinical(
  form: SimulatorFormState,
): { clinical: ClinicalInput; error: null } | { clinical: null; error: string } {
  const hr = Number(form.heartRate);
  if (form.heartRate.trim() === '' || !Number.isFinite(hr) || hr < 20 || hr > 260) {
    return { clinical: null, error: 'Enter a valid heart rate between 20 and 260 beats/min.' };
  }

  const sbp = Number(form.systolicBp);
  if (form.systolicBp.trim() === '' || !Number.isFinite(sbp) || sbp < 40 || sbp > 280) {
    return { clinical: null, error: 'Enter a valid systolic blood pressure between 40 and 280 mmHg.' };
  }

  let rr: number | null = null;
  if (!form.respRateMissing) {
    const parsed = Number(form.respRate);
    if (form.respRate.trim() === '' || !Number.isFinite(parsed) || parsed < 4 || parsed > 70) {
      return { clinical: null, error: 'Enter a valid respiratory rate (4–70 breaths/min) or mark Not recorded.' };
    }
    rr = parsed;
  }

  let spo2: number | null = null;
  if (!form.spo2Missing) {
    const parsed = Number(form.spo2);
    if (form.spo2.trim() === '' || !Number.isFinite(parsed) || parsed < 50 || parsed > 100) {
      return { clinical: null, error: 'Enter a valid oxygen saturation (50–100%) or mark Not recorded.' };
    }
    spo2 = parsed;
  }

  let temp: number | null = null;
  if (!form.temperatureMissing) {
    const parsed = Number(form.temperature);
    if (form.temperature.trim() === '' || !Number.isFinite(parsed) || parsed < 30 || parsed > 44) {
      return { clinical: null, error: 'Enter a valid temperature (30–44 °C) or mark Not recorded.' };
    }
    temp = parsed;
  }

  let pain: number | null = null;
  if (!form.painCannotReport) {
    const parsed = Number(form.painScore);
    if (form.painScore.trim() === '' || !Number.isFinite(parsed) || parsed < 0 || parsed > 10) {
      return { clinical: null, error: 'Enter a pain score between 0 and 10, or select "Cannot report".' };
    }
    pain = parsed;
  }

  return {
    clinical: {
      heart_rate: hr,
      systolic_bp: sbp,
      resp_rate: rr,
      spo2,
      temperature: temp,
      pain_score: pain,
      arrival_mode: form.arrivalMode,
    },
    error: null,
  };
}

export const CaseSimulatorSection: React.FC<CaseSimulatorSectionProps> = ({
  data,
  settings,
  onChangeConformalMode,
  externalCase,
}) => {
  const defaultExample = data.simulatorExamples[0];

  const [form, setForm] = useState<SimulatorFormState>(() => formFromMeasurements(defaultExample));
  const [submittedClinical, setSubmittedClinical] = useState<ClinicalInput>(() => ({
    heart_rate: defaultExample.heartRate,
    systolic_bp: defaultExample.systolicBp,
    resp_rate: defaultExample.respRate,
    spo2: defaultExample.spo2,
    temperature: defaultExample.temperature,
    pain_score: defaultExample.painScore,
    arrival_mode: defaultExample.arrivalMode,
  }));
  const [submittedSubgroup, setSubmittedSubgroup] = useState<{ ageBand: AgeBand; sex: SexValue }>({
    ageBand: defaultExample.ageBand,
    sex: defaultExample.sex,
  });
  const [sourceTag, setSourceTag] = useState<string>(`Example: ${defaultExample.label} (${defaultExample.patientId})`);
  const [activeExampleKey, setActiveExampleKey] = useState<SimulatorExampleKey | null>(defaultExample.key);
  const [selectedConformalId, setSelectedConformalId] = useState<string>('');
  const [isDirty, setIsDirty] = useState<boolean>(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [predictionCount, setPredictionCount] = useState<number>(1);

  // Sync when a patient is loaded from a Conformal Studio card
  useEffect(() => {
    if (!externalCase) return;
    const p = externalCase.patient;
    setForm(formFromMeasurements(p));
    setSubmittedClinical({
      heart_rate: p.heartRate,
      systolic_bp: p.systolicBp,
      resp_rate: p.respRate,
      spo2: p.spo2,
      temperature: p.temperature,
      pain_score: p.painScore,
      arrival_mode: p.arrivalMode,
    });
    setSubmittedSubgroup({ ageBand: p.ageBand, sex: p.sex });
    setSourceTag(`Loaded from Conformal card ${p.id} (${p.subgroup.replace('_', ' ')})`);
    setActiveExampleKey(null);
    setSelectedConformalId(p.id);
    setIsDirty(false);
    setValidationError(null);
    setPredictionCount((c) => c + 1);
  }, [externalCase]);

  // Run exact inference over the last submitted clinical input using the active dashboard settings
  const prediction: SingleCasePrediction = useMemo(
    () => predictSingleCase(data, submittedClinical, settings, submittedSubgroup),
    [data, submittedClinical, settings, submittedSubgroup],
  );

  const updateField = <K extends keyof SimulatorFormState>(key: K, value: SimulatorFormState[K]) => {
    setForm((prev) => ({ ...prev, [key]: value }));
    setIsDirty(true);
    setValidationError(null);
    if (key !== 'ageBand' && key !== 'sex') {
      setActiveExampleKey(null);
    }
  };

  const handleLoadExample = (ex: SimulatorExampleCase) => {
    setForm(formFromMeasurements(ex));
    setSubmittedClinical({
      heart_rate: ex.heartRate,
      systolic_bp: ex.systolicBp,
      resp_rate: ex.respRate,
      spo2: ex.spo2,
      temperature: ex.temperature,
      pain_score: ex.painScore,
      arrival_mode: ex.arrivalMode,
    });
    setSubmittedSubgroup({ ageBand: ex.ageBand, sex: ex.sex });
    setSourceTag(`Example: ${ex.label} (${ex.patientId})`);
    setActiveExampleKey(ex.key);
    setSelectedConformalId('');
    setIsDirty(false);
    setValidationError(null);
    setPredictionCount((c) => c + 1);
  };

  const handleLoadConformalCard = (patientId: string) => {
    setSelectedConformalId(patientId);
    const p = data.samplePatients.find((sp) => sp.id === patientId);
    if (!p) return;
    setForm(formFromMeasurements(p));
    setSubmittedClinical({
      heart_rate: p.heartRate,
      systolic_bp: p.systolicBp,
      resp_rate: p.respRate,
      spo2: p.spo2,
      temperature: p.temperature,
      pain_score: p.painScore,
      arrival_mode: p.arrivalMode,
    });
    setSubmittedSubgroup({ ageBand: p.ageBand, sex: p.sex });
    setSourceTag(`Loaded from Conformal card ${p.id} (${p.subgroup.replace('_', ' ')})`);
    setActiveExampleKey(null);
    setIsDirty(false);
    setValidationError(null);
    setPredictionCount((c) => c + 1);
  };

  const handlePredictSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseFormToClinical(form);
    if (!parsed.clinical) {
      setValidationError(parsed.error);
      return;
    }
    setValidationError(null);
    setSubmittedClinical(parsed.clinical);
    setSubmittedSubgroup({ ageBand: form.ageBand, sex: form.sex });
    if (isDirty) {
      setSourceTag('Custom edited case (isolated from audit)');
    }
    setIsDirty(false);
    setPredictionCount((c) => c + 1);
  };

  const firstChoiceMeta = CLASS_META[prediction.firstChoice];
  const includedClasses = CLASS_META.filter((c) => prediction.predSet[c.idx]);
  const autoMeta = prediction.autoUrgency !== null ? CLASS_META[prediction.autoUrgency] : null;

  const calLabel =
    settings.calibrationMethod === 'none'
      ? 'None (raw)'
      : settings.calibrationMethod === 'isotonic'
        ? 'Isotonic (PAV)'
        : `Temp T=${settings.temperatureT.toFixed(2)}`;

  const modelLabel = settings.classifierModel === 'gboost' ? 'Boosted Trees' : 'Logistic Reg';

  return (
    <section
      id="simulator"
      className="min-h-screen flex items-center py-24 px-4 sm:px-6 lg:px-8 no-print"
    >
      <motion.div
        initial={{ opacity: 0, y: 28 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.12 }}
        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
        className="max-w-7xl mx-auto w-full space-y-6"
      >
        {/* Header + Synthetic Research Demo Badge */}
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="max-w-2xl">
            <div className="flex flex-wrap items-center gap-2.5">
              <p className="text-xs font-mono uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-400">
                01 · Try Your Own Case
              </p>
              <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono font-semibold bg-violet-500/15 text-violet-700 dark:text-violet-300 border border-violet-500/35">
                <FlaskConical className="w-3 h-3" />
                Synthetic research demo
              </span>
            </div>
            <h2 className="text-3xl sm:text-4xl font-bold tracking-tight mt-2">
              Test Any Simulated Patient Through the Live Pipeline
            </h2>
            <p className="text-sm sm:text-base text-slate-600 dark:text-slate-400 mt-2">
              Enter clinical measurements or load an editable synthetic cohort example to run live preprocessing,
              classification, calibration, conformal sets, and abstention—strictly isolated from cohort audit metrics.
            </p>
          </div>

          {/* Active Dashboard Pipeline Settings Strip + Standard/Mondrian Switch */}
          <div className="glass-panel rounded-2xl p-3 sm:p-3.5 flex flex-wrap items-center gap-2 text-xs font-mono shrink-0">
            <span className="px-2 py-1 rounded-lg bg-slate-200/70 dark:bg-slate-800/80 text-slate-700 dark:text-slate-200">
              {modelLabel}
            </span>
            <span className="px-2 py-1 rounded-lg bg-slate-200/70 dark:bg-slate-800/80 text-slate-700 dark:text-slate-200">
              {calLabel}
            </span>
            <span className="px-2 py-1 rounded-lg bg-slate-200/70 dark:bg-slate-800/80 text-cyan-700 dark:text-cyan-300">
              α={settings.alpha.toFixed(2)} · k={settings.setSizeK}
            </span>
            <div
              role="group"
              aria-label="Simulator conformal method"
              className="inline-flex rounded-xl p-0.5 bg-slate-200/80 dark:bg-slate-900/80 border border-slate-300/60 dark:border-slate-700"
            >
              <button
                type="button"
                onClick={() => onChangeConformalMode('standard')}
                className={`px-2.5 py-1.5 min-h-[34px] rounded-lg text-[11px] font-semibold transition-all ${
                  settings.conformalMode === 'standard'
                    ? 'bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-950'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                Standard
              </button>
              <button
                type="button"
                onClick={() => onChangeConformalMode('mondrian')}
                className={`px-2.5 py-1.5 min-h-[34px] rounded-lg text-[11px] font-semibold transition-all ${
                  settings.conformalMode === 'mondrian'
                    ? 'bg-gradient-to-r from-cyan-400 to-violet-400 text-slate-950'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                Mondrian
              </button>
            </div>
          </div>
        </div>

        {/* 4 Verified Editable Examples + Conformal Card Loader Bar */}
        <div className="glass-panel rounded-2xl p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400 mr-1">
              Synthetic examples:
            </span>
            {data.simulatorExamples.map((ex) => {
              const active = activeExampleKey === ex.key;
              return (
                <button
                  key={ex.key}
                  type="button"
                  onClick={() => handleLoadExample(ex)}
                  className={`px-3.5 py-2 min-h-[40px] rounded-xl text-xs font-semibold border transition-all ${
                    EXAMPLE_ACCENT[ex.key]
                  } ${active ? 'ring-2 ring-cyan-400/70 shadow-sm' : 'opacity-85'}`}
                >
                  {ex.label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <label
              htmlFor="load-conformal-card-select"
              className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400 whitespace-nowrap"
            >
              Conformal card:
            </label>
            <select
              id="load-conformal-card-select"
              value={selectedConformalId}
              onChange={(e) => handleLoadConformalCard(e.target.value)}
              className="min-h-[40px] rounded-xl px-3 py-1.5 text-xs font-mono bg-white/80 dark:bg-slate-900/80 border border-slate-300/70 dark:border-slate-700 text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-cyan-400"
            >
              <option value="">Load any of 12 cards…</option>
              {data.samplePatients.map((sp) => (
                <option key={sp.id} value={sp.id}>
                  {sp.id} ({sp.subgroup.replace('_', ' ')})
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Main 2-Column Workspace: Left = Patient Form | Right = Single Result Card */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* LEFT: Simulated Patient Input Form */}
          <form
            onSubmit={handlePredictSubmit}
            className="lg:col-span-7 glass-panel rounded-3xl p-5 sm:p-7 space-y-5"
            noValidate
          >
            <div className="flex items-center justify-between gap-2 border-b border-slate-200/70 dark:border-slate-800 pb-3">
              <div className="flex items-center gap-2">
                <Activity className="w-4 h-4 text-cyan-400" />
                <h3 className="text-base font-semibold">Simulated Patient Measurements</h3>
              </div>
              <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                7 clinical model features
              </span>
            </div>

            {/* Numeric Vitals Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Heart rate */}
              <div className="space-y-1.5">
                <label
                  htmlFor="sim-heart-rate"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Heart rate <span className="font-mono text-slate-500">(beats/min)</span>
                </label>
                <input
                  id="sim-heart-rate"
                  type="number"
                  step="0.1"
                  min={20}
                  max={260}
                  value={form.heartRate}
                  onChange={(e) => updateField('heartRate', e.target.value)}
                  className="w-full min-h-[44px] rounded-xl px-3.5 py-2 font-mono text-sm bg-white/80 dark:bg-slate-900/75 border border-slate-300/80 dark:border-slate-700 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-cyan-400"
                />
              </div>

              {/* Systolic BP */}
              <div className="space-y-1.5">
                <label
                  htmlFor="sim-systolic-bp"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Systolic blood pressure <span className="font-mono text-slate-500">(mmHg)</span>
                </label>
                <input
                  id="sim-systolic-bp"
                  type="number"
                  step="0.1"
                  min={40}
                  max={280}
                  value={form.systolicBp}
                  onChange={(e) => updateField('systolicBp', e.target.value)}
                  className="w-full min-h-[44px] rounded-xl px-3.5 py-2 font-mono text-sm bg-white/80 dark:bg-slate-900/75 border border-slate-300/80 dark:border-slate-700 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-cyan-400"
                />
              </div>

              {/* Respiratory rate */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="sim-resp-rate"
                    className="text-xs font-medium text-slate-700 dark:text-slate-300"
                  >
                    Respiratory rate <span className="font-mono text-slate-500">(breaths/min)</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-500 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={form.respRateMissing}
                      onChange={(e) => updateField('respRateMissing', e.target.checked)}
                      className="rounded border-slate-400 accent-cyan-500"
                    />
                    Missing
                  </label>
                </div>
                <input
                  id="sim-resp-rate"
                  type="number"
                  step="0.1"
                  min={4}
                  max={70}
                  disabled={form.respRateMissing}
                  value={form.respRateMissing ? '' : form.respRate}
                  placeholder={form.respRateMissing ? 'Not recorded (MCAR)' : ''}
                  onChange={(e) => updateField('respRate', e.target.value)}
                  className="w-full min-h-[44px] rounded-xl px-3.5 py-2 font-mono text-sm bg-white/80 dark:bg-slate-900/75 border border-slate-300/80 dark:border-slate-700 text-slate-900 dark:text-slate-100 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-cyan-400"
                />
              </div>

              {/* Oxygen saturation */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="sim-spo2"
                    className="text-xs font-medium text-slate-700 dark:text-slate-300"
                  >
                    Oxygen saturation <span className="font-mono text-slate-500">(%)</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-500 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={form.spo2Missing}
                      onChange={(e) => updateField('spo2Missing', e.target.checked)}
                      className="rounded border-slate-400 accent-cyan-500"
                    />
                    Missing
                  </label>
                </div>
                <input
                  id="sim-spo2"
                  type="number"
                  step="0.1"
                  min={50}
                  max={100}
                  disabled={form.spo2Missing}
                  value={form.spo2Missing ? '' : form.spo2}
                  placeholder={form.spo2Missing ? 'Not recorded (MNAR)' : ''}
                  onChange={(e) => updateField('spo2', e.target.value)}
                  className="w-full min-h-[44px] rounded-xl px-3.5 py-2 font-mono text-sm bg-white/80 dark:bg-slate-900/75 border border-slate-300/80 dark:border-slate-700 text-slate-900 dark:text-slate-100 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-cyan-400"
                />
              </div>

              {/* Temperature */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="sim-temperature"
                    className="text-xs font-medium text-slate-700 dark:text-slate-300"
                  >
                    Temperature <span className="font-mono text-slate-500">(°C)</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-500 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={form.temperatureMissing}
                      onChange={(e) => updateField('temperatureMissing', e.target.checked)}
                      className="rounded border-slate-400 accent-cyan-500"
                    />
                    Missing
                  </label>
                </div>
                <input
                  id="sim-temperature"
                  type="number"
                  step="0.01"
                  min={30}
                  max={44}
                  disabled={form.temperatureMissing}
                  value={form.temperatureMissing ? '' : form.temperature}
                  placeholder={form.temperatureMissing ? 'Not recorded (MCAR)' : ''}
                  onChange={(e) => updateField('temperature', e.target.value)}
                  className="w-full min-h-[44px] rounded-xl px-3.5 py-2 font-mono text-sm bg-white/80 dark:bg-slate-900/75 border border-slate-300/80 dark:border-slate-700 text-slate-900 dark:text-slate-100 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-cyan-400"
                />
              </div>

              {/* Pain score (0-10) + Cannot report (preserves missing separately from 0) */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="sim-pain-score"
                    className="text-xs font-medium text-slate-700 dark:text-slate-300"
                  >
                    Pain score <span className="font-mono text-slate-500">(0–10)</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 text-[11px] font-mono text-rose-600 dark:text-rose-300 font-semibold cursor-pointer">
                    <input
                      id="sim-pain-cannot-report"
                      type="checkbox"
                      checked={form.painCannotReport}
                      onChange={(e) => updateField('painCannotReport', e.target.checked)}
                      className="rounded border-rose-400 accent-rose-500"
                    />
                    Cannot report
                  </label>
                </div>
                <input
                  id="sim-pain-score"
                  type="number"
                  step="1"
                  min={0}
                  max={10}
                  disabled={form.painCannotReport}
                  value={form.painCannotReport ? '' : form.painScore}
                  placeholder={form.painCannotReport ? 'Cannot report (missing ≠ 0)' : ''}
                  onChange={(e) => updateField('painScore', e.target.value)}
                  className={`w-full min-h-[44px] rounded-xl px-3.5 py-2 font-mono text-sm bg-white/80 dark:bg-slate-900/75 border text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-cyan-400 ${
                    form.painCannotReport
                      ? 'border-rose-500/45 bg-rose-500/5 placeholder:text-rose-500/80 dark:placeholder:text-rose-300/80'
                      : 'border-slate-300/80 dark:border-slate-700'
                  }`}
                />
              </div>
            </div>

            {/* Arrival mode */}
            <div className="space-y-2">
              <div className="text-xs font-medium text-slate-700 dark:text-slate-300">Arrival mode</div>
              <div
                role="group"
                aria-label="Arrival mode"
                className="grid grid-cols-3 gap-2"
              >
                {ARRIVAL_OPTIONS.map((opt) => {
                  const active = form.arrivalMode === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => updateField('arrivalMode', opt.value)}
                      className={`min-h-[44px] px-3 py-2 rounded-xl text-xs sm:text-sm font-medium border transition-all ${
                        active
                          ? 'bg-gradient-to-r from-cyan-400/20 to-violet-500/20 border-cyan-400 text-cyan-700 dark:text-cyan-200 font-semibold'
                          : 'border-slate-300/70 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:border-cyan-400/40'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Mondrian-Only Subgroup Selectors (Strictly Outside Classifier Inputs) */}
            <AnimatePresence initial={false}>
              {settings.conformalMode === 'mondrian' && (
                <motion.div
                  key="mondrian-controls"
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.24 }}
                  className="overflow-hidden"
                >
                  <div className="rounded-2xl p-4 bg-violet-500/8 border border-violet-500/30 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-violet-700 dark:text-violet-300">
                        <ShieldCheck className="w-4 h-4" />
                        Mondrian Group-Specific Cutoff (Audit / Conformal Only)
                      </span>
                      <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                        Excluded from classifier inputs
                      </span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <div className="space-y-1.5">
                        <label
                          htmlFor="sim-age-band"
                          className="block text-xs font-medium text-slate-700 dark:text-slate-300"
                        >
                          Age band
                        </label>
                        <select
                          id="sim-age-band"
                          value={form.ageBand}
                          onChange={(e) => updateField('ageBand', e.target.value as AgeBand)}
                          className="w-full min-h-[44px] rounded-xl px-3 py-2 font-mono text-xs bg-white/85 dark:bg-slate-900/85 border border-violet-400/40 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-violet-400"
                        >
                          {AGE_BANDS.map((ab) => (
                            <option key={ab} value={ab}>
                              {ab}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="space-y-1.5">
                        <label
                          htmlFor="sim-sex"
                          className="block text-xs font-medium text-slate-700 dark:text-slate-300"
                        >
                          Sex
                        </label>
                        <select
                          id="sim-sex"
                          value={form.sex}
                          onChange={(e) => updateField('sex', e.target.value as SexValue)}
                          className="w-full min-h-[44px] rounded-xl px-3 py-2 font-mono text-xs bg-white/85 dark:bg-slate-900/85 border border-violet-400/40 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-violet-400"
                        >
                          {SEX_VALUES.map((sx) => (
                            <option key={sx} value={sx}>
                              {sx === 'female' ? 'Female' : 'Male'}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            {/* Validation Error Banner */}
            {validationError && (
              <div
                role="alert"
                className="rounded-xl px-4 py-2.5 text-xs font-medium bg-rose-500/12 border border-rose-500/40 text-rose-700 dark:text-rose-200 flex items-center gap-2"
              >
                <AlertTriangle className="w-4 h-4 shrink-0 text-rose-500" />
                {validationError}
              </div>
            )}

            {/* Submit Row */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <button
                type="submit"
                className="inline-flex items-center justify-center gap-2 px-6 py-3 min-h-[48px] rounded-xl font-semibold text-sm text-slate-950 bg-gradient-to-r from-cyan-400 to-violet-400 hover:brightness-110 shadow-lg shadow-cyan-500/25 transition-all hover:-translate-y-0.5"
              >
                <Play className="w-4 h-4 fill-current" />
                Predict urgency
              </button>

              {isDirty ? (
                <span className="text-xs font-mono text-amber-600 dark:text-amber-300 animate-pulse">
                  Inputs edited — click Predict urgency to recalculate
                </span>
              ) : (
                <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                  Evaluated by fitted {modelLabel} · Run #{predictionCount}
                </span>
              )}
            </div>
          </form>

          {/* RIGHT: Single Result Card (Matching Conformal Patient Card Aesthetic) */}
          <div
            data-testid="simulator-result-card"
            className={`lg:col-span-5 glass-panel-strong rounded-3xl p-6 sm:p-7 space-y-6 border transition-all ${
              isDirty
                ? 'border-amber-400/50 opacity-85'
                : prediction.finalAction === 'refer'
                  ? 'border-cyan-400/50'
                  : 'border-slate-300/60 dark:border-slate-700/80'
            }`}
          >
            {/* Card Header */}
            <div className="flex items-start justify-between gap-2 border-b border-slate-200/70 dark:border-slate-800 pb-4">
              <div>
                <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Live Inference Result
                </div>
                <div className="text-xs font-mono text-cyan-700 dark:text-cyan-300 mt-1">
                  {sourceTag}
                </div>
              </div>
              <span className="px-2 py-0.5 rounded-md text-[10px] font-mono bg-violet-500/12 text-violet-700 dark:text-violet-300 border border-violet-500/30 whitespace-nowrap shrink-0">
                Synthetic demo
              </span>
            </div>

            {/* 1. Model's First Choice */}
            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  1 · Model&apos;s First Choice
                </div>
                <div className="mt-1.5 flex items-center gap-2.5">
                  <span
                    data-testid="sim-first-choice"
                    className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-lg text-sm font-mono font-bold border ${firstChoiceMeta.bg} ${firstChoiceMeta.text} ${firstChoiceMeta.border}`}
                  >
                    {firstChoiceMeta.name}
                  </span>
                  <span className="text-xs font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                    ({(prediction.calibratedProbs[prediction.firstChoice] * 100).toFixed(1)}% top prob)
                  </span>
                </div>
              </div>

              {prediction.painMissing && (
                <span className="px-2 py-1 rounded-lg text-[10px] font-mono bg-rose-500/10 text-rose-600 dark:text-rose-300 border border-rose-500/30">
                  Pain: MNAR (≠0)
                </span>
              )}
            </div>

            {/* 2. Probability Bars */}
            <div className="space-y-2.5">
              <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                2 · Calibrated Probabilities
              </div>
              <div className="space-y-2.5">
                {CLASS_META.map((cm) => {
                  const p = prediction.calibratedProbs[cm.idx];
                  const inSet = prediction.predSet[cm.idx];
                  return (
                    <div key={cm.chipLabel} className="space-y-1">
                      <div className="flex items-center justify-between text-xs font-mono">
                        <span
                          className={
                            inSet
                              ? 'font-semibold text-slate-900 dark:text-slate-100'
                              : 'text-slate-400 dark:text-slate-500'
                          }
                        >
                          {cm.name}
                        </span>
                        <span
                          data-testid={`sim-prob-${cm.chipLabel}`}
                          className="tabular-nums font-semibold text-slate-700 dark:text-slate-200"
                        >
                          {(p * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-200/80 dark:bg-slate-800 overflow-hidden">
                        <motion.div
                          className={`h-full rounded-full ${cm.bar} ${inSet ? 'opacity-100' : 'opacity-30'}`}
                          initial={false}
                          animate={{ width: `${Math.max(1.5, p * 100)}%` }}
                          transition={{ type: 'spring', stiffness: 160, damping: 24 }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* 3. Conformal Prediction Set */}
            <div className="space-y-2 pt-3 border-t border-slate-200/70 dark:border-slate-800">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  3 · Prediction Set ({settings.conformalMode === 'mondrian' ? 'Mondrian' : 'Standard'})
                </span>
                <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                  {prediction.effectiveGroup ? `${prediction.effectiveGroup.replace('_', ' ')} · ` : ''}
                  q̂ = {Number.isFinite(prediction.qHat) ? prediction.qHat.toFixed(3) : '∞'} (n_cal={prediction.nCalUsed})
                </span>
              </div>

              <div
                data-testid="sim-prediction-set"
                className="flex items-center gap-1.5 flex-wrap min-h-[34px]"
              >
                <span className="font-mono text-sm text-slate-500">{'{'}</span>
                <AnimatePresence mode="popLayout">
                  {includedClasses.length > 0 ? (
                    includedClasses.map((cm) => (
                      <motion.span
                        key={cm.chipLabel}
                        layout
                        initial={{ opacity: 0, scale: 0.75 }}
                        animate={{ opacity: 1, scale: 1 }}
                        exit={{ opacity: 0, scale: 0.75 }}
                        transition={{ type: 'spring', stiffness: 220, damping: 20 }}
                        className={`px-2.5 py-1 rounded-lg text-xs font-mono font-semibold border ${cm.bg} ${cm.text} ${cm.border}`}
                      >
                        {cm.chipLabel}
                      </motion.span>
                    ))
                  ) : (
                    <motion.span
                      key="empty"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      className="px-2.5 py-1 rounded-lg text-xs font-mono font-semibold bg-amber-500/15 text-amber-600 dark:text-amber-300 border border-amber-500/40"
                    >
                      ∅ empty
                    </motion.span>
                  )}
                </AnimatePresence>
                <span className="font-mono text-sm text-slate-500">{'}'}</span>
                <span className="ml-auto text-[11px] font-mono text-slate-500">
                  |C| = {prediction.setSize}
                </span>
              </div>
            </div>

            {/* 4. Final Action + One Short Reason */}
            <div className="space-y-2 pt-3 border-t border-slate-200/70 dark:border-slate-800">
              <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                4 · Final Action (<span className="normal-case">k</span> = {settings.setSizeK})
              </div>

              {prediction.finalAction === 'refer' ? (
                <div
                  data-testid="sim-final-action"
                  className="rounded-2xl p-4 bg-cyan-500/12 border border-cyan-400/45 space-y-1.5"
                >
                  <div className="flex items-center gap-2 text-sm font-bold text-cyan-700 dark:text-cyan-200">
                    <Stethoscope className="w-4 h-4 shrink-0" />
                    Refer to clinician
                  </div>
                  <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                    {prediction.reason}
                  </p>
                </div>
              ) : (
                <div
                  data-testid="sim-final-action"
                  className={`rounded-2xl p-4 border space-y-1.5 ${autoMeta!.bg} ${autoMeta!.border}`}
                >
                  <div className={`flex items-center gap-2 text-sm font-bold ${autoMeta!.text}`}>
                    <CheckCircle2 className="w-4 h-4 shrink-0" />
                    Auto-triage: {autoMeta!.name} urgency
                  </div>
                  <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                    {prediction.reason}
                  </p>
                </div>
              )}
            </div>

            {/* Audit Separation Footer */}
            <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 pt-1">
              Synthetic research demo · Custom cases never alter cohort audit statistics.
            </div>
          </div>
        </div>
      </motion.div>
    </section>
  );
};
