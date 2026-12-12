import React, { useMemo, useState } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { ChevronDown, FlaskConical, Info, RotateCw } from 'lucide-react';
import { TriageDashboardData, SamplePatientCard } from '../lib/ml/pipeline';
import { buildScoreHistogram, evaluateConformalStudio } from '../lib/ml/clientEval';
import { ActivePipelineSettings } from '../lib/ml/inference';
import { PredSet } from '../lib/ml/conformal';
import { ProbVec } from '../lib/ml/metrics';
import { useElementSize } from '../hooks/useElementSize';
import { AnimatedNumber } from './AnimatedNumber';

interface ConformalStudioSectionProps {
  data: TriageDashboardData;
  alpha: number;
  onChangeAlpha: (next: number) => void;
  settings: ActivePipelineSettings;
  onLoadInSimulator: (patient: SamplePatientCard) => void;
}

const CLASS_META = [
  { idx: 0 as const, label: 'low', bg: 'bg-emerald-500/15', text: 'text-emerald-600 dark:text-emerald-300', border: 'border-emerald-500/40', bar: 'bg-emerald-500' },
  { idx: 1 as const, label: 'medium', bg: 'bg-amber-500/15', text: 'text-amber-700 dark:text-amber-300', border: 'border-amber-500/40', bar: 'bg-amber-500' },
  { idx: 2 as const, label: 'high', bg: 'bg-rose-500/15', text: 'text-rose-600 dark:text-rose-300', border: 'border-rose-500/40', bar: 'bg-rose-500' },
];

const ARRIVAL_LABELS: Record<string, string> = {
  walk_in: 'Walk-in',
  ambulance: 'Ambulance',
  transfer: 'Transfer',
};

const PatientFlipCard: React.FC<{
  patient: SamplePatientCard;
  probs: ProbVec;
  predSet: PredSet;
  onLoadInSimulator: (patient: SamplePatientCard) => void;
}> = ({ patient, probs, predSet, onLoadInSimulator }) => {
  const [flipped, setFlipped] = useState(false);
  const included = CLASS_META.filter((c) => predSet[c.idx]);
  const covered = predSet[patient.acuity];
  const trueMeta = CLASS_META[patient.acuity];

  return (
    <div className="perspective-1000 h-[258px]" data-testid={`conformal-card-${patient.id}`}>
      <motion.div
        animate={{ rotateY: flipped ? 180 : 0 }}
        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
        className="relative w-full h-full preserve-3d"
      >
        {/* FRONT: Probability Bars + Animated Prediction Set Chips */}
        <div className="absolute inset-0 backface-hidden glass-panel rounded-2xl p-4 flex flex-col justify-between hover:border-cyan-400/50 transition-colors">
          <div className="flex items-center justify-between gap-2">
            <div>
              <span className="font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
                {patient.id}
              </span>
              <span className="ml-2 text-[10px] font-mono text-slate-500 dark:text-slate-400">
                {patient.subgroup.replace('_', ' ')}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setFlipped(true)}
              aria-label={`Flip patient ${patient.id} card to inspect vitals`}
              className="w-7 h-7 rounded-lg flex items-center justify-center text-slate-400 hover:text-cyan-400 hover:bg-cyan-500/10 transition-colors shrink-0"
              title="Flip for vitals"
            >
              <RotateCw className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* 3 Urgency Probability Bars */}
          <div className="space-y-2 my-1.5">
            {CLASS_META.map((cm) => {
              const p = probs[cm.idx];
              const inSet = predSet[cm.idx];
              return (
                <div key={cm.label} className="space-y-0.5">
                  <div className="flex justify-between text-[10px] font-mono">
                    <span className={inSet ? 'font-semibold text-slate-900 dark:text-slate-100' : 'text-slate-400'}>
                      {cm.label}
                    </span>
                    <span className="tabular-nums text-slate-500 dark:text-slate-400">
                      {(p * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-200/70 dark:bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-opacity ${cm.bar} ${inSet ? 'opacity-100' : 'opacity-30'}`}
                      style={{ width: `${Math.max(2, p * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Animated Prediction Set Chips + Try in Simulator */}
          <div className="pt-2 border-t border-slate-200/70 dark:border-slate-800 space-y-2">
            <div className="flex items-center justify-between gap-1 flex-wrap min-h-[24px]">
              <div className="flex items-center gap-1 flex-wrap">
                <span className="text-[11px] font-mono text-slate-500">{'{'}</span>
                <AnimatePresence mode="popLayout">
                  {included.length > 0 ? (
                    included.map((cm) => (
                      <motion.span
                        key={cm.label}
                        layout
                        initial={{ opacity: 0, scale: 0.7 }}
                        animate={{ opacity: 1, scale: 1 }}
                        exit={{ opacity: 0, scale: 0.7 }}
                        transition={{ type: 'spring', stiffness: 220, damping: 20 }}
                        className={`px-1.5 py-0.5 rounded-md text-[10px] font-mono font-semibold border ${cm.bg} ${cm.text} ${cm.border}`}
                      >
                        {cm.label}
                      </motion.span>
                    ))
                  ) : (
                    <motion.span
                      key="empty"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      className="text-[10px] font-mono text-amber-500 font-semibold"
                    >
                      ∅ refer
                    </motion.span>
                  )}
                </AnimatePresence>
                <span className="text-[11px] font-mono text-slate-500">{'}'}</span>
              </div>
              <span
                className={`text-[10px] font-mono font-semibold ${
                  covered ? 'text-emerald-500' : 'text-rose-500'
                }`}
              >
                {covered ? '✓ hit' : '✕ miss'}
              </span>
            </div>

            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setFlipped(true)}
                className="text-[10px] font-mono text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 transition-colors"
              >
                Vitals ↻
              </button>
              <button
                type="button"
                onClick={() => onLoadInSimulator(patient)}
                aria-label={`Load patient ${patient.id} in simulator`}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[10px] font-mono font-semibold bg-cyan-500/10 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500/20 transition-colors"
              >
                <FlaskConical className="w-3 h-3" />
                Try in simulator
              </button>
            </div>
          </div>
        </div>

        {/* BACK: Bedside Vitals & True Acuity */}
        <div className="absolute inset-0 backface-hidden rotate-y-180 glass-panel-strong rounded-2xl p-4 flex flex-col justify-between border-cyan-400/40">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-mono font-semibold text-cyan-600 dark:text-cyan-300">
              BEDSIDE VITALS
            </span>
            <div className="flex items-center gap-1.5">
              <span className={`px-2 py-0.5 rounded-md text-[10px] font-mono font-semibold border ${trueMeta.bg} ${trueMeta.text} ${trueMeta.border}`}>
                True: {trueMeta.label}
              </span>
              <button
                type="button"
                onClick={() => setFlipped(false)}
                aria-label={`Flip patient ${patient.id} card back to probabilities`}
                className="w-6 h-6 rounded-md flex items-center justify-center text-slate-400 hover:text-cyan-400 hover:bg-cyan-500/10 transition-colors"
              >
                <RotateCw className="w-3 h-3" />
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] font-mono">
            <div className="flex justify-between">
              <span className="text-slate-500">HR</span>
              <span>{patient.heartRate}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">SBP</span>
              <span>{patient.systolicBp}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">RR</span>
              <span>{patient.respRate ?? 'NaN'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">SpO₂</span>
              <span>{patient.spo2 !== null ? `${patient.spo2}%` : 'NaN'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Temp</span>
              <span>{patient.temperature !== null ? `${patient.temperature}°` : 'NaN'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Pain</span>
              <span className={patient.painScore === null ? 'text-rose-500 font-semibold' : ''}>
                {patient.painScore ?? 'MNAR'}
              </span>
            </div>
            <div className="col-span-2 flex justify-between pt-0.5">
              <span className="text-slate-500">Arrival</span>
              <span>{ARRIVAL_LABELS[patient.arrivalMode] ?? patient.arrivalMode}</span>
            </div>
          </div>

          <div className="border-t border-slate-200/70 dark:border-slate-800 pt-2 flex items-center justify-between gap-2">
            <p className="text-[10px] text-slate-600 dark:text-slate-300 leading-snug line-clamp-2">
              {patient.clinicalNote}
            </p>
            <button
              type="button"
              onClick={() => onLoadInSimulator(patient)}
              className="shrink-0 px-2 py-1 rounded-md text-[10px] font-mono font-semibold bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/35 hover:bg-cyan-500/25 transition-colors"
            >
              Try →
            </button>
          </div>
        </div>
      </motion.div>
    </div>
  );
};

export const ConformalStudioSection: React.FC<ConformalStudioSectionProps> = ({
  data,
  alpha,
  onChangeAlpha,
  settings,
  onLoadInSimulator,
}) => {
  const [noteOpen, setNoteOpen] = useState(false);
  const { ref: histRef, width: containerW } = useElementSize<HTMLDivElement>(760);

  const stats = useMemo(
    () =>
      evaluateConformalStudio(data, alpha, {
        classifierModel: settings.classifierModel,
        calibrationMethod: settings.calibrationMethod,
        temperatureT: settings.temperatureT,
        conformalMode: settings.conformalMode,
      }),
    [data, alpha, settings.classifierModel, settings.calibrationMethod, settings.temperatureT, settings.conformalMode],
  );
  const histBins = useMemo(() => buildScoreHistogram(stats.calScoresSorted, 28), [stats.calScoresSorted]);

  const svgW = Math.max(300, Math.min(820, containerW));
  const svgH = 220;
  const pad = { top: 24, right: 20, bottom: 38, left: 46 };
  const plotW = svgW - pad.left - pad.right;
  const plotH = svgH - pad.top - pad.bottom;

  const maxCount = Math.max(1, ...histBins.map((b) => b.count));
  const xPos = (v: number) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const yPos = (c: number) => pad.top + plotH - (c / maxCount) * plotH;
  const qClamped = Math.min(1, Math.max(0, stats.qHat));
  const qX = xPos(qClamped);
  const barW = plotW / histBins.length - 2;

  return (
    <section
      id="conformal"
      className="min-h-screen flex items-center py-24 px-4 sm:px-6 lg:px-8 no-print"
    >
      <motion.div
        initial={{ opacity: 0, y: 28 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.12 }}
        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
        className="max-w-7xl mx-auto w-full space-y-8"
      >
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="max-w-2xl">
            <p className="text-xs font-mono uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-400">
              05 · Conformal Studio
            </p>
            <h2 className="text-3xl sm:text-4xl font-bold tracking-tight mt-2">
              From Probabilities to Finite-Sample Prediction Sets
            </h2>
            <p className="text-sm sm:text-base text-slate-600 dark:text-slate-400 mt-2">
              Drag miscoverage <span className="font-mono">α</span> to slide the exact calibration quantile{' '}
              <span className="font-mono">q̂ = s_(⌈(n+1)(1−α)⌉)</span> across 3,000 held-out calibration scores and watch
              12 real patient sets expand or tighten instantly.
            </p>
          </div>

          {/* Alpha Slider + Live Meters */}
          <div className="glass-panel rounded-2xl p-4 sm:p-5 w-full lg:w-[420px] space-y-3">
            <div className="flex items-center justify-between">
              <label htmlFor="alpha-studio-slider" className="text-xs font-mono uppercase text-slate-500 dark:text-slate-400">
                Miscoverage <span className="normal-case">α</span> · Target {((1 - alpha) * 100).toFixed(0)}%
              </label>
              <span className="font-mono text-lg font-bold text-cyan-600 dark:text-cyan-300 tabular-nums">
                α = {alpha.toFixed(2)}
              </span>
            </div>
            <input
              id="alpha-studio-slider"
              type="range"
              min={0.01}
              max={0.3}
              step={0.01}
              value={alpha}
              onChange={(e) => onChangeAlpha(Number(e.target.value))}
              aria-label="Conformal miscoverage level alpha"
              className="w-full studio-slider"
            />
            <div className="flex items-center justify-between gap-1.5">
              {[0.05, 0.1, 0.15, 0.25].map((a) => (
                <button
                  key={a}
                  type="button"
                  onClick={() => onChangeAlpha(a)}
                  className={`flex-1 min-h-[34px] rounded-lg text-xs font-mono border transition-colors ${
                    Math.abs(alpha - a) < 0.004
                      ? 'bg-gradient-to-r from-cyan-400 to-violet-400 text-slate-950 font-semibold border-transparent'
                      : 'border-slate-300/60 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:border-cyan-400/50'
                  }`}
                >
                  {a.toFixed(2)}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Histogram + Live Meters Row */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          <div className="lg:col-span-8 glass-panel rounded-3xl p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <h3 className="text-sm sm:text-base font-semibold">
                Calibration Nonconformity Scores <span className="font-mono text-xs text-slate-500">s = 1 − p(y_true)</span>
              </h3>
              <span className="font-mono text-xs text-cyan-600 dark:text-cyan-300">
                q̂ = {stats.qHat.toFixed(4)} (n_cal = {data.splitCounts.cal.toLocaleString()})
              </span>
            </div>

            <div ref={histRef} className="w-full">
              <svg
                width={svgW}
                height={svgH}
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="w-full h-auto select-none"
                role="img"
                aria-label="Histogram of calibration nonconformity scores with quantile threshold line"
              >
                {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                  <g key={t}>
                    <line
                      x1={xPos(t)}
                      x2={xPos(t)}
                      y1={pad.top}
                      y2={pad.top + plotH}
                      stroke="var(--grid-line)"
                      strokeWidth={1}
                    />
                    <text
                      x={xPos(t)}
                      y={pad.top + plotH + 18}
                      textAnchor="middle"
                      fontSize={10.5}
                      className="fill-slate-500 font-mono"
                    >
                      {t.toFixed(2)}
                    </text>
                  </g>
                ))}

                {histBins.map((b, idx) => {
                  const bx = xPos(b.left) + 1;
                  const by = yPos(b.count);
                  const bh = Math.max(1, pad.top + plotH - by);
                  const included = b.center <= qClamped;
                  return (
                    <rect
                      key={idx}
                      x={bx}
                      y={by}
                      width={Math.max(2, barW)}
                      height={bh}
                      rx={2}
                      fill={included ? 'rgba(34, 211, 238, 0.62)' : 'rgba(244, 63, 94, 0.45)'}
                    />
                  );
                })}

                {/* Animated Quantile Threshold Line */}
                <motion.g
                  animate={{ x: qX }}
                  transition={{ type: 'spring', stiffness: 140, damping: 22 }}
                >
                  <line
                    x1={0}
                    x2={0}
                    y1={pad.top - 6}
                    y2={pad.top + plotH}
                    stroke="#a78bfa"
                    strokeWidth={2.5}
                    strokeDasharray="4 3"
                  />
                  <rect x={-34} y={pad.top - 22} width={68} height={18} rx={5} fill="#8b5cf6" />
                  <text x={0} y={pad.top - 10} textAnchor="middle" fontSize={10} fill="#ffffff" className="font-mono font-semibold">
                    q̂={qClamped.toFixed(2)}
                  </text>
                </motion.g>

                <line
                  x1={pad.left}
                  x2={svgW - pad.right}
                  y1={pad.top + plotH}
                  y2={pad.top + plotH}
                  stroke="#64748b"
                  strokeWidth={1}
                />
              </svg>
            </div>
          </div>

          {/* Live Coverage & Average Set Size Meters */}
          <div className="lg:col-span-4 grid grid-cols-2 lg:grid-cols-1 gap-4">
            <div className="glass-panel rounded-3xl p-5 flex flex-col justify-between">
              <div className="text-xs font-mono uppercase text-slate-500 dark:text-slate-400">
                Empirical Marginal Coverage
              </div>
              <div className="text-3xl sm:text-4xl font-bold text-emerald-500 dark:text-emerald-400 mt-2">
                <AnimatedNumber value={stats.coverage * 100} decimals={1} suffix="%" />
              </div>
              <div className="mt-3 h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <motion.div
                  className="h-full bg-gradient-to-r from-emerald-400 to-cyan-400"
                  animate={{ width: `${Math.min(100, stats.coverage * 100)}%` }}
                  transition={{ type: 'spring', stiffness: 120, damping: 20 }}
                />
              </div>
              <div className="text-[11px] font-mono text-slate-500 mt-2">
                Target {((1 - alpha) * 100).toFixed(0)}% · 95% CI [{(stats.ciLower * 100).toFixed(1)}%,{' '}
                {(stats.ciUpper * 100).toFixed(1)}%]
              </div>
            </div>

            <div className="glass-panel rounded-3xl p-5 flex flex-col justify-between">
              <div className="text-xs font-mono uppercase text-slate-500 dark:text-slate-400">
                Average Prediction Set Size
              </div>
              <div className="text-3xl sm:text-4xl font-bold text-violet-600 dark:text-violet-300 mt-2">
                <AnimatedNumber value={stats.avgSetSize} decimals={2} />
                <span className="text-sm font-mono font-normal text-slate-500 ml-1">/ 3 classes</span>
              </div>
              <div className="mt-3 h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <motion.div
                  className="h-full bg-gradient-to-r from-cyan-400 to-violet-500"
                  animate={{ width: `${Math.min(100, (stats.avgSetSize / 3) * 100)}%` }}
                  transition={{ type: 'spring', stiffness: 120, damping: 20 }}
                />
              </div>
              <div className="text-[11px] font-mono text-slate-500 mt-2">
                Singletons {(stats.singletonRate * 100).toFixed(1)}% · Empty {(stats.emptyRate * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>

        {/* 12 Sample Patient Flip Cards Gallery */}
        <div>
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-base font-semibold">
              12 Held-Out Test Patients <span className="text-xs font-normal text-slate-500">(click any card to flip for vitals)</span>
            </h3>
            <span className="text-xs font-mono text-slate-500">synthetic test cohort</span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3.5">
            {data.samplePatients.map((patient, idx) => (
              <PatientFlipCard
                key={patient.id}
                patient={patient}
                probs={stats.sampleProbs[idx]}
                predSet={stats.sampleSets[idx]}
                onLoadInSimulator={onLoadInSimulator}
              />
            ))}
          </div>
        </div>

        {/* Expandable Note: What the Guarantee Does NOT Promise */}
        <div className="glass-panel rounded-2xl overflow-hidden border-amber-500/30">
          <button
            type="button"
            onClick={() => setNoteOpen((o) => !o)}
            aria-expanded={noteOpen}
            className="w-full px-5 py-4 min-h-[52px] flex items-center justify-between gap-3 text-left hover:bg-amber-500/5 transition-colors"
          >
            <span className="inline-flex items-center gap-2.5 text-sm font-semibold text-amber-700 dark:text-amber-300">
              <Info className="w-4 h-4 shrink-0" />
              What the conformal guarantee does NOT promise
            </span>
            <ChevronDown
              className={`w-4 h-4 text-amber-500 transition-transform duration-300 ${noteOpen ? 'rotate-180' : ''}`}
            />
          </button>
          <AnimatePresence>
            {noteOpen && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.3 }}
                className="overflow-hidden"
              >
                <div className="px-5 pb-5 pt-1 text-sm text-slate-700 dark:text-slate-300 space-y-2 border-t border-slate-200/70 dark:border-slate-800 leading-relaxed">
                  <p>
                    <strong>1. Not an individual patient promise:</strong> 90% marginal coverage is a long-run average
                    over future exchangeable patients—it does <em>not</em> mean a specific patient standing at the triage
                    desk has a 90% personal probability of being covered.
                  </p>
                  <p>
                    <strong>2. Not subgroup-conditional by default:</strong> Pooled split conformal can hit 90.2%
                    overall while silently failing at 55% inside a small atypical subgroup—which is why the next section
                    audits conditional coverage and applies Mondrian mitigation.
                  </p>
                  <p>
                    <strong>3. Fails if exchangeability breaks:</strong> Hospital transfer, seasonal respiratory surges,
                    or changed EHR charting protocols invalidate the calibration quantile until recalibrated.
                  </p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </motion.div>
    </section>
  );
};
