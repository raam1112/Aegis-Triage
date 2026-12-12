import React, { useState } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { Cpu, Gauge, Layers, ShieldCheck } from 'lucide-react';
import { TriageDashboardData } from '../lib/ml/pipeline';

interface PipelineStepSpec {
  id: string;
  index: string;
  title: string;
  splitLabel: string;
  shortDesc: string;
  plainEnglish: string;
  formulaTitle: string;
  formula: string;
  pitfall: string;
  icon: React.ComponentType<{ className?: string }>;
}

const STEPS: readonly PipelineStepSpec[] = [
  {
    id: 'classifier',
    index: '01',
    title: 'Classifier',
    splitLabel: 'Train · 50% (10,000)',
    shortDesc: 'Vitals → raw class logits',
    plainEnglish:
      'Predicts 3 urgency tiers (low, medium, high) using only physiological measurements and arrival mode. Protected attributes (age_band, sex) are strictly excluded by code assertion. Tree ensembles rank patients well but produce overly sharp, overconfident probabilities.',
    formulaTitle: 'Multiclass Logit Scoring (No Protected Features)',
    formula: 'z(x) = f_θ(HR, SBP, RR, SpO₂, Temp, Pain, Arrival)  ∈  ℝ³',
    pitfall: 'High accuracy does not mean the predicted probabilities match real-world event frequencies.',
    icon: Cpu,
  },
  {
    id: 'calibration',
    index: '02',
    title: 'Calibration',
    splitLabel: 'Validation · 15% (3,000)',
    shortDesc: 'Raw logits → honest probabilities',
    plainEnglish:
      'Fits a post-hoc temperature scalar T (or one-vs-rest isotonic regression) strictly on the untouched validation split by minimizing negative log-likelihood. Dividing sharp logits by T > 1 softens overconfidence without changing top-1 class rankings.',
    formulaTitle: 'Temperature Scaling (Val NLL Minimization)',
    formula: 'p̂_T(y = c | x) = exp(z_c(x) / T*) / Σ_j exp(z_j(x) / T*)',
    pitfall: 'Never calibrate on training or test data—calibration must use a dedicated held-out split.',
    icon: Gauge,
  },
  {
    id: 'conformal',
    index: '03',
    title: 'Conformal',
    splitLabel: 'Conformal Cal · 15% (3,000)',
    shortDesc: 'Probabilities → prediction sets',
    plainEnglish:
      'Computes nonconformity scores s_i = 1 − p̂(y_i | x_i) on a separate calibration split and picks the exact finite-sample quantile q̂. At test time, every class with score ≤ q̂ enters the prediction set C(x)—small sets when confident, multi-label sets when uncertain.',
    formulaTitle: 'Exact Finite-Sample Split Conformal Quantile',
    formula: 'k = ⌈(n_cal + 1)(1 − α)⌉ ,   q̂ = s_(k) ,   C(x) = { c : 1 − p̂(c | x) ≤ q̂ }',
    pitfall: 'Standard pooled conformal only guarantees marginal coverage; Mondrian stratifies q̂_g by subgroup.',
    icon: Layers,
  },
  {
    id: 'abstention',
    index: '04',
    title: 'Abstention',
    splitLabel: 'Test Audit · 20% (4,000)',
    shortDesc: 'Ambiguous sets → clinician review',
    plainEnglish:
      'Turns uncertainty sets into clinical action: when |C(x)| > k (e.g., more than one plausible urgency tier) or empty, the system abstains and refers the encounter to a triage nurse. Operating thresholds balance referral workload against the asymmetric cost of missed high-acuity cases.',
    formulaTitle: 'Expected Clinical Cost Policy',
    formula: 'Abstain iff |C(x)| > k   ;   E[Cost] = C_ref · P(Refer) + C_miss · P(High → Low Auto)',
    pitfall: 'Never tune referral rate alone without auditing catastrophic high-to-low auto-misses.',
    icon: ShieldCheck,
  },
];

export const PipelineSection: React.FC<{ data: TriageDashboardData }> = ({ data }) => {
  const [selectedIdx, setSelectedIdx] = useState<number>(2);
  const active = STEPS[selectedIdx];

  return (
    <section
      id="pipeline"
      className="min-h-screen flex items-center py-24 px-4 sm:px-6 lg:px-8 no-print"
    >
      <motion.div
        initial={{ opacity: 0, y: 28 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.2 }}
        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
        className="max-w-7xl mx-auto w-full space-y-10"
      >
        <div className="max-w-2xl">
          <p className="text-xs font-mono uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-400">
            03 · Four-Layer Safety Architecture
          </p>
          <h2 className="text-3xl sm:text-4xl font-bold tracking-tight mt-2">
            Strict Split Isolation From Vitals to Referral
          </h2>
          <p className="text-sm sm:text-base text-slate-600 dark:text-slate-400 mt-2">
            Each layer uses its own non-overlapping cohort slice ({data.splitCounts.train.toLocaleString()} /{' '}
            {data.splitCounts.val.toLocaleString()} / {data.splitCounts.cal.toLocaleString()} /{' '}
            {data.splitCounts.test.toLocaleString()}). Click any layer to inspect the math and clinical rationale.
          </p>
        </div>

        {/* Horizontal Stepper (Vertical on Mobile) with Glowing Data Packet */}
        <div className="relative">
          {/* Desktop horizontal glowing track */}
          <div
            className="hidden lg:block absolute top-11 left-[12%] right-[12%] h-[2px] bg-slate-300/60 dark:bg-slate-800 overflow-hidden"
            aria-hidden="true"
          >
            <motion.div
              className="w-24 h-full bg-gradient-to-r from-transparent via-cyan-400 to-violet-500 shadow-[0_0_16px_rgba(34,211,238,0.9)]"
              animate={{ x: ['-15%', '480%'] }}
              transition={{ duration: 3.4, repeat: Infinity, ease: 'linear' }}
            />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-4 gap-4 relative z-10">
            {STEPS.map((step, idx) => {
              const Icon = step.icon;
              const isSelected = idx === selectedIdx;
              return (
                <motion.button
                  key={step.id}
                  type="button"
                  onClick={() => setSelectedIdx(idx)}
                  whileHover={{ y: -3 }}
                  transition={{ type: 'spring', stiffness: 200, damping: 20 }}
                  className={`text-left rounded-2xl p-5 min-h-[120px] transition-all border relative ${
                    isSelected
                      ? 'glass-panel-strong border-cyan-400/70 shadow-lg shadow-cyan-500/15'
                      : 'glass-panel hover:border-cyan-400/40'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <div
                      className={`w-11 h-11 rounded-xl flex items-center justify-center transition-colors ${
                        isSelected
                          ? 'bg-gradient-to-br from-cyan-400 to-violet-500 text-slate-950'
                          : 'bg-slate-200/70 dark:bg-slate-800/80 text-slate-700 dark:text-slate-300'
                      }`}
                    >
                      <Icon className="w-5 h-5" />
                    </div>
                    <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                      LAYER {step.index}
                    </span>
                  </div>

                  <h3 className="text-lg font-semibold mt-4">{step.title}</h3>
                  <p className="text-xs text-slate-600 dark:text-slate-400 mt-1">{step.shortDesc}</p>
                  <div className="mt-3 pt-2.5 border-t border-slate-200/70 dark:border-slate-800 text-[11px] font-mono text-cyan-600 dark:text-cyan-300">
                    {step.splitLabel}
                  </div>
                </motion.button>
              );
            })}
          </div>
        </div>

        {/* Expandable Detail Drawer */}
        <AnimatePresence mode="wait">
          <motion.div
            key={active.id}
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            transition={{ type: 'spring', stiffness: 140, damping: 22 }}
            className="glass-panel-strong rounded-3xl p-6 sm:p-8 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center"
          >
            <div className="lg:col-span-7 space-y-3">
              <div className="flex items-center gap-2.5 text-xs font-mono text-cyan-600 dark:text-cyan-300">
                <span>LAYER {active.index}</span>
                <span className="opacity-40">·</span>
                <span>{active.splitLabel}</span>
              </div>
              <h3 className="text-2xl font-bold">{active.title}: How It Works</h3>
              <p className="text-sm sm:text-base text-slate-700 dark:text-slate-300 leading-relaxed">
                {active.plainEnglish}
              </p>
              <div className="text-xs text-amber-700 dark:text-amber-300 bg-amber-500/10 border border-amber-500/25 rounded-xl px-3.5 py-2.5">
                <strong>Common pitfall:</strong> {active.pitfall}
              </div>
            </div>

            <div className="lg:col-span-5 rounded-2xl bg-slate-950/90 dark:bg-black/60 border border-slate-700/60 p-5 text-slate-100 space-y-3">
              <div className="text-[11px] font-mono uppercase tracking-wider text-cyan-300">
                {active.formulaTitle}
              </div>
              <div className="font-mono text-sm sm:text-base leading-relaxed text-white break-words bg-white/5 rounded-xl p-4 border border-white/10">
                {active.formula}
              </div>
              <div className="text-[11px] font-mono text-slate-400">
                Seed 42 · Zero train/val/cal/test overlap verified
              </div>
            </div>
          </motion.div>
        </AnimatePresence>
      </motion.div>
    </section>
  );
};
