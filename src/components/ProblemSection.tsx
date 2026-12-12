import React, { useState } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { AlertTriangle, Eye, EyeOff, ShieldAlert } from 'lucide-react';
import { TriageDashboardData } from '../lib/ml/pipeline';
import { AnimatedNumber } from './AnimatedNumber';

interface ProblemSectionProps {
  data: TriageDashboardData;
}

const AGE_ROWS = ['18-39', '40-64', '65+'] as const;
const SEX_COLS = ['female', 'male'] as const;

export const ProblemSection: React.FC<ProblemSectionProps> = ({ data }) => {
  const [revealed, setRevealed] = useState(false);

  const accPct = data.headline.accuracy * 100;
  const margCovPct = data.headline.marginalCoverage90 * 100;
  const radius = 84;
  const circumference = 2 * Math.PI * radius;
  const strokeOffset = circumference * (1 - data.headline.accuracy);

  const cellMap = new Map(data.problemCells.map((c) => [c.subgroup, c]));
  const failingCell = cellMap.get('65+_female')!;

  return (
    <section
      id="problem"
      className="min-h-screen flex items-center py-24 px-4 sm:px-6 lg:px-8 no-print"
    >
      <motion.div
        initial={{ opacity: 0, y: 28 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.2 }}
        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
        className="max-w-7xl mx-auto w-full space-y-10"
      >
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div>
            <p className="text-xs font-mono uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-400">
              02 · The Problem
            </p>
            <h2 className="text-3xl sm:text-4xl font-bold tracking-tight mt-2">
              Looks Fine on Average.{' '}
              <span className="text-rose-500">Dangerous in the Tail.</span>
            </h2>
          </div>

          <button
            type="button"
            onClick={() => setRevealed((r) => !r)}
            aria-pressed={revealed}
            className={`inline-flex items-center justify-center gap-2.5 px-5 py-3 min-h-[48px] rounded-xl font-semibold text-sm transition-all hover:-translate-y-0.5 ${
              revealed
                ? 'bg-rose-500 text-white shadow-lg shadow-rose-500/30'
                : 'bg-gradient-to-r from-cyan-400 to-violet-400 text-slate-950 shadow-lg shadow-cyan-500/25'
            }`}
          >
            {revealed ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
            {revealed ? 'Hide subgroup breakdown' : 'Reveal hidden failure'}
          </button>
        </div>

        {/* Split-Screen Comparison */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          {/* LEFT: "Looks Fine" Overall Gauge */}
          <div className="lg:col-span-5 glass-panel rounded-3xl p-6 sm:p-8 flex flex-col justify-between">
            <div>
              <div className="inline-flex items-center gap-2 text-xs font-mono text-emerald-600 dark:text-emerald-400">
                <span className="w-2 h-2 rounded-full bg-emerald-400" />
                POOLED DASHBOARD VIEW
              </div>
              <h3 className="text-xl font-semibold mt-2">What a standard model card reports</h3>
              <p className="text-sm text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
                Aggregated across all 4,000 held-out test patients, discrimination and marginal 90% coverage pass
                typical clinical software gates.
              </p>
            </div>

            {/* Radial Gauge */}
            <div className="my-8 flex flex-col items-center justify-center">
              <div className="relative w-52 h-52 flex items-center justify-center">
                <svg viewBox="0 0 200 200" className="w-full h-full -rotate-90" role="img" aria-label={`Overall test accuracy ${accPct.toFixed(1)} percent`}>
                  <defs>
                    <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                      <stop offset="0%" stopColor="#10b981" />
                      <stop offset="50%" stopColor="#22d3ee" />
                      <stop offset="100%" stopColor="#8b5cf6" />
                    </linearGradient>
                  </defs>
                  <circle
                    cx="100"
                    cy="100"
                    r={radius}
                    fill="none"
                    stroke="currentColor"
                    className="text-slate-200 dark:text-slate-800"
                    strokeWidth="14"
                  />
                  <motion.circle
                    cx="100"
                    cy="100"
                    r={radius}
                    fill="none"
                    stroke="url(#gaugeGrad)"
                    strokeWidth="14"
                    strokeLinecap="round"
                    strokeDasharray={circumference}
                    initial={{ strokeDashoffset: circumference }}
                    whileInView={{ strokeDashoffset: strokeOffset }}
                    viewport={{ once: true }}
                    transition={{ type: 'spring', stiffness: 70, damping: 18 }}
                  />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
                  <span className="text-4xl font-bold tracking-tight">
                    <AnimatedNumber value={accPct} decimals={1} suffix="%" />
                  </span>
                  <span className="text-xs font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400 mt-1">
                    Overall Accuracy
                  </span>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 pt-4 border-t border-slate-200/70 dark:border-slate-800">
              <div>
                <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400">MARGINAL COVERAGE</div>
                <div className="text-lg font-mono font-semibold text-emerald-600 dark:text-emerald-400 mt-0.5">
                  {margCovPct.toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400">CALIBRATED ECE</div>
                <div className="text-lg font-mono font-semibold text-cyan-600 dark:text-cyan-300 mt-0.5">
                  {data.headline.calibratedEce.toFixed(4)}
                </div>
              </div>
            </div>
          </div>

          {/* RIGHT: "Actually Dangerous" Morphing Subgroup Heatmap */}
          <div className="lg:col-span-7 glass-panel rounded-3xl p-6 sm:p-8 flex flex-col justify-between relative overflow-hidden">
            <div className="flex items-start justify-between gap-4">
              <div>
                <div
                  className={`inline-flex items-center gap-2 text-xs font-mono transition-colors ${
                    revealed ? 'text-rose-500' : 'text-slate-500 dark:text-slate-400'
                  }`}
                >
                  <span className={`w-2 h-2 rounded-full ${revealed ? 'bg-rose-500 animate-pulse' : 'bg-slate-400'}`} />
                  {revealed ? 'DISAGGREGATED SUBGROUP AUDIT' : 'PROTECTED ATTRIBUTES MASKED'}
                </div>
                <h3 className="text-xl font-semibold mt-2">
                  {revealed
                    ? 'Silent collapse in 65+ female patients'
                    : 'Subgroup heatmap (toggle to disaggregate)'}
                </h3>
              </div>
              <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 shrink-0">
                age_band × sex
              </span>
            </div>

            {/* 3x2 Morphing Heatmap Grid */}
            <div className="mt-6">
              <div className="grid grid-cols-[72px_1fr_1fr] gap-3 mb-2 text-xs font-mono text-slate-500 dark:text-slate-400">
                <div />
                <div className="text-center uppercase">Female</div>
                <div className="text-center uppercase">Male</div>
              </div>

              <div className="space-y-3">
                {AGE_ROWS.map((age) => (
                  <div key={age} className="grid grid-cols-[72px_1fr_1fr] gap-3 items-center">
                    <div className="text-xs font-mono font-medium text-slate-600 dark:text-slate-300">
                      {age}
                    </div>
                    {SEX_COLS.map((sex) => {
                      const key = `${age}_${sex}`;
                      const cell = cellMap.get(key)!;
                      const isDanger = revealed && cell.pooledCoverage90 < 0.75;
                      const isCaution = revealed && cell.pooledCoverage90 >= 0.75 && cell.pooledCoverage90 < 0.88;

                      const tileClass = !revealed
                        ? 'bg-emerald-500/12 border-emerald-500/25 text-slate-900 dark:text-slate-100'
                        : isDanger
                          ? 'bg-rose-500/22 border-rose-500/70 text-rose-950 dark:text-rose-100 shadow-lg shadow-rose-500/20'
                          : isCaution
                            ? 'bg-amber-500/16 border-amber-500/45 text-amber-950 dark:text-amber-100'
                            : 'bg-emerald-500/12 border-emerald-500/30 text-slate-900 dark:text-slate-100';

                      const displayCov = revealed ? cell.pooledCoverage90 * 100 : margCovPct;
                      const displayAcc = revealed ? cell.accuracy * 100 : accPct;

                      return (
                        <motion.div
                          key={key}
                          layout
                          transition={{ type: 'spring', stiffness: 120, damping: 20 }}
                          className={`rounded-2xl border p-4 transition-colors duration-300 ${tileClass}`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xl sm:text-2xl font-bold font-mono tabular-nums">
                              <AnimatedNumber value={displayCov} decimals={1} suffix="%" />
                            </span>
                            {isDanger && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-rose-500 text-white">
                                <AlertTriangle className="w-3 h-3" />
                                n={cell.n}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center justify-between text-[11px] font-mono opacity-80 mt-1.5">
                            <span>
                              Acc <AnimatedNumber value={displayAcc} decimals={0} suffix="%" />
                            </span>
                            <span>
                              {revealed
                                ? `Bias ${(cell.highAcuityBias * 100).toFixed(0)}pp`
                                : 'Pooled avg'}
                            </span>
                          </div>
                        </motion.div>
                      );
                    })}
                  </div>
                ))}
              </div>
            </div>

            {/* Morphing Diagnostic Footnote */}
            <AnimatePresence mode="wait">
              {revealed ? (
                <motion.div
                  key="danger-note"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.3 }}
                  className="mt-6 rounded-2xl border border-rose-500/40 bg-rose-500/10 p-4 flex items-start gap-3 text-xs sm:text-sm"
                >
                  <ShieldAlert className="w-5 h-5 text-rose-500 shrink-0 mt-0.5" />
                  <p className="text-slate-800 dark:text-rose-100/90 leading-relaxed">
                    <strong>Why it fails silently:</strong> <span className="font-mono">age_band</span> and{' '}
                    <span className="font-mono">sex</span> are excluded from model features by assertion. Because{' '}
                    <span className="font-mono font-semibold">65+ female</span> represents &lt;1% of encounters (test{' '}
                    <span className="font-mono">n={failingCell.n}</span>) with blunted vitals and higher latent risk,
                    pooled 90% coverage collapses to{' '}
                    <span className="font-mono font-bold text-rose-500">
                      {(failingCell.pooledCoverage90 * 100).toFixed(1)}%
                    </span>{' '}
                    with high-acuity recall of only{' '}
                    <span className="font-mono font-bold">{(failingCell.highRecall * 100).toFixed(1)}%</span>.
                  </p>
                </motion.div>
              ) : (
                <motion.div
                  key="masked-note"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.3 }}
                  className="mt-6 rounded-2xl border border-slate-300/60 dark:border-slate-800 bg-slate-100/60 dark:bg-slate-900/50 p-4 text-xs sm:text-sm text-slate-600 dark:text-slate-400"
                >
                  Every cell looks identical under a pooled evaluation. Click{' '}
                  <strong className="text-slate-900 dark:text-slate-100">&ldquo;Reveal hidden failure&rdquo;</strong>{' '}
                  above to audit performance across age × sex intersections.
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </motion.div>
    </section>
  );
};
