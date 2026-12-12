import React, { useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { AlertCircle, ShieldCheck } from 'lucide-react';
import { TriageDashboardData } from '../lib/ml/pipeline';
import { evaluateSubgroupAudit } from '../lib/ml/clientEval';
import { AnimatedNumber } from './AnimatedNumber';

import { ConformalMode } from '../lib/ml/inference';

interface SubgroupAuditSectionProps {
  data: TriageDashboardData;
  alpha: number;
  mode: ConformalMode;
  onChangeMode: (next: ConformalMode) => void;
}

export const SubgroupAuditSection: React.FC<SubgroupAuditSectionProps> = ({
  data,
  alpha,
  mode,
  onChangeMode,
}) => {
  const [slice, setSlice] = useState<'intersection' | 'ageBand' | 'sex'>('intersection');
  const [focusedGroup, setFocusedGroup] = useState<string | null>(null);

  const rows = useMemo(
    () => evaluateSubgroupAudit(data, alpha, mode, slice),
    [data, alpha, mode, slice],
  );

  const standardRows = useMemo(
    () => evaluateSubgroupAudit(data, alpha, 'standard', slice),
    [data, alpha, slice],
  );

  const target = 1 - alpha;
  const anyFailing = rows.some((r) => r.belowTarget);
  const targetPct = Math.min(98, Math.max(5, target * 100));

  return (
    <section
      id="subgroup"
      className="min-h-screen flex items-center py-24 px-4 sm:px-6 lg:px-8 no-print"
    >
      <motion.div
        initial={{ opacity: 0, y: 28 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.18 }}
        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
        className="max-w-7xl mx-auto w-full space-y-8"
      >
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="max-w-2xl">
            <p className="text-xs font-mono uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-400">
              06 · Subgroup Conditional Coverage Audit
            </p>
            <h2 className="text-3xl sm:text-4xl font-bold tracking-tight mt-2">
              Fixing the Coverage Gap—And Seeing Its Real Cost
            </h2>
            <p className="text-sm sm:text-base text-slate-600 dark:text-slate-400 mt-2">
              Horizontal bars show exact empirical coverage with 95% Wilson CI whiskers. Flip the switch to{' '}
              <strong>Group-conditional (Mondrian)</strong> to watch failing subgroups recover at the cost of wider
              prediction sets and higher small-sample variance.
            </p>
          </div>

          {/* Standard vs Mondrian Switch */}
          <div className="flex flex-wrap items-center gap-3">
            <div
              role="group"
              aria-label="Conformal calibration method"
              className="glass-panel rounded-2xl p-1.5 inline-flex items-center gap-1"
            >
              <button
                type="button"
                onClick={() => onChangeMode('standard')}
                className={`px-4 py-2.5 min-h-[44px] rounded-xl text-xs sm:text-sm font-medium transition-all ${
                  mode === 'standard'
                    ? 'bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-950 font-semibold shadow-sm'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                Standard conformal
              </button>
              <button
                type="button"
                onClick={() => onChangeMode('mondrian')}
                className={`px-4 py-2.5 min-h-[44px] rounded-xl text-xs sm:text-sm font-medium transition-all inline-flex items-center gap-1.5 ${
                  mode === 'mondrian'
                    ? 'bg-gradient-to-r from-cyan-400 to-violet-400 text-slate-950 font-semibold shadow-md shadow-cyan-500/20'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                <ShieldCheck className="w-4 h-4" />
                Group-conditional (Mondrian)
              </button>
            </div>
          </div>
        </div>

        {/* Slice Dimension Selector & Legend */}
        <div className="glass-panel rounded-3xl p-5 sm:p-8 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200/70 dark:border-slate-800 pb-4">
            <div className="flex items-center gap-1.5">
              {(
                [
                  ['intersection', 'Age × Sex Intersections'],
                  ['ageBand', 'Age Band'],
                  ['sex', 'Sex'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setSlice(id)}
                  className={`px-3.5 py-2 min-h-[40px] rounded-xl text-xs font-mono border transition-colors ${
                    slice === id
                      ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-700 dark:text-cyan-200 font-semibold'
                      : 'border-transparent text-slate-500 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs font-mono text-slate-500 dark:text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-slate-900 dark:bg-white inline-block" /> 95% Wilson CI
              </span>
              <span
                className={`inline-flex items-center gap-1.5 font-semibold ${
                  anyFailing ? 'text-rose-500' : 'text-emerald-500'
                }`}
              >
                <span className={`w-2 h-2 rounded-full ${anyFailing ? 'bg-rose-500 animate-pulse' : 'bg-emerald-500'}`} />
                Target {(target * 100).toFixed(0)}%
              </span>
            </div>
          </div>

          {/* Animated Horizontal Coverage Bars Container */}
          <div className="relative space-y-4">
            {rows.map((row, idx) => {
              const stdRef = standardRows[idx];
              const deltaSetSize = row.avgSetSize - (stdRef?.avgSetSize ?? row.avgSetSize);
              const isOpen = focusedGroup === row.group;

              return (
                <div
                  key={row.group}
                  onMouseEnter={() => setFocusedGroup(row.group)}
                  onMouseLeave={() => setFocusedGroup(null)}
                  className="relative group"
                >
                  <div className="grid grid-cols-1 md:grid-cols-12 gap-2 md:gap-4 items-center">
                    {/* Label + Failing Badge */}
                    <div className="md:col-span-3 flex items-center justify-between md:justify-start gap-2">
                      <div>
                        <div className="font-mono text-sm font-semibold flex items-center gap-2">
                          <span>{row.label}</span>
                          {row.belowTarget && (
                            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-rose-500 text-white">
                              <AlertCircle className="w-3 h-3" />
                              Gap
                            </span>
                          )}
                          {row.flagLt200 && (
                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30">
                              n&lt;200
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] font-mono text-slate-500">
                          n_test={row.nTest} · n_cal={row.nCal}
                        </div>
                      </div>
                    </div>

                    {/* Horizontal Bar + Wilson Whisker + Pulsing Target Line */}
                    <div className="md:col-span-6 relative h-11 rounded-xl bg-slate-200/70 dark:bg-slate-900/80 border border-slate-300/60 dark:border-slate-800 overflow-visible flex items-center">
                      {/* Pulsing 90% Target Line */}
                      <div
                        className={`absolute top-0 bottom-0 w-[2px] z-20 transition-colors ${
                          anyFailing
                            ? 'bg-rose-500 shadow-[0_0_12px_rgba(244,63,94,0.9)] animate-pulse'
                            : 'bg-emerald-400/80'
                        }`}
                        style={{ left: `${targetPct}%` }}
                        aria-hidden="true"
                      />

                      {/* Coverage Fill Bar */}
                      <motion.div
                        className={`h-full rounded-l-xl ${
                          row.belowTarget
                            ? 'bg-gradient-to-r from-rose-600/80 to-rose-400/90'
                            : mode === 'mondrian'
                              ? 'bg-gradient-to-r from-cyan-500/75 to-violet-500/85'
                              : 'bg-gradient-to-r from-emerald-500/75 to-cyan-500/80'
                        }`}
                        animate={{ width: `${Math.max(2, Math.min(100, row.coverage * 100))}%` }}
                        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
                      />

                      {/* 95% Wilson CI Whisker */}
                      <motion.div
                        className="absolute top-1/2 -translate-y-1/2 h-[2px] bg-slate-950 dark:bg-white z-30 pointer-events-none"
                        animate={{
                          left: `${row.ciLower * 100}%`,
                          width: `${Math.max(0.5, (row.ciUpper - row.ciLower) * 100)}%`,
                        }}
                        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
                      >
                        <span className="absolute left-0 top-1/2 -translate-y-1/2 w-[2px] h-3.5 bg-slate-950 dark:bg-white" />
                        <span className="absolute right-0 top-1/2 -translate-y-1/2 w-[2px] h-3.5 bg-slate-950 dark:bg-white" />
                      </motion.div>
                    </div>

                    {/* Coverage %, Set Size Cost & Beta SD */}
                    <div className="md:col-span-3 flex items-center justify-between md:justify-end gap-4 font-mono text-xs">
                      <div className="text-right">
                        <div className={`text-base font-bold ${row.belowTarget ? 'text-rose-500' : ''}`}>
                          <AnimatedNumber value={row.coverage * 100} decimals={1} suffix="%" />
                        </div>
                        <div className="text-[10px] text-slate-500">
                          [{(row.ciLower * 100).toFixed(0)}–{(row.ciUpper * 100).toFixed(0)}%]
                        </div>
                      </div>

                      <div className="text-right min-w-[82px]">
                        <div className="font-semibold text-violet-600 dark:text-violet-300">
                          |C| <AnimatedNumber value={row.avgSetSize} decimals={2} />
                        </div>
                        <div className="text-[10px] text-slate-500">
                          {mode === 'mondrian' && Math.abs(deltaSetSize) >= 0.01
                            ? `${deltaSetSize > 0 ? '+' : ''}${deltaSetSize.toFixed(2)} vs std`
                            : `Beta ±${(row.betaSd * 100).toFixed(1)}pp`}
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Animated Diagnostic Tooltip on Hover/Focus */}
                  {isOpen && (
                    <motion.div
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.18 }}
                      className={`mt-2 rounded-xl px-4 py-2.5 text-xs border ${
                        row.belowTarget
                          ? 'bg-rose-500/10 border-rose-500/35 text-rose-900 dark:text-rose-100'
                          : 'bg-slate-100/80 dark:bg-slate-900/90 border-slate-300/60 dark:border-slate-700 text-slate-700 dark:text-slate-300'
                      }`}
                    >
                      <strong className="font-mono">{row.group}:</strong> {row.likelyCause}
                    </motion.div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </motion.div>
    </section>
  );
};
