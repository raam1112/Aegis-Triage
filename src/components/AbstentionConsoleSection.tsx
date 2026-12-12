import React, { useMemo, useRef, useState } from 'react';
import { motion } from 'motion/react';
import { Sparkles, Stethoscope, Zap } from 'lucide-react';
import { TriageDashboardData } from '../lib/ml/pipeline';
import { evaluateAbstentionConsole } from '../lib/ml/clientEval';
import { useElementSize } from '../hooks/useElementSize';
import { AnimatedNumber } from './AnimatedNumber';

import { ConformalMode } from '../lib/ml/inference';

interface AbstentionConsoleSectionProps {
  data: TriageDashboardData;
  alpha: number;
  onChangeAlpha: (a: number) => void;
  setSizeK: number;
  onChangeSetSizeK: (k: number) => void;
  costRatio: number;
  onChangeCostRatio: (r: number) => void;
  conformalMode: ConformalMode;
}

const URGENCY_TOKEN_COLOR: Record<0 | 1 | 2, string> = {
  0: 'bg-emerald-400',
  1: 'bg-amber-400',
  2: 'bg-rose-500',
};

export const AbstentionConsoleSection: React.FC<AbstentionConsoleSectionProps> = ({
  data,
  alpha,
  onChangeAlpha,
  setSizeK,
  onChangeSetSizeK,
  costRatio,
  onChangeCostRatio,
  conformalMode,
}) => {
  const [dragging, setDragging] = useState(false);
  const { ref: curveRef, width: curveContainerW } = useElementSize<HTMLDivElement>(640);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const consoleEval = useMemo(
    () => evaluateAbstentionConsole(data, alpha, setSizeK, costRatio, conformalMode),
    [data, alpha, setSizeK, costRatio, conformalMode],
  );

  // Chart geometry
  const svgW = Math.max(300, Math.min(720, curveContainerW));
  const svgH = 260;
  const pad = { top: 24, right: 20, bottom: 42, left: 48 };
  const plotW = svgW - pad.left - pad.right;
  const plotH = svgH - pad.top - pad.bottom;

  const minA = 0.01;
  const maxA = 0.3;
  const xPos = (a: number) => pad.left + ((a - minA) / (maxA - minA)) * plotW;
  const yPos = (v: number) => pad.top + plotH - Math.max(0, Math.min(1, v)) * plotH;

  const buildPath = (getter: (pt: (typeof consoleEval.sweep)[number]) => number) =>
    consoleEval.sweep
      .filter((pt) => Number.isFinite(getter(pt)))
      .map((pt, i) => `${i === 0 ? 'M' : 'L'}${xPos(pt.alpha).toFixed(1)},${yPos(getter(pt)).toFixed(1)}`)
      .join(' ');

  const refPath = buildPath((p) => p.referralRate);
  const errPath = buildPath((p) => p.selectiveErrorRate);
  const missPath = buildPath((p) => p.highToLowGivenHighRate);

  const updateAlphaFromClientX = (clientX: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const relX = ((clientX - rect.left) / Math.max(1, rect.width)) * svgW;
    const frac = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
    const nextAlpha = Math.round((minA + frac * (maxA - minA)) * 100) / 100;
    onChangeAlpha(Math.max(minA, Math.min(maxA, nextAlpha)));
  };

  const handleRecommend = () => {
    onChangeSetSizeK(1);
    onChangeAlpha(consoleEval.recommendedAlpha);
  };

  const autoTokens = consoleEval.clinicDecisions.filter((d) => !d.referred);
  const referTokens = consoleEval.clinicDecisions.filter((d) => d.referred);
  const missTokensInSim = autoTokens.filter((d) => d.isHighToLowMiss).length;

  // Cost sensitivity mini-chart geometry
  const miniW = 360;
  const miniH = 115;
  const miniPad = { top: 12, right: 14, bottom: 24, left: 34 };
  const miniPlotW = miniW - miniPad.left - miniPad.right;
  const miniPlotH = miniH - miniPad.top - miniPad.bottom;
  const minLog = Math.log10(2);
  const maxLog = Math.log10(200);
  const mx = (r: number) =>
    miniPad.left + ((Math.log10(Math.max(2, Math.min(200, r))) - minLog) / (maxLog - minLog)) * miniPlotW;
  const myRef = (v: number) => miniPad.top + miniPlotH - v * miniPlotH;
  const sensitivitySeries = conformalMode === 'mondrian' ? data.sensitivityMondrian : data.sensitivityStandard;
  const sensRefPts = sensitivitySeries
    .map((s) => `${mx(s.costRatio).toFixed(1)},${myRef(s.testReferralRate).toFixed(1)}`)
    .join(' ');
  const sensMissPts = sensitivitySeries
    .map((s) => `${mx(s.costRatio).toFixed(1)},${myRef(Math.min(1, s.testHighToLowGivenHigh * 25)).toFixed(1)}`)
    .join(' ');

  return (
    <section
      id="abstention"
      className="min-h-screen flex items-center py-24 pb-32 lg:pb-24 px-4 sm:px-6 lg:px-8 no-print"
    >
      <motion.div
        initial={{ opacity: 0, y: 28 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.14 }}
        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
        className="max-w-7xl mx-auto w-full space-y-8"
      >
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="max-w-2xl">
            <p className="text-xs font-mono uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-400">
              07 · Abstention Console
            </p>
            <h2 className="text-3xl sm:text-4xl font-bold tracking-tight mt-2">
              Tune the Safety Valve—Watch 100 Patients Route Live
            </h2>
            <p className="text-sm sm:text-base text-slate-600 dark:text-slate-400 mt-2">
              Drag the operating marker on the curves or adjust the set-size cutoff <span className="font-mono">k</span>{' '}
              and clinical cost ratio <span className="font-mono">C_miss : C_ref</span>. Click{' '}
              <strong>Recommend</strong> to snap straight to the validation-selected cost optimum.
            </p>
          </div>

          <button
            type="button"
            onClick={handleRecommend}
            className="inline-flex items-center justify-center gap-2 px-5 py-3 min-h-[48px] rounded-xl font-semibold text-sm text-slate-950 bg-gradient-to-r from-cyan-400 to-violet-400 hover:brightness-110 shadow-lg shadow-cyan-500/25 transition-all hover:-translate-y-0.5 shrink-0"
          >
            <Sparkles className="w-4 h-4" />
            Recommend (α* = {consoleEval.recommendedAlpha.toFixed(2)}, k = 1)
          </button>
        </div>

        {/* Sliders Bar */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="glass-panel rounded-2xl p-5 space-y-2.5">
            <div className="flex items-center justify-between text-xs font-mono">
              <label htmlFor="k-threshold-slider" className="uppercase text-slate-500 dark:text-slate-400">
                Abstain Threshold (Set Size k)
              </label>
              <span className="text-cyan-600 dark:text-cyan-300 font-bold">
                {setSizeK === 0
                  ? 'k = 0 (Refer all)'
                  : setSizeK === 1
                    ? 'k = 1 (Refer if >1 label)'
                    : setSizeK === 2
                      ? 'k = 2 (Refer if all 3)'
                      : 'k = 3 (Never abstain)'}
              </span>
            </div>
            <input
              id="k-threshold-slider"
              type="range"
              min={0}
              max={3}
              step={1}
              value={setSizeK}
              onChange={(e) => onChangeSetSizeK(Number(e.target.value))}
              aria-label="Prediction set size abstention threshold k"
              className="w-full studio-slider"
            />
            <div className="flex justify-between text-[10px] font-mono text-slate-500">
              <span>k=0 (100% Nurse)</span>
              <span>k=1 (Singleton only)</span>
              <span>k=2</span>
              <span>k=3 (Full Auto)</span>
            </div>
          </div>

          <div className="glass-panel rounded-2xl p-5 space-y-2.5">
            <div className="flex items-center justify-between text-xs font-mono">
              <label htmlFor="cost-ratio-slider" className="uppercase text-slate-500 dark:text-slate-400">
                Clinical Cost Ratio (C_miss : C_ref)
              </label>
              <span className="text-violet-600 dark:text-violet-300 font-bold tabular-nums">
                {costRatio} : 1
              </span>
            </div>
            <input
              id="cost-ratio-slider"
              type="range"
              min={2}
              max={200}
              step={1}
              value={costRatio}
              onChange={(e) => onChangeCostRatio(Number(e.target.value))}
              aria-label="Clinical cost ratio C_miss to C_ref"
              className="w-full studio-slider"
            />
            <div className="flex items-center justify-between gap-1.5">
              {[5, 10, 20, 50, 100].map((r) => (
                <button
                  key={r}
                  type="button"
                  onClick={() => onChangeCostRatio(r)}
                  className={`flex-1 min-h-[30px] rounded-lg text-[11px] font-mono border transition-colors ${
                    costRatio === r
                      ? 'bg-violet-500/25 border-violet-400 text-violet-700 dark:text-violet-200 font-semibold'
                      : 'border-slate-300/60 dark:border-slate-700 text-slate-500'
                  }`}
                >
                  {r}:1
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Main Split: Left = 3 Synchronized Curves + Cost Readout | Right = 100-Patient Clinic Simulator */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
          {/* LEFT: 3 Synchronised Curves + Expected Cost + Sensitivity Mini-Chart */}
          <div className="xl:col-span-7 space-y-5 flex flex-col justify-between">
            <div className="glass-panel rounded-3xl p-5 sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <h3 className="text-sm sm:text-base font-semibold">
                  Three Synchronised Safety Curves <span className="font-mono text-xs text-slate-500">(drag marker)</span>
                </h3>
                <span className="text-xs font-mono text-cyan-600 dark:text-cyan-300">
                  Active α = {alpha.toFixed(2)}
                </span>
              </div>

              <div ref={curveRef} className="w-full">
                <svg
                  ref={svgRef}
                  width={svgW}
                  height={svgH}
                  viewBox={`0 0 ${svgW} ${svgH}`}
                  className="w-full h-auto select-none touch-none cursor-ew-resize"
                  role="img"
                  aria-label="Synchronized referral rate, selective error rate, and high-to-low auto-miss curves across conformal alpha"
                  onPointerDown={(e) => {
                    setDragging(true);
                    e.currentTarget.setPointerCapture(e.pointerId);
                    updateAlphaFromClientX(e.clientX);
                  }}
                  onPointerMove={(e) => {
                    if (dragging) updateAlphaFromClientX(e.clientX);
                  }}
                  onPointerUp={() => setDragging(false)}
                >
                  {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                    <g key={t}>
                      <line
                        x1={pad.left}
                        x2={svgW - pad.right}
                        y1={yPos(t)}
                        y2={yPos(t)}
                        stroke="var(--grid-line)"
                        strokeWidth={1}
                      />
                      <text x={pad.left - 8} y={yPos(t) + 4} textAnchor="end" fontSize={10} className="fill-slate-500 font-mono">
                        {(t * 100).toFixed(0)}%
                      </text>
                    </g>
                  ))}

                  {[0.05, 0.1, 0.15, 0.2, 0.25, 0.3].map((a) => (
                    <text
                      key={a}
                      x={xPos(a)}
                      y={pad.top + plotH + 18}
                      textAnchor="middle"
                      fontSize={10}
                      className="fill-slate-500 font-mono"
                    >
                      {a.toFixed(2)}
                    </text>
                  ))}

                  {/* Recommended optimum dashed line */}
                  <line
                    x1={xPos(consoleEval.recommendedAlpha)}
                    x2={xPos(consoleEval.recommendedAlpha)}
                    y1={pad.top}
                    y2={pad.top + plotH}
                    stroke="#10b981"
                    strokeDasharray="4 3"
                    strokeWidth={1.5}
                    opacity={0.75}
                  />

                  {/* Three Synchronised Curves */}
                  <path d={refPath} fill="none" stroke="#22d3ee" strokeWidth={2.5} />
                  <path d={errPath} fill="none" stroke="#f59e0b" strokeWidth={2.3} />
                  <path d={missPath} fill="none" stroke="#f43f5e" strokeWidth={2.6} />

                  {/* Draggable Operating Point Marker */}
                  <motion.g
                    animate={{ x: xPos(alpha) }}
                    transition={{ type: 'spring', stiffness: 180, damping: 24 }}
                  >
                    <line
                      x1={0}
                      x2={0}
                      y1={pad.top - 4}
                      y2={pad.top + plotH}
                      stroke="#a78bfa"
                      strokeWidth={2.2}
                    />
                    <circle cx={0} cy={yPos(consoleEval.activeMetrics.referralRate)} r={5.5} fill="#22d3ee" stroke="#07090f" strokeWidth={2} />
                    {Number.isFinite(consoleEval.activeMetrics.selectiveErrorRate) && (
                      <circle cx={0} cy={yPos(consoleEval.activeMetrics.selectiveErrorRate)} r={5} fill="#f59e0b" stroke="#07090f" strokeWidth={2} />
                    )}
                    <circle cx={0} cy={yPos(consoleEval.activeMetrics.highToLowGivenHighRate)} r={5.5} fill="#f43f5e" stroke="#07090f" strokeWidth={2} />
                    <rect x={-28} y={pad.top - 22} width={56} height={18} rx={5} fill="#8b5cf6" />
                    <text x={0} y={pad.top - 10} textAnchor="middle" fontSize={10} fill="#ffffff" className="font-mono font-semibold">
                      α={alpha.toFixed(2)}
                    </text>
                  </motion.g>

                  <line x1={pad.left} x2={svgW - pad.right} y1={pad.top + plotH} y2={pad.top + plotH} stroke="#64748b" strokeWidth={1} />
                </svg>
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs mt-2">
                <span className="inline-flex items-center gap-1.5 font-mono text-cyan-600 dark:text-cyan-300">
                  <span className="w-3 h-0.5 bg-cyan-400 inline-block" /> Referral{' '}
                  <AnimatedNumber value={consoleEval.activeMetrics.referralRate * 100} decimals={1} suffix="%" />
                </span>
                <span className="inline-flex items-center gap-1.5 font-mono text-amber-600 dark:text-amber-300">
                  <span className="w-3 h-0.5 bg-amber-400 inline-block" /> Decided Err{' '}
                  <AnimatedNumber
                    value={
                      Number.isFinite(consoleEval.activeMetrics.selectiveErrorRate)
                        ? consoleEval.activeMetrics.selectiveErrorRate * 100
                        : 0
                    }
                    decimals={1}
                    suffix="%"
                  />
                </span>
                <span className="inline-flex items-center gap-1.5 font-mono text-rose-500">
                  <span className="w-3 h-0.5 bg-rose-500 inline-block" /> High→Low Miss{' '}
                  <AnimatedNumber value={consoleEval.activeMetrics.highToLowGivenHighRate * 100} decimals={2} suffix="%" />
                </span>
              </div>
            </div>

            {/* Live Expected Cost + Cost Ratio Sensitivity Mini-Chart */}
            <div className="grid grid-cols-1 sm:grid-cols-12 gap-4">
              <div className="sm:col-span-5 glass-panel rounded-2xl p-5 flex flex-col justify-between">
                <div className="text-[11px] font-mono uppercase text-slate-500 dark:text-slate-400">
                  Expected Cost / Patient
                </div>
                <div className="text-3xl font-bold text-cyan-600 dark:text-cyan-300 mt-1">
                  <AnimatedNumber value={consoleEval.activeMetrics.expectedCost} decimals={3} />
                </div>
                <div className="text-[11px] font-mono text-slate-500 space-y-0.5 mt-2">
                  <div>Full auto: {consoleEval.fullAutoCostTest.toFixed(3)}</div>
                  <div>Always refer: {consoleEval.alwaysReferCostTest.toFixed(3)}</div>
                  <div className="text-emerald-500 font-semibold">
                    Optimal ({costRatio}:1): {consoleEval.recommendedCostTest.toFixed(3)}
                  </div>
                </div>
              </div>

              <div className="sm:col-span-7 glass-panel rounded-2xl p-4">
                <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 mb-1">
                  <span>COST RATIO SENSITIVITY (2:1 → 200:1)</span>
                  <span className="text-cyan-500">Ref % · H→L</span>
                </div>
                <svg viewBox={`0 0 ${miniW} ${miniH}`} className="w-full h-auto" role="img" aria-label="Sensitivity mini-chart of optimal referral and miss rate across cost ratio">
                  <line
                    x1={mx(costRatio)}
                    x2={mx(costRatio)}
                    y1={miniPad.top}
                    y2={miniPad.top + miniPlotH}
                    stroke="#8b5cf6"
                    strokeDasharray="3 3"
                    strokeWidth={1.5}
                  />
                  <polyline fill="none" stroke="#22d3ee" strokeWidth={2} points={sensRefPts} />
                  <polyline fill="none" stroke="#f43f5e" strokeWidth={2} strokeDasharray="4 2" points={sensMissPts} />
                  {[2, 10, 50, 200].map((r) => (
                    <text
                      key={r}
                      x={mx(r)}
                      y={miniH - 5}
                      textAnchor="middle"
                      fontSize={9.5}
                      className="fill-slate-500 font-mono"
                    >
                      {r}:1
                    </text>
                  ))}
                  <line
                    x1={miniPad.left}
                    x2={miniW - miniPad.right}
                    y1={miniPad.top + miniPlotH}
                    y2={miniPad.top + miniPlotH}
                    stroke="#64748b"
                    strokeWidth={1}
                  />
                </svg>
              </div>
            </div>
          </div>

          {/* RIGHT: 100-Patient Live Clinic Simulator */}
          <div className="xl:col-span-5 glass-panel rounded-3xl p-5 sm:p-6 flex flex-col justify-between space-y-5">
            <div>
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-base font-semibold">Live Clinic Simulator (100 Patients)</h3>
                <span className="text-[11px] font-mono text-slate-500">synthetic stream</span>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                Tokens animate smoothly between lanes as thresholds change. Pulsing rings mark High→Low auto-misses.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-1 gap-4 flex-1">
              {/* Lane 1: Auto-Decided */}
              <div className="rounded-2xl p-4 bg-slate-100/75 dark:bg-slate-900/70 border border-slate-200/80 dark:border-slate-800 flex flex-col justify-between">
                <div className="flex items-center justify-between mb-3">
                  <span className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                    <Zap className="w-3.5 h-3.5" />
                    AUTO-DECIDED
                  </span>
                  <span className="font-mono text-sm font-bold">
                    <AnimatedNumber value={autoTokens.length} decimals={0} />
                    <span className="text-xs font-normal text-slate-500"> / 100</span>
                  </span>
                </div>

                <div className="flex flex-wrap gap-1.5 min-h-[108px] content-start">
                  {autoTokens.map((pt) => (
                    <motion.div
                      key={pt.id}
                      layoutId={`clinic-pt-${pt.id}`}
                      transition={{ type: 'spring', stiffness: 140, damping: 20 }}
                      title={`${pt.id} (${pt.subgroup}) · True: ${pt.acuity} · Pred: ${pt.pred}`}
                      className={`w-3.5 h-3.5 rounded-full ${URGENCY_TOKEN_COLOR[pt.acuity]} ${
                        pt.isHighToLowMiss
                          ? 'ring-2 ring-white dark:ring-rose-300 shadow-[0_0_10px_rgba(244,63,94,0.95)] scale-125'
                          : pt.isError
                            ? 'opacity-65 ring-1 ring-slate-900/50 dark:ring-white/50'
                            : 'opacity-90'
                      }`}
                    />
                  ))}
                  {autoTokens.length === 0 && (
                    <span className="text-xs font-mono text-slate-400 m-auto">All cases sent to clinician</span>
                  )}
                </div>

                <div className="text-[11px] font-mono text-slate-500 mt-3 pt-2 border-t border-slate-200/70 dark:border-slate-800 flex justify-between">
                  <span>High→Low misses in sim:</span>
                  <span className={missTokensInSim > 0 ? 'text-rose-500 font-bold' : 'text-emerald-500 font-semibold'}>
                    {missTokensInSim}
                  </span>
                </div>
              </div>

              {/* Lane 2: Sent to Clinician */}
              <div className="rounded-2xl p-4 bg-cyan-500/8 border border-cyan-500/25 flex flex-col justify-between">
                <div className="flex items-center justify-between mb-3">
                  <span className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-cyan-600 dark:text-cyan-300">
                    <Stethoscope className="w-3.5 h-3.5" />
                    SENT TO CLINICIAN
                  </span>
                  <span className="font-mono text-sm font-bold">
                    <AnimatedNumber value={referTokens.length} decimals={0} />
                    <span className="text-xs font-normal text-slate-500"> / 100</span>
                  </span>
                </div>

                <div className="flex flex-wrap gap-1.5 min-h-[108px] content-start">
                  {referTokens.map((pt) => (
                    <motion.div
                      key={pt.id}
                      layoutId={`clinic-pt-${pt.id}`}
                      transition={{ type: 'spring', stiffness: 140, damping: 20 }}
                      title={`${pt.id} (${pt.subgroup}) · Referred (|C|=${pt.setSize})`}
                      className={`w-3.5 h-3.5 rounded-full ${URGENCY_TOKEN_COLOR[pt.acuity]} opacity-90`}
                    />
                  ))}
                  {referTokens.length === 0 && (
                    <span className="text-xs font-mono text-slate-400 m-auto">Zero clinician referrals</span>
                  )}
                </div>

                <div className="text-[11px] font-mono text-slate-500 mt-3 pt-2 border-t border-cyan-500/20 flex justify-between">
                  <span>High-acuity cases safely escalated:</span>
                  <span className="text-cyan-600 dark:text-cyan-300 font-semibold">
                    {referTokens.filter((t) => t.acuity === 2).length}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </motion.div>
    </section>
  );
};
