import React, { useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { RotateCcw } from 'lucide-react';
import { TriageDashboardData } from '../lib/ml/pipeline';
import {
  CalClassChoice,
  CalMethodChoice,
  CalModelChoice,
  evaluateCalibrationLab,
} from '../lib/ml/clientEval';
import { useElementSize } from '../hooks/useElementSize';
import { AnimatedNumber } from './AnimatedNumber';

interface CalibrationLabSectionProps {
  data: TriageDashboardData;
  model: CalModelChoice;
  onChangeModel: (next: CalModelChoice) => void;
  method: CalMethodChoice;
  onChangeMethod: (next: CalMethodChoice) => void;
  temperature: number;
  onChangeTemperature: (next: number) => void;
}

export const CalibrationLabSection: React.FC<CalibrationLabSectionProps> = ({
  data,
  model,
  onChangeModel,
  method,
  onChangeMethod,
  temperature,
  onChangeTemperature,
}) => {
  const [classChoice, setClassChoice] = useState<CalClassChoice>('top');
  const [hoveredBin, setHoveredBin] = useState<{ conf: number; acc: number; count: number } | null>(null);

  const { ref: chartBoxRef, width: containerW } = useElementSize<HTMLDivElement>(620);

  const optimalT = model === 'gboost' ? data.temperatures.gboost : data.temperatures.logreg;

  const snap = useMemo(
    () => evaluateCalibrationLab(data, model, method, temperature, classChoice),
    [data, model, method, temperature, classChoice],
  );

  const handleModelChange = (nextModel: CalModelChoice) => {
    onChangeModel(nextModel);
    const nextT = nextModel === 'gboost' ? data.temperatures.gboost : data.temperatures.logreg;
    onChangeTemperature(nextT);
  };

  const handleMethodChange = (nextMethod: CalMethodChoice) => {
    onChangeMethod(nextMethod);
    if (nextMethod === 'temperature') {
      onChangeTemperature(optimalT);
    }
  };

  // Responsive SVG geometry via ResizeObserver
  const svgW = Math.max(300, Math.min(680, containerW));
  const svgH = Math.max(290, Math.round(svgW * 0.62));
  const pad = { top: 24, right: 24, bottom: 48, left: 54 };
  const plotW = svgW - pad.left - pad.right;
  const plotH = svgH - pad.top - pad.bottom;

  const xPos = (v: number) => pad.left + v * plotW;
  const yPos = (v: number) => pad.top + plotH - v * plotH;

  const validBins = snap.reliability.bins.filter(
    (b) => b.count > 0 && b.meanConf !== null && b.meanAcc !== null,
  );

  const curvePath = validBins
    .map((b, i) => `${i === 0 ? 'M' : 'L'}${xPos(b.meanConf!).toFixed(1)},${yPos(b.meanAcc!).toFixed(1)}`)
    .join(' ');

  // Shaded miscalibration gap polygon between reliability curve and y = x diagonal
  const gapPolygonPath =
    validBins.length >= 2
      ? [
          ...validBins.map(
            (b, i) => `${i === 0 ? 'M' : 'L'}${xPos(b.meanConf!).toFixed(1)},${yPos(b.meanAcc!).toFixed(1)}`,
          ),
          ...[...validBins]
            .reverse()
            .map((b) => `L${xPos(b.meanConf!).toFixed(1)},${yPos(b.meanConf!).toFixed(1)}`),
          'Z',
        ].join(' ')
      : '';

  const accentStroke =
    classChoice === '0'
      ? '#10b981'
      : classChoice === '1'
        ? '#f59e0b'
        : classChoice === '2'
          ? '#f43f5e'
          : '#22d3ee';

  const gapFill =
    classChoice === '0'
      ? 'rgba(16,185,129,0.22)'
      : classChoice === '1'
        ? 'rgba(245,158,11,0.22)'
        : classChoice === '2'
          ? 'rgba(244,63,94,0.24)'
          : 'rgba(244,63,94,0.20)';

  return (
    <section
      id="calibration"
      className="min-h-screen flex items-center py-24 px-4 sm:px-6 lg:px-8 no-print"
    >
      <motion.div
        initial={{ opacity: 0, y: 28 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.18 }}
        transition={{ type: 'spring', stiffness: 120, damping: 20 }}
        className="max-w-7xl mx-auto w-full space-y-8"
      >
        <div className="max-w-3xl">
          <p className="text-xs font-mono uppercase tracking-[0.2em] text-cyan-600 dark:text-cyan-400">
            04 · Calibration Lab
          </p>
          <h2 className="text-3xl sm:text-4xl font-bold tracking-tight mt-2">
            Watch Overconfidence Collapse Onto the Ideal Diagonal
          </h2>
          <p className="text-sm sm:text-base text-slate-600 dark:text-slate-400 mt-2">
            Our gradient-boosted model is deliberately overconfident (raw ECE{' '}
            <span className="font-mono font-semibold text-rose-500">{data.headline.rawEce.toFixed(3)}</span>). Toggle
            methods or drag temperature <span className="font-mono">T</span> to watch the reliability curve morph and
            shaded miscalibration area shrink live.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Interactive Controls Column */}
          <div className="lg:col-span-5 glass-panel rounded-3xl p-6 space-y-6">
            {/* Model Toggle */}
            <div className="space-y-2">
              <div className="text-xs font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Base Classifier
              </div>
              <div className="grid grid-cols-2 gap-2">
                {(
                  [
                    ['gboost', 'Gradient Boosting'],
                    ['logreg', 'Logistic Regression'],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => handleModelChange(id)}
                    className={`min-h-[44px] px-3 py-2 rounded-xl text-xs sm:text-sm font-medium border transition-all ${
                      model === id
                        ? 'bg-gradient-to-r from-cyan-400/20 to-violet-500/20 border-cyan-400 text-cyan-700 dark:text-cyan-200'
                        : 'border-slate-300/60 dark:border-slate-700/70 text-slate-600 dark:text-slate-400 hover:border-cyan-400/40'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Calibration Method Toggle */}
            <div className="space-y-2">
              <div className="text-xs font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Post-Hoc Calibration (Fit on Val)
              </div>
              <div className="grid grid-cols-3 gap-2">
                {(
                  [
                    ['none', 'None'],
                    ['temperature', 'Temperature'],
                    ['isotonic', 'Isotonic'],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => handleMethodChange(id)}
                    className={`min-h-[44px] px-2.5 py-2 rounded-xl text-xs font-medium border transition-all ${
                      method === id
                        ? 'bg-gradient-to-r from-cyan-400 to-violet-400 text-slate-950 font-semibold border-transparent shadow-md shadow-cyan-500/20'
                        : 'border-slate-300/60 dark:border-slate-700/70 text-slate-600 dark:text-slate-400 hover:border-cyan-400/40'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Temperature Slider T */}
            <div className="space-y-2.5 p-4 rounded-2xl bg-slate-100/70 dark:bg-slate-900/60 border border-slate-200/80 dark:border-slate-800">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="temp-slider"
                  className="text-xs font-mono uppercase tracking-wider text-slate-600 dark:text-slate-300"
                >
                  Temperature T
                </label>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-base font-bold text-cyan-600 dark:text-cyan-300 tabular-nums">
                    {method === 'temperature' ? temperature.toFixed(2) : method === 'none' ? '1.00' : 'PAV'}
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      onChangeMethod('temperature');
                      onChangeTemperature(optimalT);
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-mono bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500/25 min-h-[32px]"
                  >
                    <RotateCcw className="w-3 h-3" />
                    T* = {optimalT.toFixed(2)}
                  </button>
                </div>
              </div>
              <input
                id="temp-slider"
                type="range"
                min={0.4}
                max={3.2}
                step={0.02}
                value={method === 'temperature' ? temperature : 1.0}
                onChange={(e) => {
                  onChangeMethod('temperature');
                  onChangeTemperature(Number(e.target.value));
                }}
                aria-label="Temperature scaling parameter T"
                className="w-full studio-slider"
              />
              <div className="flex justify-between text-[11px] font-mono text-slate-500">
                <span>0.40 (sharper)</span>
                <span>1.00 (raw)</span>
                <span>3.20 (softer)</span>
              </div>
            </div>

            {/* Class Selector */}
            <div className="space-y-2">
              <div className="text-xs font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Reliability Target
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {(
                  [
                    ['top', 'Top-1', 'border-cyan-400 text-cyan-600 dark:text-cyan-300 bg-cyan-500/15'],
                    ['0', 'Low', 'border-emerald-400 text-emerald-600 dark:text-emerald-300 bg-emerald-500/15'],
                    ['1', 'Med', 'border-amber-400 text-amber-600 dark:text-amber-300 bg-amber-500/15'],
                    ['2', 'High', 'border-rose-400 text-rose-600 dark:text-rose-300 bg-rose-500/15'],
                  ] as const
                ).map(([id, label, activeCls]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setClassChoice(id)}
                    className={`min-h-[44px] rounded-xl text-xs font-mono font-medium border transition-all ${
                      classChoice === id
                        ? activeCls
                        : 'border-slate-300/60 dark:border-slate-700/70 text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Live Count-Up ECE & Brier */}
            <div className="grid grid-cols-2 gap-3 pt-2">
              <div className="rounded-2xl p-4 bg-slate-100/70 dark:bg-slate-900/60 border border-slate-200/80 dark:border-slate-800">
                <div className="text-[11px] font-mono uppercase text-slate-500 dark:text-slate-400">
                  ECE (15 bins) ↓
                </div>
                <div
                  className={`text-2xl font-bold mt-1 ${
                    snap.classEce > 0.05 ? 'text-rose-500' : 'text-emerald-500 dark:text-emerald-400'
                  }`}
                >
                  <AnimatedNumber value={snap.classEce} decimals={4} />
                </div>
                <div className="text-[10px] font-mono text-slate-500 mt-0.5">synthetic test</div>
              </div>

              <div className="rounded-2xl p-4 bg-slate-100/70 dark:bg-slate-900/60 border border-slate-200/80 dark:border-slate-800">
                <div className="text-[11px] font-mono uppercase text-slate-500 dark:text-slate-400">
                  Multiclass Brier ↓
                </div>
                <div className="text-2xl font-bold mt-1 text-cyan-600 dark:text-cyan-300">
                  <AnimatedNumber value={snap.brier} decimals={4} />
                </div>
                <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                  Acc {(snap.accuracy * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          </div>

          {/* Interactive SVG Reliability Diagram */}
          <div className="lg:col-span-7 glass-panel rounded-3xl p-5 sm:p-7">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div>
                <h3 className="text-base sm:text-lg font-semibold">
                  15-Bin Reliability Diagram ({classChoice === 'top' ? 'Top-Label' : `OvR Class ${classChoice}`})
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Shaded area highlights miscalibration gap from the ideal y = x line.
                </p>
              </div>
              {hoveredBin && (
                <span className="text-xs font-mono px-2.5 py-1 rounded-lg bg-cyan-500/15 text-cyan-700 dark:text-cyan-200 border border-cyan-500/30">
                  Pred {(hoveredBin.conf * 100).toFixed(1)}% · True {(hoveredBin.acc * 100).toFixed(1)}% · n=
                  {hoveredBin.count}
                </span>
              )}
            </div>

            <div ref={chartBoxRef} className="w-full">
              <svg
                width={svgW}
                height={svgH}
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="w-full h-auto overflow-visible select-none"
                role="img"
                aria-label="Interactive 15-bin reliability calibration diagram"
              >
                {/* Gridlines & Ticks */}
                {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => (
                  <g key={t}>
                    <line
                      x1={pad.left}
                      x2={svgW - pad.right}
                      y1={yPos(t)}
                      y2={yPos(t)}
                      stroke="var(--grid-line)"
                      strokeWidth={1}
                    />
                    <line
                      x1={xPos(t)}
                      x2={xPos(t)}
                      y1={pad.top}
                      y2={pad.top + plotH}
                      stroke="var(--grid-line)"
                      strokeWidth={1}
                    />
                    <text
                      x={pad.left - 10}
                      y={yPos(t) + 4}
                      textAnchor="end"
                      fontSize={11}
                      className="fill-slate-500 font-mono"
                    >
                      {(t * 100).toFixed(0)}%
                    </text>
                    <text
                      x={xPos(t)}
                      y={pad.top + plotH + 18}
                      textAnchor="middle"
                      fontSize={11}
                      className="fill-slate-500 font-mono"
                    >
                      {(t * 100).toFixed(0)}%
                    </text>
                  </g>
                ))}

                {/* Ideal Diagonal */}
                <line
                  x1={xPos(0)}
                  y1={yPos(0)}
                  x2={xPos(1)}
                  y2={yPos(1)}
                  stroke="#94a3b8"
                  strokeWidth={1.6}
                  strokeDasharray="6 4"
                />

                {/* Shaded Miscalibration Gap */}
                {gapPolygonPath && (
                  <motion.path
                    d={gapPolygonPath}
                    fill={gapFill}
                    animate={{ d: gapPolygonPath }}
                    transition={{ type: 'spring', stiffness: 120, damping: 20 }}
                  />
                )}

                {/* Morphing Calibration Curve */}
                {curvePath && (
                  <motion.path
                    d={curvePath}
                    fill="none"
                    stroke={accentStroke}
                    strokeWidth={3}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    animate={{ d: curvePath }}
                    transition={{ type: 'spring', stiffness: 120, damping: 20 }}
                  />
                )}

                {/* Interactive Bin Dots */}
                {validBins.map((b) => (
                  <motion.circle
                    key={b.index}
                    cx={xPos(b.meanConf!)}
                    cy={yPos(b.meanAcc!)}
                    r={Math.min(7.5, Math.max(4, Math.sqrt(b.count) * 0.25))}
                    fill={accentStroke}
                    stroke="#07090f"
                    strokeWidth={2}
                    animate={{ cx: xPos(b.meanConf!), cy: yPos(b.meanAcc!) }}
                    transition={{ type: 'spring', stiffness: 120, damping: 20 }}
                    className="cursor-pointer"
                    onMouseEnter={() =>
                      setHoveredBin({ conf: b.meanConf!, acc: b.meanAcc!, count: b.count })
                    }
                    onMouseLeave={() => setHoveredBin(null)}
                  />
                ))}

                {/* Axis Titles */}
                <text
                  x={pad.left + plotW / 2}
                  y={svgH - 6}
                  textAnchor="middle"
                  fontSize={12}
                  className="fill-slate-500 dark:fill-slate-400"
                >
                  Mean Predicted Probability
                </text>
                <text
                  x={15}
                  y={pad.top + plotH / 2}
                  textAnchor="middle"
                  fontSize={12}
                  className="fill-slate-500 dark:fill-slate-400"
                  transform={`rotate(-90 15 ${pad.top + plotH / 2})`}
                >
                  Empirical Frequency
                </text>
              </svg>
            </div>
          </div>
        </div>
      </motion.div>
    </section>
  );
};
