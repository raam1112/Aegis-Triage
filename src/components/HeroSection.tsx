import React, { useEffect, useRef } from 'react';
import { motion } from 'motion/react';
import { ArrowDownRight, FlaskConical, Sparkles } from 'lucide-react';
import { HeroPatientDot, TriageDashboardData } from '../lib/ml/pipeline';
import { AnimatedNumber } from './AnimatedNumber';
import { ThemeMode } from '../hooks/useTheme';

interface HeroSectionProps {
  data: TriageDashboardData;
  theme: ThemeMode;
}

const HEADLINE_WORDS = [
  'Aegis',
  'Triage:',
  'Smart',
  'Enough',
  'to',
  'Predict,',
  'Wise',
  'Enough',
  'to',
  'Abstain.',
];

const URGENCY_RGB: Record<0 | 1 | 2, [number, number, number]> = {
  0: [16, 185, 129], // emerald
  1: [245, 158, 11], // amber
  2: [244, 63, 94],  // rose
};

const ConfidenceCloudCanvas: React.FC<{ patients: readonly HeroPatientDot[]; theme: ThemeMode }> = ({
  patients,
  theme,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const parent = canvas.parentElement;
    let width = parent?.clientWidth ?? window.innerWidth;
    let height = parent?.clientHeight ?? window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      width = parent?.clientWidth ?? window.innerWidth;
      height = parent?.clientHeight ?? window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const dots = patients.map((p) => ({
      x: p.xSeed,
      y: p.ySeed,
      vx: p.vx,
      vy: p.vy,
      acuity: p.acuity,
      confidence: p.confidence,
      r: 3 + p.confidence * 3.8,
    }));

    let rafId = 0;
    let isHidden = document.hidden;

    const render = () => {
      ctx.clearRect(0, 0, width, height);

      for (let i = 0; i < dots.length; i++) {
        const d = dots[i];
        if (!reduceMotion) {
          d.x += d.vx;
          d.y += d.vy;
          if (d.x < 0.02 || d.x > 0.98) d.vx *= -1;
          if (d.y < 0.04 || d.y > 0.96) d.vy *= -1;
        }
        const px = d.x * width;
        const py = d.y * height;
        const [r, g, b] = URGENCY_RGB[d.acuity];
        // Dot opacity encodes calibrated model confidence
        const alpha = Math.max(0.16, Math.min(0.92, d.confidence * (theme === 'dark' ? 0.88 : 0.78)));

        // Subtle outer halo for high-confidence dots
        ctx.beginPath();
        ctx.arc(px, py, d.r * 2.1, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${r},${g},${b},${(alpha * 0.16).toFixed(3)})`;
        ctx.fill();

        // Core patient dot
        ctx.beginPath();
        ctx.arc(px, py, d.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
        ctx.fill();
      }
    };

    const loop = () => {
      if (isHidden) return;
      render();
      if (!reduceMotion) rafId = window.requestAnimationFrame(loop);
    };

    const onVis = () => {
      isHidden = document.hidden;
      if (!isHidden && !reduceMotion) rafId = window.requestAnimationFrame(loop);
      else if (rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };

    render();
    if (!reduceMotion && !isHidden) rafId = window.requestAnimationFrame(loop);

    const ro = typeof ResizeObserver !== 'undefined' && parent ? new ResizeObserver(resize) : null;
    if (ro && parent) ro.observe(parent);
    document.addEventListener('visibilitychange', onVis);

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      ro?.disconnect();
      document.removeEventListener('visibilitychange', onVis);
    };
  }, [patients, theme]);

  return <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none" aria-hidden="true" />;
};

export const HeroSection: React.FC<HeroSectionProps> = ({ data, theme }) => {
  const scrollTo = (id: string) => {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <section
      id="hero"
      className="relative min-h-screen flex items-center justify-center pt-24 pb-20 px-4 sm:px-6 lg:px-8 overflow-hidden no-print"
    >
      {/* Live 150-Patient Confidence Cloud behind hero */}
      <ConfidenceCloudCanvas patients={data.heroPatients} theme={theme} />

      {/* Radial vignette so centered typography stays WCAG AA crisp over the cloud */}
      <div
        className={`absolute inset-0 pointer-events-none ${
          theme === 'dark'
            ? 'bg-[radial-gradient(circle_at_center,rgba(7,9,15,0.82)_0%,rgba(7,9,15,0.52)_55%,rgba(7,9,15,0.22)_100%)]'
            : 'bg-[radial-gradient(circle_at_center,rgba(244,247,251,0.88)_0%,rgba(244,247,251,0.55)_58%,rgba(244,247,251,0.20)_100%)]'
        }`}
        aria-hidden="true"
      />

      <div className="relative z-10 max-w-4xl mx-auto text-center space-y-8">
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45 }}
          className="inline-flex flex-wrap items-center justify-center gap-2.5 px-3.5 py-1.5 rounded-full glass-panel text-xs font-mono text-slate-600 dark:text-slate-300"
        >
          <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
          <span>Interactive Uncertainty Study</span>
          <span className="opacity-40">·</span>
          <span>150 live patients (opacity = confidence)</span>
        </motion.div>

        {/* Word-by-word animated headline reveal */}
        <h1 className="text-3xl sm:text-5xl lg:text-[3.5rem] font-extrabold tracking-tight leading-[1.1] flex flex-wrap justify-center gap-x-3 gap-y-1.5">
          {HEADLINE_WORDS.map((word, idx) => {
            const highlight = idx >= 6;
            return (
              <motion.span
                key={`${word}-${idx}`}
                initial={{ opacity: 0, y: 24, filter: 'blur(6px)' }}
                animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
                transition={{
                  type: 'spring',
                  stiffness: 120,
                  damping: 20,
                  delay: 0.08 + idx * 0.055,
                }}
                className={
                  highlight
                    ? 'bg-gradient-to-r from-cyan-400 via-sky-400 to-violet-400 bg-clip-text text-transparent'
                    : ''
                }
              >
                {word}
              </motion.span>
            );
          })}
        </h1>

        <motion.p
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.45 }}
          className="text-base sm:text-lg text-slate-600 dark:text-slate-300 max-w-2xl mx-auto leading-relaxed"
        >
          An explorable audit of calibration, split &amp; Mondrian conformal prediction, and cost-optimal abstention in
          a 3-tier medical triage classifier—computed live in your browser on{' '}
          <span className="font-mono font-semibold text-cyan-600 dark:text-cyan-300">n = 20,000</span> synthetic ED
          encounters.
        </motion.p>

        {/* Action buttons */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.55 }}
          className="flex flex-wrap items-center justify-center gap-3.5"
        >
          <button
            type="button"
            onClick={() => scrollTo('problem')}
            className="inline-flex items-center gap-2 px-6 py-3.5 min-h-[48px] rounded-xl font-semibold text-sm text-slate-950 bg-gradient-to-r from-cyan-400 to-violet-400 hover:brightness-110 shadow-lg shadow-cyan-500/25 transition-all hover:-translate-y-0.5"
          >
            Explore the model
            <ArrowDownRight className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => scrollTo('simulator')}
            className="inline-flex items-center gap-2 px-6 py-3.5 min-h-[48px] rounded-xl font-semibold text-sm glass-panel border-cyan-400/45 text-cyan-700 dark:text-cyan-200 hover:border-cyan-400 hover:bg-cyan-500/10 transition-all hover:-translate-y-0.5"
          >
            <FlaskConical className="w-4 h-4 text-cyan-400" />
            Try your own case
          </button>
        </motion.div>

        {/* 3 Count-Up Stat Chips */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ type: 'spring', stiffness: 120, damping: 20, delay: 0.65 }}
          className="grid grid-cols-1 sm:grid-cols-3 gap-3.5 max-w-2xl mx-auto pt-4"
        >
          <div className="glass-panel rounded-2xl px-5 py-4 text-left">
            <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Test Accuracy
            </div>
            <div className="text-2xl sm:text-3xl font-bold mt-1 text-emerald-500 dark:text-emerald-400">
              <AnimatedNumber value={data.headline.accuracy * 100} decimals={1} suffix="%" />
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              Held-out test (n=4,000 · synthetic)
            </div>
          </div>

          <div className="glass-panel rounded-2xl px-5 py-4 text-left">
            <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Calibrated ECE
            </div>
            <div className="text-2xl sm:text-3xl font-bold mt-1 text-cyan-600 dark:text-cyan-300">
              <AnimatedNumber value={data.headline.calibratedEce} decimals={4} />
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              Down from <span className="font-mono">{data.headline.rawEce.toFixed(3)}</span> raw
            </div>
          </div>

          <div className="glass-panel rounded-2xl px-5 py-4 text-left">
            <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
              90% Conformal Coverage
            </div>
            <div className="text-2xl sm:text-3xl font-bold mt-1 text-violet-600 dark:text-violet-300">
              <AnimatedNumber value={data.headline.marginalCoverage90 * 100} decimals={1} suffix="%" />
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              Marginal average (synthetic)
            </div>
          </div>
        </motion.div>

        {/* Urgency Color Key */}
        <div className="flex flex-wrap items-center justify-center gap-5 text-xs text-slate-500 dark:text-slate-400 pt-2">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" /> Low urgency
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-400" /> Medium urgency
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-rose-500" /> High urgency
          </span>
        </div>
      </div>
    </section>
  );
};
