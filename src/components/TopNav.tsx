import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  Activity,
  AlertTriangle,
  FlaskConical,
  Gauge,
  GitBranch,
  Layers,
  Menu,
  Moon,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  X,
} from 'lucide-react';
import { ThemeMode } from '../hooks/useTheme';

export interface NavSectionItem {
  id: string;
  label: string;
  shortLabel: string;
  icon: React.ComponentType<{ className?: string }>;
}

export const DASHBOARD_SECTIONS: readonly NavSectionItem[] = [
  { id: 'hero', label: 'Overview', shortLabel: 'Home', icon: Activity },
  { id: 'simulator', label: 'Try Case', shortLabel: 'Try', icon: FlaskConical },
  { id: 'problem', label: 'Problem', shortLabel: 'Risk', icon: AlertTriangle },
  { id: 'pipeline', label: 'Pipeline', shortLabel: 'Flow', icon: GitBranch },
  { id: 'calibration', label: 'Calibration', shortLabel: 'Calib', icon: Gauge },
  { id: 'conformal', label: 'Conformal', shortLabel: 'Sets', icon: Layers },
  { id: 'subgroup', label: 'Subgroups', shortLabel: 'Audit', icon: ShieldCheck },
  { id: 'abstention', label: 'Abstention', shortLabel: 'Console', icon: SlidersHorizontal },
];

interface TopNavProps {
  activeId: string;
  progress: number;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

export const TopNav: React.FC<TopNavProps> = ({
  activeId,
  progress,
  theme,
  onToggleTheme,
}) => {
  const [drawerOpen, setDrawerOpen] = useState(false);

  const scrollTo = (id: string) => {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const handleSelectSection = (id: string) => {
    setDrawerOpen(false);
    scrollTo(id);
  };

  useEffect(() => {
    if (!drawerOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDrawerOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [drawerOpen]);

  return (
    <>
      {/* Sticky Glass Desktop & Mobile Header */}
      <header className="fixed top-0 inset-x-0 z-40 glass-panel border-x-0 border-t-0 no-print">
        <div className="max-w-7xl mx-auto px-3 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-2 sm:gap-4">
          {/* Far-Left Hamburger Button + Brand */}
          <div className="flex items-center gap-2 sm:gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setDrawerOpen((open) => !open)}
              aria-label={drawerOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-expanded={drawerOpen}
              aria-controls="nav-drawer"
              className="w-11 h-11 shrink-0 rounded-xl flex items-center justify-center border border-slate-300/60 dark:border-slate-700/70 bg-white/60 dark:bg-slate-900/60 text-slate-700 dark:text-slate-200 hover:border-cyan-400/60 hover:text-cyan-600 dark:hover:text-cyan-300 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
            >
              <Menu className="w-5 h-5" />
            </button>

            <button
              type="button"
              onClick={() => scrollTo('hero')}
              className="flex items-center gap-2 text-left min-w-0 shrink min-h-[44px] focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 rounded-lg px-0.5 sm:px-1"
              aria-label="Scroll to top"
            >
              <span className="w-8 h-8 shrink-0 rounded-lg bg-gradient-to-br from-cyan-400 to-violet-500 flex items-center justify-center text-slate-950 shadow-lg shadow-cyan-500/20">
                <Activity className="w-4 h-4" strokeWidth={2.5} />
              </span>
              <span className="flex flex-col leading-tight min-w-0">
                <span className="font-semibold tracking-tight text-sm sm:text-base whitespace-nowrap truncate">
                  Aegis Triage
                </span>
                <span className="hidden sm:block text-[11px] text-slate-500 dark:text-slate-400 whitespace-nowrap truncate">
                  Uncertainty-Aware Clinical Triage &amp; Subgroup Audit
                </span>
              </span>
            </button>
          </div>

          {/* Persistent Synthetic Badge + Theme Toggle */}
          <div className="flex items-center gap-2 sm:gap-2.5 shrink-0">
            <span
              className="inline-flex items-center gap-1.5 px-2 sm:px-2.5 py-1 rounded-full text-[11px] font-mono font-medium bg-cyan-500/10 text-cyan-700 dark:text-cyan-300 border border-cyan-500/25 whitespace-nowrap"
              title="All 20,000 encounters are generated in-browser with seed = 42"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 shrink-0" />
              <span className="hidden sm:inline">Synthetic data · n=20k</span>
              <span className="sm:hidden">Synthetic</span>
            </span>

            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              className="w-11 h-11 shrink-0 rounded-xl flex items-center justify-center border border-slate-300/60 dark:border-slate-700/70 bg-white/60 dark:bg-slate-900/60 hover:border-cyan-400/60 transition-colors"
            >
              {theme === 'dark' ? (
                <Sun className="w-4 h-4 text-amber-300" />
              ) : (
                <Moon className="w-4 h-4 text-violet-600" />
              )}
            </button>
          </div>
        </div>

        {/* Continuous Scroll Progress Line */}
        <div className="h-[2px] w-full bg-slate-200/40 dark:bg-slate-800/60 overflow-hidden">
          <div
            className="h-full bg-gradient-to-r from-cyan-400 via-sky-400 to-violet-500 transition-[width] duration-75"
            style={{ width: `${(progress * 100).toFixed(2)}%` }}
          />
        </div>
      </header>

      {/* Left-Side Slide-Out Navigation Drawer */}
      <AnimatePresence>
        {drawerOpen && (
          <>
            <motion.div
              key="drawer-backdrop"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.2 }}
              onClick={() => setDrawerOpen(false)}
              className="fixed inset-0 z-50 bg-slate-950/55 backdrop-blur-xs no-print"
              aria-hidden="true"
            />

            <motion.aside
              key="drawer-panel"
              id="nav-drawer"
              role="dialog"
              aria-modal="true"
              aria-label="Dashboard navigation"
              initial={{ x: '-100%' }}
              animate={{ x: 0 }}
              exit={{ x: '-100%' }}
              transition={{ type: 'spring', stiffness: 320, damping: 32 }}
              className="fixed top-0 left-0 bottom-0 z-50 w-72 max-w-[85vw] glass-panel-strong border-y-0 border-l-0 shadow-2xl flex flex-col no-print"
            >
              {/* Drawer Header */}
              <div className="h-16 px-4 flex items-center justify-between border-b border-slate-300/40 dark:border-slate-800/80 shrink-0">
                <div className="flex items-center gap-2.5 min-w-0">
                  <span className="w-8 h-8 shrink-0 rounded-lg bg-gradient-to-br from-cyan-400 to-violet-500 flex items-center justify-center text-slate-950 shadow-lg shadow-cyan-500/20">
                    <Activity className="w-4 h-4" strokeWidth={2.5} />
                  </span>
                  <span className="font-semibold tracking-tight text-sm truncate">
                    Aegis Triage
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() => setDrawerOpen(false)}
                  aria-label="Close navigation menu"
                  className="w-11 h-11 shrink-0 rounded-xl flex items-center justify-center text-slate-500 dark:text-slate-400 hover:text-slate-950 dark:hover:text-slate-100 hover:bg-slate-200/50 dark:hover:bg-slate-800/70 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>

              {/* Vertical Navigation Tabs */}
              <nav aria-label="Dashboard sections" className="flex-1 overflow-y-auto p-3 space-y-1">
                <div className="px-3 py-1.5 text-[10px] font-mono uppercase tracking-[0.18em] text-slate-500 dark:text-slate-400">
                  Sections
                </div>
                {DASHBOARD_SECTIONS.map((s, idx) => {
                  const Icon = s.icon;
                  const active = activeId === s.id;
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => handleSelectSection(s.id)}
                      aria-current={active ? 'location' : undefined}
                      className={`w-full flex items-center justify-between gap-3 px-3.5 py-3 min-h-[44px] rounded-xl text-sm font-medium transition-all text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                        active
                          ? 'bg-gradient-to-r from-cyan-500/18 to-violet-500/18 text-cyan-700 dark:text-cyan-300 border border-cyan-500/35 shadow-sm'
                          : 'text-slate-700 dark:text-slate-300 hover:bg-slate-200/50 dark:hover:bg-slate-800/60 hover:text-slate-950 dark:hover:text-white border border-transparent'
                      }`}
                    >
                      <span className="flex items-center gap-3 min-w-0">
                        <Icon
                          className={`w-4 h-4 shrink-0 ${
                            active ? 'text-cyan-600 dark:text-cyan-300' : 'text-slate-500 dark:text-slate-400'
                          }`}
                        />
                        <span className="truncate">{s.label}</span>
                      </span>
                      <span className="text-[11px] font-mono text-slate-400 dark:text-slate-500 shrink-0">
                        {idx === 0 ? '00' : String(idx).padStart(2, '0')}
                      </span>
                    </button>
                  );
                })}
              </nav>

              {/* Drawer Footer */}
              <div className="p-4 border-t border-slate-300/40 dark:border-slate-800/80 text-[11px] font-mono text-slate-500 dark:text-slate-400">
                Synthetic cohort · n = 20,000 · seed 42
              </div>
            </motion.aside>
          </>
        )}
      </AnimatePresence>

      {/* Mobile Bottom Tab Bar (< lg) */}
      <nav
        aria-label="Mobile section navigation"
        className="lg:hidden fixed bottom-0 inset-x-0 z-40 glass-panel-strong border-x-0 border-b-0 no-print"
      >
        <div className="grid grid-cols-8 gap-0.5 px-1 py-1">
          {DASHBOARD_SECTIONS.map((s) => {
            const Icon = s.icon;
            const active = activeId === s.id;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => scrollTo(s.id)}
                className={`flex flex-col items-center justify-center min-h-[48px] rounded-lg transition-colors ${
                  active
                    ? 'text-cyan-600 dark:text-cyan-300 bg-cyan-500/12'
                    : 'text-slate-500 dark:text-slate-400'
                }`}
                aria-label={s.label}
              >
                <Icon className="w-4 h-4" />
                <span className="text-[9px] font-medium mt-0.5 truncate max-w-full px-0.5">
                  {s.shortLabel}
                </span>
              </button>
            );
          })}
        </div>
      </nav>
    </>
  );
};
