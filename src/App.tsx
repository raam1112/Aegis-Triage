/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useMemo, useState } from 'react';
import { MotionConfig } from 'motion/react';
import { useTheme } from './hooks/useTheme';
import { useTriageWorker } from './hooks/useTriageWorker';
import { useScrollSpy } from './hooks/useScrollSpy';
import { AmbientBackground } from './components/AmbientBackground';
import { DASHBOARD_SECTIONS, TopNav } from './components/TopNav';
import { WorkerSkeletonLoader } from './components/WorkerSkeletonLoader';
import { HeroSection } from './components/HeroSection';
import { ProblemSection } from './components/ProblemSection';
import { PipelineSection } from './components/PipelineSection';
import { CalibrationLabSection } from './components/CalibrationLabSection';
import { ConformalStudioSection } from './components/ConformalStudioSection';
import { SubgroupAuditSection } from './components/SubgroupAuditSection';
import { AbstentionConsoleSection } from './components/AbstentionConsoleSection';
import { CaseSimulatorSection } from './components/CaseSimulatorSection';
import { CalMethodChoice, CalModelChoice } from './lib/ml/clientEval';
import { ActivePipelineSettings, ConformalMode } from './lib/ml/inference';
import { SamplePatientCard } from './lib/ml/pipeline';

export default function App() {
  const [theme, toggleTheme] = useTheme();
  const { data, progress, stage, error } = useTriageWorker();

  // Synchronized interactive pipeline controls across Calibration Lab, Conformal Studio,
  // Subgroup Audit, Abstention Console, Try Your Own Case Simulator, and Memo
  const [classifierModel, setClassifierModel] = useState<CalModelChoice>('gboost');
  const [calibrationMethod, setCalibrationMethod] = useState<CalMethodChoice>('temperature');
  const [temperatureT, setTemperatureT] = useState<number>(1.93);
  const [conformalMode, setConformalMode] = useState<ConformalMode>('standard');
  const [alpha, setAlpha] = useState<number>(0.1);
  const [setSizeK, setSetSizeK] = useState<number>(1);
  const [costRatio, setCostRatio] = useState<number>(50);
  const [externalCase, setExternalCase] = useState<{ patient: SamplePatientCard; seq: number } | null>(null);

  // Snap temperatureT to the exact fitted optimal T* once the worker completes
  useEffect(() => {
    if (data) {
      setTemperatureT(data.temperatures.gboost);
    }
  }, [data]);

  const activeSettings: ActivePipelineSettings = useMemo(
    () => ({
      classifierModel,
      calibrationMethod,
      temperatureT,
      conformalMode,
      alpha,
      setSizeK,
    }),
    [classifierModel, calibrationMethod, temperatureT, conformalMode, alpha, setSizeK],
  );

  const handleLoadInSimulator = (patient: SamplePatientCard) => {
    setExternalCase((prev) => ({ patient, seq: (prev?.seq ?? 0) + 1 }));
    const el = document.getElementById('simulator');
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const sectionIds = useMemo(() => DASHBOARD_SECTIONS.map((s) => s.id), []);
  const { activeId, progress: scrollProgress } = useScrollSpy(sectionIds);

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen relative selection:bg-cyan-400/30 selection:text-cyan-950 dark:selection:text-cyan-100">
        <AmbientBackground theme={theme} />
        <TopNav
          activeId={activeId}
          progress={scrollProgress}
          theme={theme}
          onToggleTheme={toggleTheme}
        />

        {error ? (
          <main className="min-h-screen flex items-center justify-center px-4">
            <div className="glass-panel-strong rounded-3xl p-8 max-w-lg text-center space-y-3 border-rose-500/40">
              <h1 className="text-xl font-bold text-rose-500">Pipeline Initialization Error</h1>
              <p className="text-sm text-slate-600 dark:text-slate-300 font-mono">{error}</p>
            </div>
          </main>
        ) : !data ? (
          <main>
            <WorkerSkeletonLoader progress={progress} stage={stage} />
          </main>
        ) : (
          <main className="relative z-10">
            <HeroSection data={data} theme={theme} />
            <CaseSimulatorSection
              data={data}
              settings={activeSettings}
              onChangeConformalMode={setConformalMode}
              externalCase={externalCase}
            />
            <ProblemSection data={data} />
            <PipelineSection data={data} />
            <CalibrationLabSection
              data={data}
              model={classifierModel}
              onChangeModel={setClassifierModel}
              method={calibrationMethod}
              onChangeMethod={setCalibrationMethod}
              temperature={temperatureT}
              onChangeTemperature={setTemperatureT}
            />
            <ConformalStudioSection
              data={data}
              alpha={alpha}
              onChangeAlpha={setAlpha}
              settings={activeSettings}
              onLoadInSimulator={handleLoadInSimulator}
            />
            <SubgroupAuditSection
              data={data}
              alpha={alpha}
              mode={conformalMode}
              onChangeMode={setConformalMode}
            />
            <AbstentionConsoleSection
              data={data}
              alpha={alpha}
              onChangeAlpha={setAlpha}
              setSizeK={setSizeK}
              onChangeSetSizeK={setSetSizeK}
              costRatio={costRatio}
              onChangeCostRatio={setCostRatio}
              conformalMode={conformalMode}
            />
          </main>
        )}
      </div>
    </MotionConfig>
  );
}
