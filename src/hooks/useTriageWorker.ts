import { useEffect, useState } from 'react';
import { TriageDashboardData, runDashboardPipeline } from '../lib/ml/pipeline';
import type { WorkerOutboundMessage } from '../lib/ml/triage.worker';

export interface TriageWorkerState {
  data: TriageDashboardData | null;
  progress: number;
  stage: string;
  error: string | null;
}

export function useTriageWorker(): TriageWorkerState {
  const [state, setState] = useState<TriageWorkerState>({
    data: null,
    progress: 5,
    stage: 'Initializing Web Worker (seed = 42, n = 20,000)…',
    error: null,
  });

  useEffect(() => {
    let cancelled = false;
    let worker: Worker | null = null;

    try {
      worker = new Worker(new URL('../lib/ml/triage.worker.ts', import.meta.url), {
        type: 'module',
      });

      worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
        if (cancelled) return;
        const msg = event.data;
        if (msg.type === 'progress') {
          setState((prev) => ({ ...prev, progress: msg.pct, stage: msg.stage }));
        } else if (msg.type === 'done') {
          setState({ data: msg.payload, progress: 100, stage: 'Ready', error: null });
        } else if (msg.type === 'error') {
          setState((prev) => ({ ...prev, error: msg.message }));
        }
      };

      worker.onerror = () => {
        // Fallback to in-thread execution if Worker fails in restricted environments
        if (cancelled) return;
        worker?.terminate();
        worker = null;
        window.setTimeout(() => {
          if (cancelled) return;
          try {
            const payload = runDashboardPipeline(20_000, 42);
            setState({ data: payload, progress: 100, stage: 'Ready', error: null });
          } catch (err) {
            setState((prev) => ({
              ...prev,
              error: err instanceof Error ? err.message : String(err),
            }));
          }
        }, 30);
      };

      worker.postMessage({ type: 'run', nSamples: 20_000, seed: 42 });
    } catch {
      window.setTimeout(() => {
        if (cancelled) return;
        const payload = runDashboardPipeline(20_000, 42);
        setState({ data: payload, progress: 100, stage: 'Ready', error: null });
      }, 30);
    }

    return () => {
      cancelled = true;
      worker?.terminate();
    };
  }, []);

  return state;
}
