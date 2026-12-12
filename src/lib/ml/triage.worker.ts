/// <reference lib="webworker" />

import { N_SAMPLES, RANDOM_SEED } from './data';
import { TriageDashboardData, runDashboardPipeline } from './pipeline';

export type WorkerOutboundMessage =
  | { type: 'progress'; pct: number; stage: string }
  | { type: 'done'; payload: TriageDashboardData }
  | { type: 'error'; message: string };

export type WorkerInboundMessage = {
  type: 'run';
  nSamples?: number;
  seed?: number;
};

self.onmessage = (event: MessageEvent<WorkerInboundMessage>) => {
  if (event.data?.type !== 'run') return;
  try {
    const payload = runDashboardPipeline(
      event.data.nSamples ?? N_SAMPLES,
      event.data.seed ?? RANDOM_SEED,
      (pct, stage) => {
        const msg: WorkerOutboundMessage = { type: 'progress', pct, stage };
        self.postMessage(msg);
      },
    );
    const doneMsg: WorkerOutboundMessage = { type: 'done', payload };
    self.postMessage(doneMsg);
  } catch (err) {
    const errMsg: WorkerOutboundMessage = {
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(errMsg);
  }
};
