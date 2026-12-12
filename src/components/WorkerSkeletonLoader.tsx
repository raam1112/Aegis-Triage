import React from 'react';
import { motion } from 'motion/react';
import { Activity } from 'lucide-react';

interface WorkerSkeletonLoaderProps {
  progress: number;
  stage: string;
}

export const WorkerSkeletonLoader: React.FC<WorkerSkeletonLoaderProps> = ({ progress, stage }) => {
  return (
    <div className="min-h-screen flex items-center justify-center px-4 sm:px-6 py-24">
      <div className="max-w-2xl w-full space-y-6">
        <div className="glass-panel-strong rounded-3xl p-6 sm:p-8 space-y-5">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-400 to-violet-500 flex items-center justify-center text-slate-950">
                <Activity className="w-5 h-5" />
              </div>
              <div>
                <h1 className="text-lg font-bold tracking-tight">
                  Aegis Triage
                </h1>
                <p className="text-xs font-mono text-slate-500 dark:text-slate-400">
                  Uncertainty-Aware Clinical Triage &amp; Subgroup Audit · n = 20,000
                </p>
              </div>
            </div>
            <span className="font-mono text-sm font-bold text-cyan-500 dark:text-cyan-300 tabular-nums">
              {progress}%
            </span>
          </div>

          {/* Animated Progress Bar */}
          <div className="h-2.5 rounded-full bg-slate-200 dark:bg-slate-800/90 overflow-hidden">
            <motion.div
              className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-sky-400 to-violet-500"
              initial={{ width: '5%' }}
              animate={{ width: `${Math.max(6, progress)}%` }}
              transition={{ type: 'spring', stiffness: 120, damping: 22 }}
            />
          </div>

          <div className="text-xs font-mono text-slate-600 dark:text-slate-300">{stage}</div>

          {/* Shimmer Skeleton Cards */}
          <div className="grid grid-cols-3 gap-3 pt-2">
            {[0, 1, 2].map((i) => (
              <div
                key={i}
                className="h-20 rounded-2xl border border-slate-300/40 dark:border-slate-800 shimmer-bar"
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
