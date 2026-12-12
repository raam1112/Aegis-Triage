# Does the Model Know What It Doesn't Know?

An interactive, offline-capable web dashboard exploring **probability calibration**, **split & group-conditional (Mondrian) conformal prediction**, and **cost-optimal abstention** in a 3-class medical triage classifier. All synthetic data generation, training, calibration, conformal scoring, and cost sweeps execute deterministically (`seed = 42`, `n = 20,000`) inside an in-browser Web Worker—no backend and no API keys required.

## Quick Start

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

## Run Unit Tests & Typechecks

```bash
# Run pure TypeScript ML & conformal invariant unit tests
npx tsx --test src/lib/ml/pipeline.test.ts

# Typecheck and production build
npm run lint
npm run build
```

## Architecture

- `src/lib/ml/` — Deterministic PRNG (`seed = 42`), synthetic triage generator with documented MCAR/MNAR missingness and protected-attribute exclusion assertion (`age_band`, `sex` never enter model features), leakage-guarded `50 / 15 / 15 / 20` stratified split, Multinomial Logistic Regression, deliberately overconfident Histogram Gradient Boosted Trees, Temperature Scaling (NLL minimisation on `val`), One-vs-Rest Isotonic Regression (PAV on `val`), manual finite-sample Split & Mondrian Conformal Prediction (`ceil((n + 1)(1 - alpha)) / n`), 95% Wilson CIs, 15-bin ECE & Brier, Web Worker (`triage.worker.ts`), and 60fps client evaluators (`clientEval.ts`).
- `src/hooks/` — `useTriageWorker`, `useTheme`, `useElementSize` (`ResizeObserver`), `useScrollSpy`.
- `src/components/` — Eight distinct interactive sections (`HeroSection`, `ProblemSection`, `PipelineSection`, `CalibrationLabSection`, `ConformalStudioSection`, `SubgroupAuditSection`, `AbstentionConsoleSection`, `DecisionMemoSection`) plus `TopNav`, `AmbientBackground`, `AnimatedNumber`, and `WorkerSkeletonLoader`.
