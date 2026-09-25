/** Device benchmark: steps/s of each size preset at batch 16 on throwaway models. */
import { SIZE_PRESETS, type SizePreset } from './types';
import { Trainer } from './trainer';

export const BENCH_TARGET_SPS = 2;
const PRESETS: SizePreset[] = ['S', 'M', 'L'];

/** Time optimizer steps of `preset` for ~budgetMs (≥ minSteps timed steps, after 1 warm-up step). */
export function benchPreset(preset: SizePreset, vocabSize: number, budgetMs = 700, minSteps = 2): number {
  const tr = Trainer.synthetic(preset, vocabSize);
  tr.trainStep(); // warm-up: JIT + buffers
  const t0 = performance.now();
  let n = 0;
  let dt = 0;
  do {
    tr.trainStep();
    n++;
    dt = performance.now() - t0;
  } while (n < minSteps || dt < budgetMs);
  return (n * 1000) / dt;
}

/** Largest preset reaching the target, else 'S'. */
export function recommend(sps: Record<SizePreset, number>, target = BENCH_TARGET_SPS): SizePreset {
  let best: SizePreset = 'S';
  for (const p of PRESETS) if (sps[p] >= target) best = p;
  return best;
}

/** Runs all presets, yielding between them via `yieldFn` so the caller stays responsive. */
export async function benchAll(
  vocabSize: number, yieldFn: () => Promise<void>, budgetMs = 700,
): Promise<{ stepsPerSec: Record<SizePreset, number>; recommended: SizePreset }> {
  const sps = { S: 0, M: 0, L: 0 } as Record<SizePreset, number>;
  for (const p of PRESETS) {
    await yieldFn();
    // A much slower device would spend many seconds on the bigger presets: estimate those instead.
    const smaller: SizePreset | null = p === 'M' ? 'S' : p === 'L' ? 'M' : null;
    const estimate = smaller ? sps[smaller] / flopsRatio(smaller, p) : Infinity;
    sps[p] = estimate < BENCH_TARGET_SPS / 8 ? estimate : benchPreset(p, vocabSize, budgetMs);
  }
  return { stepsPerSec: sps, recommended: recommend(sps) };
}

/** Rough compute ratio between two presets (for estimating hopeless cases). */
function flopsRatio(a: SizePreset, b: SizePreset): number {
  const f = (p: SizePreset) => {
    const { nLayer: L, dModel: C, ctx: T } = SIZE_PRESETS[p];
    return T * (L * (12 * C * C + 2 * T * C));
  };
  return f(b) / f(a);
}
