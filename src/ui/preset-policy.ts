/** Which size to pick from the device benchmark, and how to say why. */
import type { SizePreset } from '../engine/types';
import type { BenchResult } from './engine-client';
import { fmtRate } from './format';

/** Steps per second below which the tape fills too slowly to be fun to watch. */
export const WATCHABLE_SPS = 8;
const ORDER: SizePreset[] = ['L', 'M', 'S'];

/**
 * The engine recommends the largest preset that trains at all (≥ 2 steps/s).
 * For watching, I want the largest preset that still feels live; fall back to
 * the engine's pick when nothing does.
 */
export function watchablePreset(b: BenchResult): SizePreset {
  for (const p of ORDER) if (b.stepsPerSec[p] >= WATCHABLE_SPS) return p;
  return b.recommended;
}

export function explainPick(b: BenchResult, picked: SizePreset): string {
  const sps = (p: SizePreset) => `${fmtRate(b.stepsPerSec[p])} steps/s`;
  const bigger = ORDER.slice(0, ORDER.indexOf(picked));
  const tooSlow = bigger.filter((p) => b.stepsPerSec[p] < WATCHABLE_SPS);
  let s = `Here ${picked} trains at about ${sps(picked)}, so I picked ${picked}.`;
  if (tooSlow.length) s += ` ${tooSlow.join(' and ')} would run at ${tooSlow.map(sps).join(' and ')}: it trains, but too slowly to watch.`;
  else if (picked === 'L') s += ' You have a fast machine.';
  if (b.stepsPerSec[picked] < WATCHABLE_SPS) s += ' This device is slow; expect to wait a while between snapshots.';
  return s;
}
