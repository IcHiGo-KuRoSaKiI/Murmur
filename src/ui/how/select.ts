/** Picking what to show: an interesting neuron, what a head seems to do. */
import type { ForwardView } from './types';

/** The MLP neuron (in the last layer) whose activation varies most across the sentence: it clearly "responds" to something. */
export function interestingNeuron(fwd: ForwardView): { layer: number; index: number } {
  const layer = fwd.nLayer - 1;
  const L = fwd.layers[layer];
  const T = fwd.tokens.length;
  const N = L.mlpAct.length / Math.max(1, T);
  let best = 0, bestVar = -1;
  for (let n = 0; n < N; n++) {
    let mean = 0; for (let t = 0; t < T; t++) mean += L.mlpAct[t * N + n]; mean /= T;
    let v = 0; for (let t = 0; t < T; t++) { const d = L.mlpAct[t * N + n] - mean; v += d * d; }
    if (v > bestVar) { bestVar = v; best = n; }
  }
  return { layer, index: best };
}

/** A one-line reading of a head's habit from where each position puts most of its weight. */
export function headHabit(fwd: ForwardView, layer: number, head: number): string {
  const T = fwd.tokens.length;
  const A = fwd.layers[layer]?.heads[head]?.attn;
  if (!A || T < 3) return '';
  let self = 0, prev = 0, first = 0, space = 0, same = 0, far = 0;
  for (let i = 1; i < T; i++) {
    let bj = 0, bw = -1;
    for (let j = 0; j <= i; j++) if (A[i * T + j] > bw) { bw = A[i * T + j]; bj = j; }
    if (bj === i) self++;
    else if (bj === i - 1) prev++;
    else if (bj === 0) first++;
    else if (fwd.tokens[bj] === ' ') space++;
    else if (fwd.tokens[bj] === fwd.tokens[i]) same++;
    else far++;
  }
  const n = T - 1;
  const top = [
    ['mostly looks at itself', self], ['mostly the previous character', prev], ['mostly the first character', first],
    ['mostly the last space (start of the word)', space], ['the same letter, earlier', same], ['something further back', far],
  ].sort((a, b) => (b[1] as number) - (a[1] as number))[0];
  const share = Math.round(((top[1] as number) / n) * 100);
  return `${top[0]} (${share}% of positions)`;
}

/** Row `t` of a T×n matrix. */
export function row(m: Float32Array, t: number, n: number): Float32Array { return m.subarray(t * n, (t + 1) * n); }

/** Top-k indices of a vector by value. */
export function topK(v: ArrayLike<number>, k: number): number[] {
  return Array.from({ length: v.length }, (_, i) => i).sort((a, b) => v[b] - v[a]).slice(0, k);
}
