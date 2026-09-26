/**
 * View models for the "How it actually works" chapter. Matrices are flat,
 * row-major Float32Arrays: "T×C" means row t = character position t.
 * Filled from the engine's ForwardTrace / LearnTrace (adapter.ts), or from
 * the illustrative mini model (mini-model.ts) when no real model exists yet.
 */

export interface HeadView {
  q: Float32Array;      // T×hd
  k: Float32Array;      // T×hd
  v: Float32Array;      // T×hd
  scores: Float32Array; // T×T, q·k/√hd; future (j>i) is NaN
  attn: Float32Array;   // T×T softmax rows; future exactly 0
  out: Float32Array;    // T×hd, Σ_j attn[i][j]·v[j]
  ablated: boolean;
}

export interface LayerView {
  ln1: Float32Array;      // T×C
  heads: HeadView[];
  attnProj: Float32Array; // T×C
  resid1: Float32Array;   // T×C
  ln2: Float32Array;      // T×C
  mlpPre: Float32Array;   // T×4C
  mlpAct: Float32Array;   // T×4C (after GELU)
  mlpOut: Float32Array;   // T×C
  resid2: Float32Array;   // T×C
}

export interface ForwardView {
  source: 'model' | 'illustrative';
  tokens: string[];
  ids: number[];
  vocab: string[];
  C: number;
  nHead: number;
  hd: number;
  nLayer: number;
  tokEmb: Float32Array; // T×C
  posEmb: Float32Array; // T×C
  x0: Float32Array;     // T×C
  layers: LayerView[];
  lnf: Float32Array;    // T×C
  probsLast: Float32Array; // V, next character after the last position
  top: { char: string; p: number }[];
  /** For positions 0..T-2: the character that actually came next and the probability the model gave it. */
  nextChar: string[];
  pNext: number[];
  loss: number | null;
}

export interface WeightSlice {
  name: string;
  rows: number;
  cols: number;
  before: Float32Array;
  grad: Float32Array;
  after: Float32Array; // before − lr·grad
}

export interface GradGroup { name: string; layer: number | null; part: string; norm: number; params: number }

export interface LearnView {
  source: 'model' | 'illustrative';
  tokens: string[];
  nextChar: string[];
  lr: number;
  lossBefore: number[]; // per position, −log p(true next)
  lossAfter: number[];
  meanBefore: number;
  meanAfter: number;
  groups: GradGroup[];
  layerNorms: number[];
  embeddingNorm: number;
  finalNorm: number;
  totalNorm: number;
  slices: WeightSlice[];
  /** The slice the chapter draws (an MLP W1 corner when available). */
  slice: WeightSlice;
}
