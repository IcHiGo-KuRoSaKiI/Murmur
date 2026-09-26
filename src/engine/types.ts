/**
 * Murmur: a tiny GPT that trains live in the browser (phones
 * included) on any text, while you watch and turn knobs.
 *
 * Engine = a TypeScript port of karpathy/llm.c's train_gpt2.c (MIT):
 * character-level GPT-2 (token + position embeddings, pre-LN blocks of
 * causal multi-head attention + GELU MLP, final LN, weight-tied LM head),
 * explicit forward/backward per layer on Float32Arrays, AdamW, gradient
 * clipping. Runs in a Web Worker on the CPU so it works on every phone
 * (WebGPU is missing on many).
 *
 * UI = everything else in src/, talking to the worker ONLY through the
 * messages below.
 */

/** Model shape. vocab is derived from the training text (character-level). */
export interface ModelConfig {
  nLayer: number;
  nHead: number;
  dModel: number;
  /** Context length in characters. */
  ctx: number;
  vocabSize: number;
}

/** Size presets; the worker's benchmark recommends one per device. */
export type SizePreset = 'S' | 'M' | 'L';
export const SIZE_PRESETS: Record<SizePreset, Omit<ModelConfig, 'vocabSize'>> = {
  S: { nLayer: 2, nHead: 4, dModel: 48, ctx: 32 },   // ~50k params  — any phone
  M: { nLayer: 2, nHead: 4, dModel: 64, ctx: 64 },   // ~105k params — mid-range phone
  L: { nLayer: 4, nHead: 4, dModel: 96, ctx: 128 },  // ~450k params — laptops
};

/** Knobs that can change WHILE training runs. */
export interface LiveKnobs {
  learningRate: number;   // AdamW lr, e.g. 1e-3 (UI slider on a log scale)
  batchSize: number;      // sequences per step
  weightDecay: number;    // applied to 2-D weight matrices only
  gradClip: number;       // global-norm clip, protects against lr abuse
}
export const DEFAULT_KNOBS: LiveKnobs = { learningRate: 1e-3, batchSize: 16, weightDecay: 0.01, gradClip: 1 };

export interface SampleSettings { temperature: number; topK: number; length: number }
export const DEFAULT_SAMPLING: SampleSettings = { temperature: 0.8, topK: 0, length: 200 };

// ---------------------------------------------------------------- messages

export type ToWorker =
  /** Build tokenizer from `text` (90/10 train/val split), init weights, reset optimizer. Replies 'ready'. */
  | { type: 'init'; text: string; preset: SizePreset; seed?: number; knobs?: Partial<LiveKnobs> }
  /** Start or pause the training loop (worker trains continuously in small chunks, emitting 'step'). */
  | { type: 'train'; running: boolean }
  /** Live knob changes, applied from the next step. */
  | { type: 'knobs'; knobs: Partial<LiveKnobs> }
  /** Generate text from the current weights (training keeps running around it). */
  | { type: 'sample'; id: number; prompt: string; settings: SampleSettings }
  /** Next-character distribution after `prompt` (top 12 + the rest). */
  | { type: 'probs'; id: number; prompt: string; temperature: number }
  /** Attention weights of every layer/head for `text` (truncated to ctx). */
  | { type: 'attention'; id: number; text: string }
  /** 2-D PCA of the token embedding table. */
  | { type: 'embeddings'; id: number }
  /** Switch a head off (its output zeroed in forward AND backward) or back on. */
  | { type: 'ablate'; layer: number; head: number; off: boolean }
  /** Loss on a fixed validation batch with the current ablations (for "what did switching it off cost?"). */
  | { type: 'evaluate'; id: number }
  /** Time a few steps of each preset on this device; replies 'bench'. Does not disturb a running model. */
  | { type: 'bench' }
  /** Serialise the model (config + vocab + weights, fp16) for download; replies 'exported'. */
  | { type: 'export' }
  | { type: 'import'; data: ArrayBuffer }
  /** One forward pass over `text` recording every intermediate (see ForwardTrace). No training side-effects. */
  | { type: 'trace'; id: number; text: string }
  /**
   * One learning step on `text`, done on a CLONE of the current weights (live model/optimizer untouched):
   * loss, backward, gradient norms, a plain SGD step of size `lr` (default: the current learningRate knob),
   * and the loss again. See LearnTrace.
   */
  | { type: 'learnTrace'; id: number; text: string; lr?: number };

// ------------------------------------------------------ "how it works" traces

/** A matrix as one Float32Array per row (row = character position). Rows of one matrix share a buffer. */
export type Rows = Float32Array[];

export interface HeadTrace {
  /** Query / key / value vectors, T rows × headDim. */
  q: Rows; k: Rows; v: Rows;
  /** Raw attention scores q·kᵀ/√headDim, T × T. Masked (future, col > row) entries are NaN. */
  scores: Rows;
  /** softmax(scores) row-wise, T × T; future entries are exactly 0; each row sums to 1. */
  attn: Rows;
  /** attn·v, T × headDim — the head's output as the model used it (all zeros when `ablated`). */
  out: Rows;
  ablated: boolean;
}

export interface LayerTrace {
  /** LayerNorm 1 of the incoming residual stream x, T × d. */
  ln1: Rows;
  heads: HeadTrace[];
  /** Concatenated head outputs through the output projection (Wo, bias), T × d. */
  attnProj: Rows;
  /** x + attnProj, T × d. */
  resid1: Rows;
  /** LayerNorm 2 of resid1, T × d. */
  ln2: Rows;
  /** MLP hidden layer before GELU (W1·ln2 + b1), T × 4d. */
  mlpPre: Rows;
  /** GELU(mlpPre), T × 4d. */
  mlpAct: Rows;
  /** Second MLP matrix output (W2·mlpAct + b2), T × d. */
  mlpOut: Rows;
  /** resid1 + mlpOut — this layer's output / the next layer's x, T × d. */
  resid2: Rows;
}

export interface ForwardTrace {
  config: ModelConfig;
  /** Characters actually used: unknown chars dropped, truncated to min(ctx, 32). */
  tokens: string[];
  ids: number[];
  /** Token embedding row per position (tied with the LM head), T × d. */
  tokEmb: Rows;
  /** Position embedding row per position, T × d. */
  posEmb: Rows;
  /** tokEmb + posEmb — the residual stream entering layer 0, T × d. */
  x0: Rows;
  layers: LayerTrace[];
  /** Final LayerNorm, T × d. */
  lnf: Rows;
  /** Logits and softmax probabilities at the LAST position (length vocabSize). */
  logits: Float32Array;
  probs: Float32Array;
  /** Top 12 next characters after the last position, and the remaining mass. */
  top: { char: string; p: number }[];
  rest: number;
  /** nextProb[t] = probability the model gave to tokens[t+1] after seeing tokens[0..t]; length T−1. */
  nextProb: number[];
  /** Mean −log(nextProb), or null when T < 2. */
  loss: number | null;
}

export interface GradGroup {
  /** e.g. 'embeddings · token (tied LM head)', 'layer 0 · attention Wq', 'layer 1 · MLP W1', 'final LayerNorm'. */
  name: string;
  /** Layer index, or null for the embeddings and the final LayerNorm. */
  layer: number | null;
  /** Short part name: 'token embedding', 'position embedding', 'LN1', 'Wq', 'Wk', 'Wv', 'Wo', 'LN2', 'W1', 'W2', 'LNf'. */
  part: string;
  /** L2 norm of the gradient over this group's weights AND biases. */
  norm: number;
  params: number;
}

/** A small readable block of one weight matrix: rows = output units, cols = input dims, row-major. */
export interface WeightSlice {
  /** e.g. 'layer 0 · head 0 · Wq' or 'layer 0 · MLP W1'. */
  name: string;
  rows: number;
  cols: number;
  before: Float32Array;
  grad: Float32Array;
  /** before − lr · grad. */
  after: Float32Array;
}

export interface LearnTrace {
  /** Characters used (unknown dropped, truncated to ctx). */
  tokens: string[];
  /** Plain SGD step size that was applied to the clone. */
  lr: number;
  /** lossBefore[t] = −log p(tokens[t+1] | tokens[0..t]) before the step; length T−1. */
  lossBefore: number[];
  meanBefore: number;
  /** Same text, same positions, after the SGD step. */
  lossAfter: number[];
  meanAfter: number;
  /** Gradient norms per parameter group, in forward order (embeddings, layer 0 … L−1, final LN). */
  groups: GradGroup[];
  /** Gradient norm of all groups of each layer (length nLayer). */
  layerNorms: number[];
  embeddingNorm: number;
  finalNorm: number;
  /** Global gradient norm (all parameters). */
  totalNorm: number;
  slices: WeightSlice[];
}

export interface StepStats {
  step: number;
  loss: number;            // training loss of this step (nats/char)
  valLoss?: number;        // every ~50 steps
  tokensSeen: number;
  stepsPerSec: number;     // smoothed
  gradNorm: number;        // before clipping
  learningRate: number;
}

export type FromWorker =
  | { type: 'ready'; config: ModelConfig; vocab: string[]; params: number; knobs: LiveKnobs; trainChars: number; valChars: number }
  | { type: 'step'; stats: StepStats }
  /** Every ~N steps: a short fixed-seed sample, for the "gibberish to words" film strip. */
  | { type: 'snapshot'; step: number; loss: number; text: string }
  | { type: 'sample'; id: number; text: string }
  | { type: 'probs'; id: number; top: { char: string; p: number }[]; rest: number }
  /** attention[layer][head] = row-major T×T (row = query position, causal). */
  | { type: 'attention'; id: number; tokens: string[]; attention: Float32Array[][] }
  | { type: 'embeddings'; id: number; points: { char: string; x: number; y: number }[]; explained: [number, number] }
  | { type: 'evaluate'; id: number; valLoss: number; ablated: [number, number][] }
  | { type: 'bench'; stepsPerSec: Record<SizePreset, number>; recommended: SizePreset }
  | { type: 'exported'; data: ArrayBuffer }
  | { type: 'trace'; id: number; trace: ForwardTrace }
  | { type: 'learnTrace'; id: number; trace: LearnTrace }
  | { type: 'error'; message: string };
