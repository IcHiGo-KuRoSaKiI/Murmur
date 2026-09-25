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
  | { type: 'import'; data: ArrayBuffer };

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
  | { type: 'error'; message: string };
