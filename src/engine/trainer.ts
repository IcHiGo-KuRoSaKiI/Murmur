/**
 * Platform-agnostic training driver: tokenizer + data + model + optimizer knobs.
 * A step of `batchSize` sequences is split into micro-batches (gradient
 * accumulation — mathematically the same step) so a caller can yield between
 * them; the worker uses this to stay responsive on slow phones.
 */
import { DEFAULT_KNOBS, SIZE_PRESETS, type LiveKnobs, type ModelConfig, type SizePreset } from './types';
import { CharTokenizer, sampleBatch, splitData, type Split } from './data';
import { Acts, GPT } from './model';
import { Rng } from './rng';

export const VAL_SEQS = 16;
/** Activation memory budget (floats) that bounds the micro-batch capacity. */
const ACT_BUDGET_FLOATS = 6_000_000;

export interface StepResult {
  step: number;
  loss: number;
  gradNorm: number;
  learningRate: number;
  tokensSeen: number;
}

export function sanitizeKnobs(base: LiveKnobs, k: Partial<LiveKnobs> | undefined): LiveKnobs {
  const out = { ...base };
  if (!k) return out;
  const fin = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
  if (fin(k.learningRate) && k.learningRate > 0) out.learningRate = Math.min(k.learningRate, 1);
  if (fin(k.batchSize)) out.batchSize = Math.max(1, Math.min(256, Math.round(k.batchSize)));
  if (fin(k.weightDecay) && k.weightDecay >= 0) out.weightDecay = k.weightDecay;
  if (fin(k.gradClip) && k.gradClip >= 0) out.gradClip = k.gradClip; // 0 = no clipping
  return out;
}

export function configFor(preset: SizePreset, vocabSize: number): ModelConfig {
  return { ...SIZE_PRESETS[preset], vocabSize };
}

export class Trainer {
  readonly model: GPT;
  readonly tok: CharTokenizer;
  readonly split: Split | null;
  knobs: LiveKnobs;
  step = 0;
  tokensSeen = 0;
  /** Max sequences per micro-batch (activation buffers are sized for this). */
  readonly microCap: number;
  /** Current micro-batch size (≤ microCap); the worker lowers it on slow devices. */
  micro: number;
  /** Sequences processed by the most recent microStep(). */
  lastMicro = 0;
  private readonly rng: Rng;
  private readonly valIn: Int32Array;
  private readonly valTg: Int32Array;
  private pend: { done: number; B: number; lossSum: number } | null = null;
  private acts: Acts;

  constructor(model: GPT, tok: CharTokenizer, text: string | null, seed: number, knobs?: Partial<LiveKnobs>) {
    if (tok.size !== model.config.vocabSize) throw new Error('tokenizer / model vocab mismatch');
    this.model = model;
    this.tok = tok;
    this.knobs = sanitizeKnobs(DEFAULT_KNOBS, knobs);
    this.rng = new Rng(seed ^ 0x5bd1e995);
    const T = model.config.ctx;
    this.split = text !== null ? splitData(tok.encode(text), T) : null;
    const perSeq = Acts.floatsPerSeq(model.config);
    this.microCap = Math.max(1, Math.min(16, Math.floor(ACT_BUDGET_FLOATS / perSeq)));
    this.micro = this.microCap;
    this.acts = model.ensureActs(this.microCap);
    // fixed validation batch
    this.valIn = new Int32Array(VAL_SEQS * T);
    this.valTg = new Int32Array(VAL_SEQS * T);
    if (this.split) sampleBatch(this.split.val, new Rng(seed ^ 0x9e3779b9), VAL_SEQS, T, this.valIn, this.valTg);
  }

  /** Fresh model on `text` with a size preset. */
  static create(text: string, preset: SizePreset, seed = 1337, knobs?: Partial<LiveKnobs>): Trainer {
    const tok = CharTokenizer.fromText(text);
    if (tok.size === 0) throw new Error('Training text is empty.');
    const model = new GPT(configFor(preset, tok.size), { seed });
    return new Trainer(model, tok, text, seed, knobs);
  }

  /** Throwaway trainer on random text over `vocabSize` symbols (benchmarks). */
  static synthetic(preset: SizePreset, vocabSize: number, seed = 1): Trainer {
    const V = Math.max(2, vocabSize);
    const rng = new Rng(seed);
    const chars: string[] = [];
    const ctx = SIZE_PRESETS[preset].ctx;
    for (let i = 0; i < Math.max(4000, ctx * 40); i++) chars.push(String.fromCharCode(0x100 + (i < V ? i : rng.int(V))));
    return Trainer.create(chars.join(''), preset, seed, { batchSize: 16 });
  }

  get canTrain(): boolean {
    return this.split !== null && this.split.train.length > this.model.config.ctx;
  }

  get stepInProgress(): boolean {
    return this.pend !== null;
  }

  setMicro(n: number): void {
    this.micro = Math.max(1, Math.min(this.microCap, Math.floor(n)));
  }

  /** Drop a half-accumulated step (e.g. after re-init). */
  abortStep(): void {
    this.pend = null;
  }

  /** Run one micro-batch. Returns the step result when it completes an optimizer step, else null. */
  microStep(): StepResult | null {
    if (!this.split) throw new Error('No training text loaded.');
    const m = this.model;
    const T = m.config.ctx;
    if (this.pend === null) {
      this.pend = { done: 0, B: this.knobs.batchSize, lossSum: 0 };
      m.zeroGrad();
    }
    const pend = this.pend;
    const n = Math.min(this.micro, pend.B - pend.done);
    this.lastMicro = n;
    const a = this.acts;
    sampleBatch(this.split.train, this.rng, n, T, a.inputs, a.targets);
    pend.lossSum += m.forwardBackward(a, n, T, 1 / (pend.B * T));
    pend.done += n;
    if (pend.done < pend.B) return null;
    this.pend = null;
    const { learningRate, weightDecay, gradClip } = this.knobs;
    const gradNorm = m.update(learningRate, weightDecay, gradClip);
    this.step++;
    this.tokensSeen += pend.B * T;
    return { step: this.step, loss: pend.lossSum / (pend.B * T), gradNorm, learningRate, tokensSeen: this.tokensSeen };
  }

  /** A whole optimizer step, synchronously. */
  trainStep(): StepResult {
    for (;;) {
      const r = this.microStep();
      if (r) return r;
    }
  }

  /** Validation-batch sequences [from, from+n) → summed loss. For chunked evaluation. */
  valChunk(from: number, n: number): number {
    const T = this.model.config.ctx;
    const a = this.acts;
    const cnt = Math.min(n, this.microCap, VAL_SEQS - from);
    a.inputs.set(this.valIn.subarray(from * T, (from + cnt) * T));
    a.targets.set(this.valTg.subarray(from * T, (from + cnt) * T));
    return this.model.lossSum(a, cnt, T);
  }

  /** Mean loss on the fixed validation batch (current ablations apply). */
  evaluate(): number {
    if (!this.split) throw new Error('No training text loaded.');
    const T = this.model.config.ctx;
    let sum = 0;
    for (let i = 0; i < VAL_SEQS; i += this.microCap) sum += this.valChunk(i, this.microCap);
    return sum / (VAL_SEQS * T);
  }

  /** Encode a prompt; if nothing survives, fall back to "\n" (or token 0). */
  promptTokens(prompt: string): number[] {
    const ids = Array.from(this.tok.encode(prompt));
    if (ids.length > 0) return ids;
    return [this.tok.id('\n') ?? 0];
  }

  sample(prompt: string, length: number, temperature: number, topK: number, seed: number): string {
    const ids = this.model.generate(this.promptTokens(prompt), Math.max(0, Math.floor(length)), temperature, topK, new Rng(seed));
    return this.tok.decode(ids);
  }
}
