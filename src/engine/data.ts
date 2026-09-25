/** Character tokenizer + train/val split + random batch sampling. */
import { Rng } from './rng';

export class CharTokenizer {
  readonly vocab: string[];
  private readonly index = new Map<string, number>();

  constructor(vocab: string[]) {
    this.vocab = vocab;
    vocab.forEach((c, i) => this.index.set(c, i));
  }

  /** Sorted unique characters (by code point) of `text`. */
  static fromText(text: string): CharTokenizer {
    const set = new Set<string>();
    for (const ch of text) set.add(ch);
    const vocab = [...set].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    return new CharTokenizer(vocab);
  }

  get size(): number {
    return this.vocab.length;
  }

  has(ch: string): boolean {
    return this.index.has(ch);
  }

  id(ch: string): number | undefined {
    return this.index.get(ch);
  }

  /** Characters not in the vocabulary are dropped. */
  encode(text: string): Int32Array {
    const out: number[] = [];
    for (const ch of text) {
      const i = this.index.get(ch);
      if (i !== undefined) out.push(i);
    }
    return Int32Array.from(out);
  }

  /** The characters of `text` that survive encoding (for labelling attention maps). */
  keptChars(text: string): string[] {
    const out: string[] = [];
    for (const ch of text) if (this.index.has(ch)) out.push(ch);
    return out;
  }

  decode(ids: ArrayLike<number>): string {
    let s = '';
    for (let i = 0; i < ids.length; i++) s += this.vocab[ids[i]];
    return s;
  }
}

/** Repeat `a` until it has at least `n` tokens (so tiny texts still yield full windows). */
function atLeast(a: Int32Array, n: number): Int32Array {
  if (a.length >= n || a.length === 0) return a;
  const out = new Int32Array(n);
  for (let i = 0; i < n; i++) out[i] = a[i % a.length];
  return out;
}

export interface Split {
  train: Int32Array;
  val: Int32Array;
  /** Raw split sizes before any padding, for display. */
  trainChars: number;
  valChars: number;
}

/** First 90% train, last 10% val. Short splits are tiled up to ctx+1 tokens. */
export function splitData(tokens: Int32Array, ctx: number): Split {
  if (tokens.length < 2) throw new Error('Training text needs at least 2 characters.');
  const n = Math.floor(tokens.length * 0.9);
  const trainRaw = tokens.subarray(0, n);
  let valRaw = tokens.subarray(n);
  const valChars = valRaw.length;
  if (valRaw.length < 2) valRaw = trainRaw; // degenerate: tiny text, validate on train
  return {
    train: atLeast(trainRaw, ctx + 1),
    val: atLeast(valRaw, ctx + 1),
    trainChars: trainRaw.length,
    valChars,
  };
}

/**
 * Fill inputs/targets (B×T each) with random windows of `data`.
 * `offset` lets several micro-batches write into one buffer; returns nothing.
 */
export function sampleBatch(
  data: Int32Array, rng: Rng, B: number, T: number, inputs: Int32Array, targets: Int32Array,
): void {
  const span = data.length - T; // start ∈ [0, span)
  for (let b = 0; b < B; b++) {
    const start = rng.int(span);
    const o = b * T;
    for (let t = 0; t < T; t++) {
      inputs[o + t] = data[start + t];
      targets[o + t] = data[start + t + 1];
    }
  }
}
