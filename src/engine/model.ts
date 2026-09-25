/**
 * Murmur's tiny character-level GPT: forward, backward, AdamW.
 *
 * Ported from karpathy/llm.c (train_gpt2.c), https://github.com/karpathy/llm.c
 *
 *   MIT License — Copyright (c) 2024 Andrej Karpathy
 *
 *   Permission is hereby granted, free of charge, to any person obtaining a copy
 *   of this software and associated documentation files (the "Software"), to deal
 *   in the Software without restriction, including without limitation the rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:
 *
 *   The above copyright notice and this permission notice shall be included in all
 *   copies or substantial portions of the Software.
 *
 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *   SOFTWARE.
 *
 * Structure follows llm.c's GPT2: the same 16
 * parameter tensors laid out tensor-major in one flat buffer, the same
 * layer order (pre-LN blocks, weight-tied LM head), explicit per-layer
 * backward, AdamW. Adapted to characters, a small learned vocab, gradient
 * accumulation over micro-batches, head ablation and a KV-cached sampler.
 */
import type { ModelConfig } from './types';
import {
  type FArr, type FArrCtor,
  AttnScratch, attentionBackward, attentionForward, encoderBackward, encoderForward, geluBackwardInPlace,
  geluForward, layernormBackward, layernormForward, matmulBackward, matmulForward, matvec,
  softmaxCrossEntropy,
} from './kernels';
import { Rng } from './rng';

const GELU_K = Math.sqrt(2 / Math.PI);

/** The 16 parameter tensors of llm.c, in llm.c's order. */
export const PARAM_NAMES = [
  'wte', 'wpe', 'ln1w', 'ln1b', 'qkvw', 'qkvb', 'attprojw', 'attprojb',
  'ln2w', 'ln2b', 'fcw', 'fcb', 'fcprojw', 'fcprojb', 'lnfw', 'lnfb',
] as const;
export type ParamName = (typeof PARAM_NAMES)[number];

/** 2-D weight matrices get weight decay; biases, LayerNorm gains and biases don't. */
const DECAYED: ReadonlySet<ParamName> = new Set<ParamName>(['wte', 'wpe', 'qkvw', 'attprojw', 'fcw', 'fcprojw']);

export function paramSizes(c: ModelConfig): Record<ParamName, number> {
  const { nLayer: L, dModel: C, ctx, vocabSize: V } = c;
  return {
    wte: V * C, wpe: ctx * C,
    ln1w: L * C, ln1b: L * C,
    qkvw: L * 3 * C * C, qkvb: L * 3 * C,
    attprojw: L * C * C, attprojb: L * C,
    ln2w: L * C, ln2b: L * C,
    fcw: L * 4 * C * C, fcb: L * 4 * C,
    fcprojw: L * C * 4 * C, fcprojb: L * C,
    lnfw: C, lnfb: C,
  };
}

export function countParams(c: ModelConfig): number {
  const s = paramSizes(c);
  let n = 0;
  for (const k of PARAM_NAMES) n += s[k];
  return n;
}

interface LayerViews {
  ln1w: FArr; ln1b: FArr; qkvw: FArr; qkvb: FArr; attprojw: FArr; attprojb: FArr;
  ln2w: FArr; ln2b: FArr; fcw: FArr; fcb: FArr; fcprojw: FArr; fcprojb: FArr;
}
interface Views {
  wte: FArr; wpe: FArr; lnfw: FArr; lnfb: FArr;
  layers: LayerViews[];
  /** Whole-tensor views by name (all layers stacked), for grad checks / inspection. */
  tensors: Record<ParamName, FArr>;
  offsets: Record<ParamName, number>;
}

function makeViews(buf: FArr, c: ModelConfig): Views {
  const sizes = paramSizes(c);
  const tensors = {} as Record<ParamName, FArr>;
  const offsets = {} as Record<ParamName, number>;
  let off = 0;
  for (const k of PARAM_NAMES) {
    tensors[k] = buf.subarray(off, off + sizes[k]);
    offsets[k] = off;
    off += sizes[k];
  }
  const { dModel: C } = c;
  const per = (name: ParamName, l: number, n: number): FArr => tensors[name].subarray(l * n, (l + 1) * n);
  const layers: LayerViews[] = [];
  for (let l = 0; l < c.nLayer; l++) {
    layers.push({
      ln1w: per('ln1w', l, C), ln1b: per('ln1b', l, C),
      qkvw: per('qkvw', l, 3 * C * C), qkvb: per('qkvb', l, 3 * C),
      attprojw: per('attprojw', l, C * C), attprojb: per('attprojb', l, C),
      ln2w: per('ln2w', l, C), ln2b: per('ln2b', l, C),
      fcw: per('fcw', l, 4 * C * C), fcb: per('fcb', l, 4 * C),
      fcprojw: per('fcprojw', l, 4 * C * C), fcprojb: per('fcprojb', l, C),
    });
  }
  return { wte: tensors.wte, wpe: tensors.wpe, lnfw: tensors.lnfw, lnfb: tensors.lnfb, layers, tensors, offsets };
}

interface LayerActs {
  ln1: FArr; ln1Mean: FArr; ln1Rstd: FArr; qkv: FArr; atty: FArr; att: FArr; res2: FArr;
  ln2: FArr; ln2Mean: FArr; ln2Rstd: FArr; fch: FArr; fchTanh: FArr; fchGelu: FArr; res3: FArr;
}

/** Activation + backward scratch buffers for up to `cap` sequences of length ctx. Allocated once. */
export class Acts {
  readonly cap: number;
  readonly encoded: FArr;
  readonly layers: LayerActs[];
  readonly lnf: FArr; readonly lnfMean: FArr; readonly lnfRstd: FArr;
  readonly logits: FArr;
  // backward scratch (reused across layers)
  readonly dres: FArr; readonly dln: FArr; readonly dqkv: FArr; readonly datty: FArr; readonly dfch: FArr;
  readonly sW: FArr; readonly sA: FArr; readonly sB: FArr; readonly attn: AttnScratch;
  readonly inputs: Int32Array; readonly targets: Int32Array;

  constructor(c: ModelConfig, cap: number, F: FArrCtor) {
    const { nLayer: L, nHead: NH, dModel: C, ctx: T, vocabSize: V } = c;
    const BT = cap * T;
    this.cap = cap;
    this.encoded = new F(BT * C);
    this.layers = [];
    for (let l = 0; l < L; l++) {
      this.layers.push({
        ln1: new F(BT * C), ln1Mean: new F(BT), ln1Rstd: new F(BT), qkv: new F(BT * 3 * C),
        atty: new F(BT * C), att: new F(cap * NH * T * T), res2: new F(BT * C),
        ln2: new F(BT * C), ln2Mean: new F(BT), ln2Rstd: new F(BT),
        fch: new F(BT * 4 * C), fchTanh: new F(BT * 4 * C), fchGelu: new F(BT * 4 * C), res3: new F(BT * C),
      });
    }
    this.lnf = new F(BT * C); this.lnfMean = new F(BT); this.lnfRstd = new F(BT);
    this.logits = new F(BT * V);
    this.dres = new F(BT * C); this.dln = new F(BT * C); this.dqkv = new F(BT * 3 * C);
    this.datty = new F(BT * C); this.dfch = new F(BT * 4 * C);
    const wide = Math.max(4 * C, V);
    this.sW = new F(wide * C);
    this.sA = new F(BT * wide);
    this.sB = new F(BT * wide);
    this.attn = new AttnScratch(T, C / NH, F);
    this.inputs = new Int32Array(BT);
    this.targets = new Int32Array(BT);
  }

  /** Floats per sequence of activations (for picking a micro-batch capacity under a memory budget). */
  static floatsPerSeq(c: ModelConfig): number {
    const { nLayer: L, nHead: NH, dModel: C, ctx: T, vocabSize: V } = c;
    const perLayer = T * (C * 7 + 12 * C + 4) + NH * T * T;
    return L * perLayer + T * (C * 7 + V + 2 * Math.max(4 * C, V) + 8 * C);
  }
}

/** KV-cached single-sequence state for fast sampling / next-char probabilities. */
class InferState {
  readonly k: FArr[]; readonly v: FArr[];
  readonly x: FArr; readonly ln: FArr; readonly qkv: FArr; readonly atty: FArr;
  readonly h: FArr; readonly logits: FArr; readonly row: FArr; readonly mean1: FArr; readonly rstd1: FArr;
  constructor(c: ModelConfig, F: FArrCtor) {
    const { nLayer: L, dModel: C, ctx: T, vocabSize: V } = c;
    this.k = []; this.v = [];
    for (let l = 0; l < L; l++) { this.k.push(new F(T * C)); this.v.push(new F(T * C)); }
    this.x = new F(C); this.ln = new F(C); this.qkv = new F(3 * C); this.atty = new F(C);
    this.h = new F(4 * C); this.logits = new F(V); this.row = new F(T);
    this.mean1 = new F(1); this.rstd1 = new F(1);
  }
}

export interface AdamState { beta1: number; beta2: number; eps: number }

export interface GPTOptions {
  seed?: number;
  /** Float32Array (default, fast) or Float64Array (gradient checks). */
  dtype?: FArrCtor;
}

export class GPT {
  readonly config: ModelConfig;
  readonly F: FArrCtor;
  readonly numParams: number;
  readonly params: FArr;
  readonly grads: FArr;
  readonly m: FArr;
  readonly v: FArr;
  readonly p: Views;
  readonly g: Views;
  /** headOff[l * nHead + h] = 1 when the head is ablated. */
  readonly headOff: Uint8Array;
  adam: AdamState = { beta1: 0.9, beta2: 0.99, eps: 1e-8 };
  /** AdamW step counter (for bias correction). */
  t = 0;
  private readonly decayRanges: [number, number, boolean][];
  private acts: Acts | null = null;
  private inferActs: Acts | null = null;
  private infer: InferState | null = null;

  constructor(config: ModelConfig, opts: GPTOptions = {}) {
    if (config.dModel % config.nHead !== 0) throw new Error('dModel must be divisible by nHead');
    this.config = { ...config };
    this.F = opts.dtype ?? Float32Array;
    this.numParams = countParams(config);
    const F = this.F;
    this.params = new F(this.numParams);
    this.grads = new F(this.numParams);
    this.m = new F(this.numParams);
    this.v = new F(this.numParams);
    this.p = makeViews(this.params, config);
    this.g = makeViews(this.grads, config);
    this.headOff = new Uint8Array(config.nLayer * config.nHead);
    const sizes = paramSizes(config);
    this.decayRanges = PARAM_NAMES.map((k) => [this.p.offsets[k], this.p.offsets[k] + sizes[k], DECAYED.has(k)]);
    this.init(opts.seed ?? 1337);
  }

  /** GPT-2 init: N(0, 0.02) weights, residual projections scaled by 1/√(2L), LN = identity. */
  init(seed: number): void {
    const rng = new Rng(seed);
    const T = this.p.tensors;
    const std = 0.02;
    const projStd = std / Math.sqrt(2 * this.config.nLayer);
    const fill = (a: FArr, s: number) => { for (let i = 0; i < a.length; i++) a[i] = rng.normal() * s; };
    fill(T.wte, std); fill(T.wpe, std);
    fill(T.qkvw, std); fill(T.fcw, std);
    fill(T.attprojw, projStd); fill(T.fcprojw, projStd);
    T.ln1w.fill(1); T.ln2w.fill(1); T.lnfw.fill(1);
    T.ln1b.fill(0); T.ln2b.fill(0); T.lnfb.fill(0);
    T.qkvb.fill(0); T.attprojb.fill(0); T.fcb.fill(0); T.fcprojb.fill(0);
    this.resetOptimizer();
  }

  resetOptimizer(): void {
    this.m.fill(0);
    this.v.fill(0);
    this.t = 0;
  }

  /** Training activation buffers with room for at least `cap` sequences. */
  ensureActs(cap: number): Acts {
    if (this.acts === null || this.acts.cap < cap) this.acts = new Acts(this.config, cap, this.F);
    return this.acts;
  }

  get actsCapacity(): number {
    return this.acts?.cap ?? 0;
  }

  setHead(layer: number, head: number, off: boolean): void {
    this.headOff[layer * this.config.nHead + head] = off ? 1 : 0;
  }

  ablatedHeads(): [number, number][] {
    const out: [number, number][] = [];
    for (let i = 0; i < this.headOff.length; i++) {
      if (this.headOff[i]) out.push([Math.floor(i / this.config.nHead), i % this.config.nHead]);
    }
    return out;
  }

  zeroGrad(): void {
    this.grads.fill(0);
  }

  // ------------------------------------------------------------------ forward

  /** Forward pass for B sequences of length T (inputs in acts.inputs). Fills acts.logits. */
  forward(a: Acts, B: number, T: number): void {
    const { nLayer: L, nHead: NH, dModel: C, vocabSize: V } = this.config;
    if (B > a.cap || T > this.config.ctx) throw new Error('batch exceeds activation capacity');
    const BT = B * T;
    const p = this.p;
    encoderForward(a.encoded, a.inputs, p.wte, p.wpe, B, T, C);
    let residual = a.encoded;
    for (let l = 0; l < L; l++) {
      const w = p.layers[l];
      const x = a.layers[l];
      layernormForward(x.ln1, x.ln1Mean, x.ln1Rstd, residual, w.ln1w, w.ln1b, BT, C);
      matmulForward(x.qkv, x.ln1, w.qkvw, w.qkvb, BT, C, 3 * C);
      attentionForward(x.atty, x.att, x.qkv, this.headOff, l * NH, B, T, C, NH, a.attn);
      // res2 = residual + atty·Wprojᵀ + b
      matmulForward(x.res2, x.atty, w.attprojw, w.attprojb, BT, C, C);
      for (let i = 0; i < BT * C; i++) x.res2[i] += residual[i];
      layernormForward(x.ln2, x.ln2Mean, x.ln2Rstd, x.res2, w.ln2w, w.ln2b, BT, C);
      matmulForward(x.fch, x.ln2, w.fcw, w.fcb, BT, C, 4 * C);
      geluForward(x.fchGelu, x.fchTanh, x.fch, BT * 4 * C);
      matmulForward(x.res3, x.fchGelu, w.fcprojw, w.fcprojb, BT, 4 * C, C);
      for (let i = 0; i < BT * C; i++) x.res3[i] += x.res2[i];
      residual = x.res3;
    }
    layernormForward(a.lnf, a.lnfMean, a.lnfRstd, residual, p.lnfw, p.lnfb, BT, C);
    // weight-tied LM head: logits = lnf · wteᵀ
    matmulForward(a.logits, a.lnf, p.wte, null, BT, C, V);
  }

  // ----------------------------------------------------------------- backward

  /**
   * Backward pass; expects acts.logits to already hold dlogits (see softmaxCrossEntropy).
   * ACCUMULATES into this.grads (call zeroGrad() once per optimizer step).
   */
  backward(a: Acts, B: number, T: number): void {
    const { nLayer: L, nHead: NH, dModel: C, vocabSize: V } = this.config;
    const BT = B * T;
    const p = this.p, g = this.g;
    const lastRes = L > 0 ? a.layers[L - 1].res3 : a.encoded;
    // LM head (tied): dlnf = dlogits · wte ; dwte += dlogitsᵀ · lnf
    matmulBackward(a.dln, g.wte, null, a.logits, a.lnf, p.wte, BT, C, V, a.sW, a.sA, a.sB);
    const dres = a.dres;
    dres.fill(0, 0, BT * C);
    layernormBackward(dres, g.lnfw, g.lnfb, a.dln, lastRes, p.lnfw, a.lnfMean, a.lnfRstd, BT, C);

    for (let l = L - 1; l >= 0; l--) {
      const w = p.layers[l], dw = g.layers[l], x = a.layers[l];
      const residual = l === 0 ? a.encoded : a.layers[l - 1].res3;
      // res3 = res2 + fcproj(gelu(fc(ln2(res2))))   — dres is d(res3) here
      matmulBackward(a.dfch, dw.fcprojw, dw.fcprojb, dres, x.fchGelu, w.fcprojw, BT, 4 * C, C, a.sW, a.sA, a.sB);
      geluBackwardInPlace(a.dfch, x.fch, x.fchTanh, BT * 4 * C);
      matmulBackward(a.dln, dw.fcw, dw.fcb, a.dfch, x.ln2, w.fcw, BT, C, 4 * C, a.sW, a.sA, a.sB);
      layernormBackward(dres, dw.ln2w, dw.ln2b, a.dln, x.res2, w.ln2w, x.ln2Mean, x.ln2Rstd, BT, C);
      // res2 = residual + attproj(attn(qkv(ln1(residual))))   — dres is d(res2) here
      matmulBackward(a.datty, dw.attprojw, dw.attprojb, dres, x.atty, w.attprojw, BT, C, C, a.sW, a.sA, a.sB);
      a.dqkv.fill(0, 0, BT * 3 * C);
      attentionBackward(a.dqkv, a.datty, x.qkv, x.att, this.headOff, l * NH, B, T, C, NH, a.attn);
      matmulBackward(a.dln, dw.qkvw, dw.qkvb, a.dqkv, x.ln1, w.qkvw, BT, C, 3 * C, a.sW, a.sA, a.sB);
      layernormBackward(dres, dw.ln1w, dw.ln1b, a.dln, residual, w.ln1w, x.ln1Mean, x.ln1Rstd, BT, C);
    }
    // tied embedding: the encoder's gradient adds to the LM head's
    encoderBackward(g.wte, g.wpe, dres, a.inputs, B, T, C);
  }

  /**
   * One micro-batch: forward, fused softmax/CE (+ dlogits scaled by `dscale`), backward.
   * Returns the SUM of per-token losses. Gradients accumulate.
   */
  forwardBackward(a: Acts, B: number, T: number, dscale: number): number {
    this.forward(a, B, T);
    const loss = softmaxCrossEntropy(a.logits, a.targets, B * T, this.config.vocabSize, dscale);
    this.backward(a, B, T);
    return loss;
  }

  /** Forward only: SUM of per-token losses for inputs/targets already in `a`. */
  lossSum(a: Acts, B: number, T: number): number {
    this.forward(a, B, T);
    return softmaxCrossEntropy(a.logits, a.targets, B * T, this.config.vocabSize, 0);
  }

  /** Global L2 norm of the gradient. */
  gradNorm(): number {
    const g = this.grads;
    let s = 0;
    for (let i = 0; i < g.length; i++) s += g[i] * g[i];
    return Math.sqrt(s);
  }

  /**
   * AdamW update (llm.c's gpt2_update) with global-norm clipping.
   * Weight decay only on 2-D weight matrices. Returns the PRE-clip grad norm.
   */
  update(lr: number, weightDecay: number, gradClip: number): number {
    const norm = this.gradNorm();
    const gscale = gradClip > 0 && norm > gradClip ? gradClip / norm : 1;
    this.t += 1;
    const { beta1, beta2, eps } = this.adam;
    const bc1 = 1 - Math.pow(beta1, this.t);
    const bc2 = 1 - Math.pow(beta2, this.t);
    const P = this.params, G = this.grads, M = this.m, Vv = this.v;
    for (const [s, e, decay] of this.decayRanges) {
      const wd = decay ? weightDecay : 0;
      for (let i = s; i < e; i++) {
        const g = G[i] * gscale;
        const m = beta1 * M[i] + (1 - beta1) * g;
        const v = beta2 * Vv[i] + (1 - beta2) * g * g;
        M[i] = m;
        Vv[i] = v;
        const mh = m / bc1;
        const vh = v / bc2;
        P[i] -= lr * (mh / (Math.sqrt(vh) + eps) + wd * P[i]);
      }
    }
    return norm;
  }

  // ---------------------------------------------------------------- inference

  private inferState(): InferState {
    if (this.infer === null) this.infer = new InferState(this.config, this.F);
    return this.infer;
  }

  /**
   * Run one token at position `pos` through the network using the KV cache
   * (positions < pos must already be cached). Leaves logits in the returned array.
   */
  stepToken(tok: number, pos: number): FArr {
    const s = this.inferState();
    const { nLayer: L, nHead: NH, dModel: C, vocabSize: V } = this.config;
    const hs = C / NH;
    const scale = 1 / Math.sqrt(hs);
    const p = this.p;
    const x = s.x;
    for (let i = 0; i < C; i++) x[i] = p.wte[tok * C + i] + p.wpe[pos * C + i];
    const one = s.mean1, rstd = s.rstd1;
    for (let l = 0; l < L; l++) {
      const w = p.layers[l];
      layernormForward(s.ln, one, rstd, x, w.ln1w, w.ln1b, 1, C);
      matvec(s.qkv, w.qkvw, s.ln, w.qkvb, 3 * C, C);
      const K = s.k[l], Vc = s.v[l];
      for (let i = 0; i < C; i++) { K[pos * C + i] = s.qkv[C + i]; Vc[pos * C + i] = s.qkv[2 * C + i]; }
      for (let h = 0; h < NH; h++) {
        const o = h * hs;
        if (this.headOff[l * NH + h]) { for (let i = 0; i < hs; i++) s.atty[o + i] = 0; continue; }
        let maxv = -Infinity;
        const att = s.row;
        for (let t2 = 0; t2 <= pos; t2++) {
          let d = 0;
          for (let i = 0; i < hs; i++) d += s.qkv[o + i] * K[t2 * C + o + i];
          d *= scale;
          att[t2] = d;
          if (d > maxv) maxv = d;
        }
        let sum = 0;
        for (let t2 = 0; t2 <= pos; t2++) { const e = Math.exp(att[t2] - maxv); att[t2] = e; sum += e; }
        const inv = 1 / sum;
        for (let i = 0; i < hs; i++) s.atty[o + i] = 0;
        for (let t2 = 0; t2 <= pos; t2++) {
          const pr = att[t2] * inv;
          for (let i = 0; i < hs; i++) s.atty[o + i] += pr * Vc[t2 * C + o + i];
        }
      }
      matvec(s.ln, w.attprojw, s.atty, w.attprojb, C, C);
      for (let i = 0; i < C; i++) x[i] += s.ln[i];
      layernormForward(s.ln, one, rstd, x, w.ln2w, w.ln2b, 1, C);
      matvec(s.h, w.fcw, s.ln, w.fcb, 4 * C, C);
      for (let i = 0; i < 4 * C; i++) {
        const v = s.h[i];
        s.h[i] = 0.5 * v * (2 - 2 / (Math.exp(2 * GELU_K * (v + 0.044715 * v * v * v)) + 1));
      }
      matvec(s.ln, w.fcprojw, s.h, w.fcprojb, C, 4 * C);
      for (let i = 0; i < C; i++) x[i] += s.ln[i];
    }
    layernormForward(s.ln, one, rstd, x, p.lnfw, p.lnfb, 1, C);
    matvec(s.logits, p.wte, s.ln, null, V, C);
    return s.logits;
  }

  /** Feed `tokens` (≤ ctx) from position 0; returns logits after the last one. */
  prefill(tokens: ArrayLike<number>): FArr {
    if (tokens.length === 0 || tokens.length > this.config.ctx) throw new Error('prefill length out of range');
    let out: FArr | null = null;
    for (let i = 0; i < tokens.length; i++) out = this.stepToken(tokens[i], i);
    return out as FArr;
  }

  /**
   * Autoregressive sampling with temperature + top-k (topK ≤ 0 = off, temperature ≤ 0 = greedy).
   * `prompt` must be non-empty token ids. When the window fills, the last ctx/2
   * tokens are re-prefilled (positions are absolute), so cost stays ~O(1) per char.
   */
  generate(prompt: ArrayLike<number>, length: number, temperature: number, topK: number, rng: Rng): number[] {
    const ctx = this.config.ctx;
    const hist: number[] = Array.from(prompt);
    if (hist.length === 0) throw new Error('empty prompt');
    let win = hist.slice(-ctx);
    let logits = this.prefill(win);
    let pos = win.length;
    const out: number[] = [];
    for (let n = 0; n < length; n++) {
      const next = this.sampleFrom(logits, temperature, topK, rng);
      out.push(next);
      hist.push(next);
      if (pos >= ctx) {
        win = hist.slice(-Math.max(1, ctx >> 1));
        logits = this.prefill(win);
        pos = win.length;
      } else {
        logits = this.stepToken(next, pos);
        pos++;
      }
    }
    return out;
  }

  private sortIdx: Int32Array | null = null;
  private probBuf: Float64Array | null = null;

  /** Indices of logits sorted descending (scratch, valid until the next call). */
  private sortedIndices(logits: FArr): Int32Array {
    const V = this.config.vocabSize;
    if (this.sortIdx === null) this.sortIdx = new Int32Array(V);
    const idx = this.sortIdx;
    for (let i = 0; i < V; i++) idx[i] = i;
    idx.sort((a, b) => logits[b] - logits[a] || a - b);
    return idx;
  }

  sampleFrom(logits: FArr, temperature: number, topK: number, rng: Rng): number {
    const V = this.config.vocabSize;
    if (temperature <= 0) {
      let best = 0;
      for (let i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
      return best;
    }
    const idx = this.sortedIndices(logits);
    const k = topK > 0 ? Math.min(topK, V) : V;
    if (this.probBuf === null) this.probBuf = new Float64Array(V);
    const pr = this.probBuf;
    const maxv = logits[idx[0]];
    let sum = 0;
    for (let j = 0; j < k; j++) { const e = Math.exp((logits[idx[j]] - maxv) / temperature); pr[j] = e; sum += e; }
    let r = rng.next() * sum;
    for (let j = 0; j < k; j++) { r -= pr[j]; if (r <= 0) return idx[j]; }
    return idx[k - 1];
  }

  /** Softmax(logits / temperature) after the prompt, as a fresh Float64Array of length V. */
  nextProbs(prompt: ArrayLike<number>, temperature: number): Float64Array {
    const V = this.config.vocabSize;
    const win = Array.from(prompt).slice(-this.config.ctx);
    const logits = this.prefill(win);
    const temp = temperature > 0 ? temperature : 1e-6;
    let maxv = -Infinity;
    for (let i = 0; i < V; i++) if (logits[i] > maxv) maxv = logits[i];
    const out = new Float64Array(V);
    let sum = 0;
    for (let i = 0; i < V; i++) { out[i] = Math.exp((logits[i] - maxv) / temp); sum += out[i]; }
    for (let i = 0; i < V; i++) out[i] /= sum;
    return out;
  }

  /** Batched forward on one sequence (≤ ctx tokens); returns the activations (logits + att). */
  forwardOne(tokens: ArrayLike<number>): Acts {
    if (this.inferActs === null) this.inferActs = new Acts(this.config, 1, this.F);
    const a = this.inferActs;
    const T = tokens.length;
    if (T === 0 || T > this.config.ctx) throw new Error('sequence length out of range');
    for (let i = 0; i < T; i++) a.inputs[i] = tokens[i];
    this.forward(a, 1, T);
    return a;
  }

  /** attention[layer][head] = T×T row-major causal probabilities for `tokens`. */
  attention(tokens: ArrayLike<number>): Float32Array[][] {
    const a = this.forwardOne(tokens);
    const { nLayer: L, nHead: NH } = this.config;
    const T = tokens.length;
    const out: Float32Array[][] = [];
    for (let l = 0; l < L; l++) {
      const heads: Float32Array[] = [];
      for (let h = 0; h < NH; h++) heads.push(Float32Array.from(a.layers[l].att.subarray(h * T * T, (h + 1) * T * T)));
      out.push(heads);
    }
    return out;
  }

  /**
   * 2-D PCA of the token embedding table (power iteration with deflation).
   * Returns V×2 coordinates and the explained-variance ratio of each component.
   */
  embeddingPCA(): { xy: Float64Array; explained: [number, number] } {
    const { dModel: C, vocabSize: V } = this.config;
    const E = this.p.wte;
    const mean = new Float64Array(C);
    for (let v = 0; v < V; v++) for (let i = 0; i < C; i++) mean[i] += E[v * C + i];
    for (let i = 0; i < C; i++) mean[i] /= V;
    const X = new Float64Array(V * C);
    for (let v = 0; v < V; v++) for (let i = 0; i < C; i++) X[v * C + i] = E[v * C + i] - mean[i];
    const cov = new Float64Array(C * C);
    for (let v = 0; v < V; v++) {
      const r = v * C;
      for (let i = 0; i < C; i++) {
        const xi = X[r + i];
        for (let j = i; j < C; j++) cov[i * C + j] += xi * X[r + j];
      }
    }
    const denom = Math.max(1, V - 1);
    for (let i = 0; i < C; i++) for (let j = i; j < C; j++) { cov[i * C + j] /= denom; cov[j * C + i] = cov[i * C + j]; }
    let total = 0;
    for (let i = 0; i < C; i++) total += cov[i * C + i];

    const rng = new Rng(7);
    const comps: Float64Array[] = [];
    const eig: number[] = [];
    const tmp = new Float64Array(C);
    for (let c = 0; c < 2; c++) {
      const u = new Float64Array(C);
      for (let i = 0; i < C; i++) u[i] = rng.normal();
      let lambda = 0;
      for (let it = 0; it < 300; it++) {
        for (let i = 0; i < C; i++) {
          let s = 0;
          for (let j = 0; j < C; j++) s += cov[i * C + j] * u[j];
          tmp[i] = s;
        }
        for (const prev of comps) { // deflate: stay orthogonal to earlier components
          let d = 0;
          for (let i = 0; i < C; i++) d += tmp[i] * prev[i];
          for (let i = 0; i < C; i++) tmp[i] -= d * prev[i];
        }
        let n = 0;
        for (let i = 0; i < C; i++) n += tmp[i] * tmp[i];
        n = Math.sqrt(n);
        if (n < 1e-30) { lambda = 0; break; }
        let diff = 0;
        for (let i = 0; i < C; i++) { const nv = tmp[i] / n; diff += Math.abs(nv - u[i]); u[i] = nv; }
        lambda = n;
        if (diff < 1e-10) break;
      }
      comps.push(u);
      eig.push(lambda);
    }
    const xy = new Float64Array(V * 2);
    for (let v = 0; v < V; v++) {
      for (let c = 0; c < 2; c++) {
        let s = 0;
        for (let i = 0; i < C; i++) s += X[v * C + i] * comps[c][i];
        xy[v * 2 + c] = s;
      }
    }
    const ex: [number, number] = total > 0 ? [eig[0] / total, eig[1] / total] : [0, 0];
    return { xy, explained: ex };
  }
}
