/**
 * A tiny, seeded GPT forward pass in plain TypeScript — the same arithmetic as
 * the real engine (LayerNorm, causal multi-head attention, GELU MLP, residuals,
 * tied output) on made-up weights. It exists only so the chapter can show real
 * shapes and real math before a model has been built. Every screen that uses
 * it is labelled "illustrative".
 */
import type { ForwardView, HeadView, LayerView, LearnView, WeightSlice } from './types';

const C = 8, NHEAD = 2, HD = 4, NLAYER = 2, MLP = 4 * C;

function rng(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return (s % 100000) / 100000; };
}
function gauss(r: () => number, scale: number): number {
  return scale * (r() + r() + r() + r() - 2) * 1.2;
}
function matrix(r: () => number, rows: number, cols: number, scale: number): Float32Array {
  const m = new Float32Array(rows * cols);
  for (let i = 0; i < m.length; i++) m[i] = gauss(r, scale);
  return m;
}

function layerNorm(x: Float32Array, T: number, n: number, g: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(T * n);
  for (let t = 0; t < T; t++) {
    let mean = 0; for (let i = 0; i < n; i++) mean += x[t * n + i]; mean /= n;
    let v = 0; for (let i = 0; i < n; i++) { const d = x[t * n + i] - mean; v += d * d; } v /= n;
    const inv = 1 / Math.sqrt(v + 1e-5);
    for (let i = 0; i < n; i++) out[t * n + i] = (x[t * n + i] - mean) * inv * g[i] + b[i];
  }
  return out;
}
/** out[T×cols] = x[T×rows] · w[rows×cols] + b */
function linear(x: Float32Array, T: number, rows: number, w: Float32Array, cols: number, b?: Float32Array): Float32Array {
  const out = new Float32Array(T * cols);
  for (let t = 0; t < T; t++) for (let c = 0; c < cols; c++) {
    let s = b ? b[c] : 0;
    for (let r = 0; r < rows; r++) s += x[t * rows + r] * w[r * cols + c];
    out[t * cols + c] = s;
  }
  return out;
}
export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}
function softmaxRow(scores: Float32Array, i: number, T: number): void {
  let max = -Infinity;
  for (let j = 0; j <= i; j++) if (scores[i * T + j] > max) max = scores[i * T + j];
  let sum = 0;
  for (let j = 0; j <= i; j++) { const e = Math.exp(scores[i * T + j] - max); scores[i * T + j] = e; sum += e; }
  for (let j = 0; j <= i; j++) scores[i * T + j] /= sum;
}

export function miniForward(text: string, seed = 7): ForwardView {
  const tokens = [...text];
  const T = tokens.length;
  const vocab = [...new Set(tokens)].sort();
  const V = vocab.length;
  const ids = tokens.map((ch) => vocab.indexOf(ch));
  const r = rng(seed);
  const wte = matrix(r, V, C, 0.6), wpe = matrix(r, 32, C, 0.3);
  const tokEmb = new Float32Array(T * C), posEmb = new Float32Array(T * C), x0 = new Float32Array(T * C);
  for (let t = 0; t < T; t++) for (let c = 0; c < C; c++) {
    tokEmb[t * C + c] = wte[ids[t] * C + c]; posEmb[t * C + c] = wpe[t * C + c]; x0[t * C + c] = tokEmb[t * C + c] + posEmb[t * C + c];
  }
  const ones = new Float32Array(C).fill(1), zeros = new Float32Array(C);
  let x = x0;
  const layers: LayerView[] = [];
  for (let l = 0; l < NLAYER; l++) {
    const ln1 = layerNorm(x, T, C, ones, zeros);
    const qkv = linear(ln1, T, C, matrix(r, C, 3 * C, 0.5), 3 * C);
    const heads: HeadView[] = [];
    const concat = new Float32Array(T * C);
    for (let hh = 0; hh < NHEAD; hh++) {
      const q = new Float32Array(T * HD), k = new Float32Array(T * HD), v = new Float32Array(T * HD);
      for (let t = 0; t < T; t++) for (let d = 0; d < HD; d++) {
        q[t * HD + d] = qkv[t * 3 * C + hh * HD + d];
        k[t * HD + d] = qkv[t * 3 * C + C + hh * HD + d];
        v[t * HD + d] = qkv[t * 3 * C + 2 * C + hh * HD + d];
      }
      const scores = new Float32Array(T * T).fill(NaN);
      const attn = new Float32Array(T * T);
      for (let i = 0; i < T; i++) {
        for (let j = 0; j <= i; j++) {
          let s = 0; for (let d = 0; d < HD; d++) s += q[i * HD + d] * k[j * HD + d];
          scores[i * T + j] = s / Math.sqrt(HD); attn[i * T + j] = scores[i * T + j];
        }
        softmaxRow(attn, i, T);
      }
      const out = new Float32Array(T * HD);
      for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) for (let d = 0; d < HD; d++) out[i * HD + d] += attn[i * T + j] * v[j * HD + d];
      for (let t = 0; t < T; t++) for (let d = 0; d < HD; d++) concat[t * C + hh * HD + d] = out[t * HD + d];
      heads.push({ q, k, v, scores, attn, out, ablated: false });
    }
    const attnProj = linear(concat, T, C, matrix(r, C, C, 0.4), C);
    const resid1 = new Float32Array(T * C); for (let i = 0; i < resid1.length; i++) resid1[i] = x[i] + attnProj[i];
    const ln2 = layerNorm(resid1, T, C, ones, zeros);
    const mlpPre = linear(ln2, T, C, matrix(r, C, MLP, 0.5), MLP, matrix(r, 1, MLP, 0.2));
    const mlpAct = new Float32Array(mlpPre.length); for (let i = 0; i < mlpPre.length; i++) mlpAct[i] = gelu(mlpPre[i]);
    const mlpOut = linear(mlpAct, T, MLP, matrix(r, MLP, C, 0.25), C);
    const resid2 = new Float32Array(T * C); for (let i = 0; i < resid2.length; i++) resid2[i] = resid1[i] + mlpOut[i];
    layers.push({ ln1, heads, attnProj, resid1, ln2, mlpPre, mlpAct, mlpOut, resid2 });
    x = resid2;
  }
  const lnf = layerNorm(x, T, C, ones, zeros);
  // tied output: logits = lnf · wteᵀ
  const probsAt = (t: number): Float32Array => {
    const logits = new Float32Array(V);
    for (let vI = 0; vI < V; vI++) { let s = 0; for (let c = 0; c < C; c++) s += lnf[t * C + c] * wte[vI * C + c]; logits[vI] = s; }
    const max = Math.max(...logits); let sum = 0;
    for (let vI = 0; vI < V; vI++) { logits[vI] = Math.exp(logits[vI] - max); sum += logits[vI]; }
    for (let vI = 0; vI < V; vI++) logits[vI] /= sum;
    return logits;
  };
  const nextChar: string[] = [], pNext: number[] = [];
  for (let t = 0; t + 1 < T; t++) { nextChar.push(tokens[t + 1]); pNext.push(probsAt(t)[ids[t + 1]]); }
  const probsLast = probsAt(T - 1);
  const top = Array.from(probsLast, (p, i) => ({ char: vocab[i], p })).sort((a, b) => b.p - a.p).slice(0, 12);
  const loss = pNext.length ? pNext.reduce((a, p) => a - Math.log(Math.max(1e-9, p)), 0) / pNext.length : null;
  return {
    source: 'illustrative', tokens, ids, vocab, C, nHead: NHEAD, hd: HD, nLayer: NLAYER, tokEmb, posEmb, x0, layers, lnf,
    probsLast, top, nextChar, pNext, loss,
  };
}

/** Illustrative learning step built on the mini forward pass. The surprises are real for the mini model; gradients are made up in shape and size. */
export function miniLearn(fwd: ForwardView, lr = 0.1, seed = 11): LearnView {
  const r = rng(seed);
  const lossBefore = fwd.pNext.map((p) => -Math.log(Math.max(1e-6, p)));
  const shrink = lr <= 0.2 ? 0.85 : 1.25; // a sensible step helps; an oversized one overshoots
  const lossAfter = lossBefore.map((x) => x * shrink * (0.9 + r() * 0.2));
  const mean = (a: number[]) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);
  const parts = ['LN1', 'Wq', 'Wk', 'Wv', 'Wo', 'LN2', 'W1', 'W2'];
  const groups: LearnView['groups'] = [
    { name: 'embeddings · token (tied LM head)', layer: null, part: 'token embedding', norm: 0.3 + r() * 0.2, params: fwd.vocab.length * C },
    { name: 'embeddings · position', layer: null, part: 'position embedding', norm: 0.1 + r() * 0.1, params: 32 * C },
  ];
  for (let l = 0; l < fwd.nLayer; l++) for (const part of parts) groups.push({ name: `layer ${l} · ${part}`, layer: l, part, norm: 0.05 + r() * 0.5, params: C * C });
  groups.push({ name: 'final LayerNorm', layer: null, part: 'LNf', norm: 0.15 + r() * 0.1, params: 2 * C });
  const layerNorms = Array.from({ length: fwd.nLayer }, (_, l) => Math.sqrt(groups.filter((g) => g.layer === l).reduce((s, g) => s + g.norm * g.norm, 0)));
  const before = matrix(r, 8, 8, 0.5), grad = matrix(r, 8, 8, 0.8);
  const after = new Float32Array(64); for (let i = 0; i < 64; i++) after[i] = before[i] - lr * grad[i];
  const slice: WeightSlice = { name: 'layer 0 · MLP W1', rows: 8, cols: 8, before, grad, after };
  return {
    source: 'illustrative', tokens: fwd.tokens, nextChar: fwd.nextChar, lr, lossBefore, lossAfter, meanBefore: mean(lossBefore), meanAfter: mean(lossAfter),
    groups, layerNorms, embeddingNorm: Math.hypot(groups[0].norm, groups[1].norm), finalNorm: groups[groups.length - 1].norm,
    totalNorm: Math.sqrt(groups.reduce((s, g) => s + g.norm * g.norm, 0)), slices: [slice], slice,
  };
}
