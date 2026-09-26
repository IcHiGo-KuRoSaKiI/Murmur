/**
 * "How it works" traces, computed from the REAL model:
 *  - traceForward: one forward pass with every intermediate (no side-effects:
 *    it only uses the model's private single-sequence activation buffers).
 *  - learnTrace: loss → backward → plain SGD step → loss again, on a CLONE of
 *    the weights, so the live model and its optimizer are never touched.
 */
import type { ForwardTrace, GradGroup, HeadTrace, LayerTrace, LearnTrace, Rows, WeightSlice } from './types';
import type { CharTokenizer } from './data';
import { GPT } from './model';
import { type FArr, matmulForward, softmaxCrossEntropy } from './kernels';

export const TRACE_MAX_T = 32;

/** Copy a T×w block (row stride `stride`, starting at `off`, column offset `col`) into Float32 rows sharing one buffer. */
function rows(src: FArr, T: number, w: number, stride: number, col = 0, off = 0): Rows {
  const buf = new Float32Array(T * w);
  const out: Rows = [];
  for (let t = 0; t < T; t++) {
    const s = off + t * stride + col;
    for (let i = 0; i < w; i++) buf[t * w + i] = src[s + i];
    out.push(buf.subarray(t * w, (t + 1) * w));
  }
  return out;
}

function softmaxRow(logits: FArr, off: number, V: number): Float64Array {
  let maxv = -Infinity;
  for (let i = 0; i < V; i++) if (logits[off + i] > maxv) maxv = logits[off + i];
  const p = new Float64Array(V);
  let sum = 0;
  for (let i = 0; i < V; i++) { p[i] = Math.exp(logits[off + i] - maxv); sum += p[i]; }
  for (let i = 0; i < V; i++) p[i] /= sum;
  return p;
}

/** Encode `text`, dropping unknown characters, keeping at most `maxT` tokens. */
function encodeTrunc(tok: CharTokenizer, text: string, maxT: number): { chars: string[]; ids: number[] } {
  const chars = tok.keptChars(text).slice(0, maxT);
  return { chars, ids: chars.map((c) => tok.id(c) as number) };
}

export function traceForward(model: GPT, tok: CharTokenizer, text: string): ForwardTrace {
  const cfg = model.config;
  const { nLayer: L, nHead: NH, dModel: C, vocabSize: V } = cfg;
  const hd = C / NH;
  const scale = 1 / Math.sqrt(hd);
  const { chars, ids } = encodeTrunc(tok, text, Math.min(cfg.ctx, TRACE_MAX_T));
  const T = ids.length;
  if (T === 0) throw new Error('No characters of this text are in the model\'s vocabulary.');
  const a = model.forwardOne(ids);
  const p = model.p;

  const tokEmb: Rows = [], posEmb: Rows = [];
  {
    const tb = new Float32Array(T * C), pb = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < C; i++) { tb[t * C + i] = p.wte[ids[t] * C + i]; pb[t * C + i] = p.wpe[t * C + i]; }
      tokEmb.push(tb.subarray(t * C, (t + 1) * C));
      posEmb.push(pb.subarray(t * C, (t + 1) * C));
    }
  }
  const x0 = rows(a.encoded, T, C, C);
  const tmp = new model.F(T * C);
  const layers: LayerTrace[] = [];
  for (let l = 0; l < L; l++) {
    const x = a.layers[l];
    const w = p.layers[l];
    const heads: HeadTrace[] = [];
    for (let h = 0; h < NH; h++) {
      const q = rows(x.qkv, T, hd, 3 * C, h * hd);
      const k = rows(x.qkv, T, hd, 3 * C, C + h * hd);
      const v = rows(x.qkv, T, hd, 3 * C, 2 * C + h * hd);
      const sb = new Float32Array(T * T);
      const scores: Rows = [];
      for (let t = 0; t < T; t++) {
        for (let t2 = 0; t2 < T; t2++) {
          if (t2 > t) { sb[t * T + t2] = NaN; continue; }
          let d = 0;
          for (let i = 0; i < hd; i++) d += q[t][i] * k[t2][i];
          sb[t * T + t2] = d * scale;
        }
        scores.push(sb.subarray(t * T, (t + 1) * T));
      }
      heads.push({
        q, k, v, scores,
        attn: rows(x.att, T, T, T, 0, h * T * T),
        out: rows(x.atty, T, hd, C, h * hd),
        ablated: model.headOff[l * NH + h] === 1,
      });
    }
    // attention projection and MLP output, recomputed with the forward pass's own kernel
    matmulForward(tmp, x.atty, w.attprojw, w.attprojb, T, C, C);
    const attnProj = rows(tmp, T, C, C);
    matmulForward(tmp, x.fchGelu, w.fcprojw, w.fcprojb, T, 4 * C, C);
    const mlpOut = rows(tmp, T, C, C);
    layers.push({
      ln1: rows(x.ln1, T, C, C), heads, attnProj, resid1: rows(x.res2, T, C, C),
      ln2: rows(x.ln2, T, C, C), mlpPre: rows(x.fch, T, 4 * C, 4 * C), mlpAct: rows(x.fchGelu, T, 4 * C, 4 * C),
      mlpOut, resid2: rows(x.res3, T, C, C),
    });
  }
  const lnf = rows(a.lnf, T, C, C);
  const logits = Float32Array.from(a.logits.subarray((T - 1) * V, T * V));
  const probs64 = softmaxRow(a.logits, (T - 1) * V, V);
  const probs = Float32Array.from(probs64);
  const order = Array.from(probs64.keys()).sort((i, j) => probs64[j] - probs64[i]).slice(0, 12);
  const top = order.map((i) => ({ char: tok.vocab[i], p: probs64[i] }));
  const rest = Math.max(0, 1 - top.reduce((s, x) => s + x.p, 0));
  const nextProb: number[] = [];
  for (let t = 0; t + 1 < T; t++) nextProb.push(softmaxRow(a.logits, t * V, V)[ids[t + 1]]);
  const loss = nextProb.length ? nextProb.reduce((s, x) => s - Math.log(x), 0) / nextProb.length : null;
  return { config: { ...cfg }, tokens: chars, ids, tokEmb, posEmb, x0, layers, lnf, logits, probs, top, rest, nextProb, loss };
}

/** Every distinct ArrayBuffer inside a trace (for a zero-copy postMessage transfer list). */
export function traceBuffers(value: unknown): ArrayBuffer[] {
  const seen = new Set<ArrayBuffer>();
  const walk = (v: unknown): void => {
    if (ArrayBuffer.isView(v)) { seen.add(v.buffer as ArrayBuffer); return; }
    if (Array.isArray(v)) { for (const x of v) walk(x); return; }
    if (v && typeof v === 'object') for (const x of Object.values(v)) walk(x);
  };
  walk(value);
  return [...seen];
}

// ------------------------------------------------------------------ learning

interface GroupDef { name: string; layer: number | null; part: string; ranges: [number, number][] }

/** Parameter groups (index ranges into the flat parameter buffer), in forward order. */
export function gradGroups(model: GPT): GroupDef[] {
  const { nLayer: L, dModel: C } = model.config;
  const o = model.p.offsets;
  const T = model.p.tensors;
  const defs: GroupDef[] = [
    { name: 'embeddings · token (tied LM head)', layer: null, part: 'token embedding', ranges: [[o.wte, o.wte + T.wte.length]] },
    { name: 'embeddings · position', layer: null, part: 'position embedding', ranges: [[o.wpe, o.wpe + T.wpe.length]] },
  ];
  const per = (name: 'ln1w' | 'ln1b' | 'qkvw' | 'qkvb' | 'attprojw' | 'attprojb' | 'ln2w' | 'ln2b' | 'fcw' | 'fcb' | 'fcprojw' | 'fcprojb', l: number, n: number, from = 0, len = n): [number, number] =>
    [o[name] + l * n + from, o[name] + l * n + from + len];
  for (let l = 0; l < L; l++) {
    const g = (part: string, label: string, ranges: [number, number][]) =>
      defs.push({ name: `layer ${l} · ${label}`, layer: l, part, ranges });
    g('LN1', 'LayerNorm 1', [per('ln1w', l, C), per('ln1b', l, C)]);
    // qkvw rows: [0,C) → q, [C,2C) → k, [2C,3C) → v; each row has C inputs
    g('Wq', 'attention Wq', [per('qkvw', l, 3 * C * C, 0, C * C), per('qkvb', l, 3 * C, 0, C)]);
    g('Wk', 'attention Wk', [per('qkvw', l, 3 * C * C, C * C, C * C), per('qkvb', l, 3 * C, C, C)]);
    g('Wv', 'attention Wv', [per('qkvw', l, 3 * C * C, 2 * C * C, C * C), per('qkvb', l, 3 * C, 2 * C, C)]);
    g('Wo', 'attention Wo', [per('attprojw', l, C * C), per('attprojb', l, C)]);
    g('LN2', 'LayerNorm 2', [per('ln2w', l, C), per('ln2b', l, C)]);
    g('W1', 'MLP W1', [per('fcw', l, 4 * C * C), per('fcb', l, 4 * C)]);
    g('W2', 'MLP W2', [per('fcprojw', l, 4 * C * C), per('fcprojb', l, C)]);
  }
  defs.push({ name: 'final LayerNorm', layer: null, part: 'LNf', ranges: [[o.lnfw, o.lnfw + C], [o.lnfb, o.lnfb + C]] });
  return defs;
}

export function groupNorms(model: GPT): GradGroup[] {
  const G = model.grads;
  return gradGroups(model).map((d) => {
    let s = 0, n = 0;
    for (const [a, b] of d.ranges) { for (let i = a; i < b; i++) s += G[i] * G[i]; n += b - a; }
    return { name: d.name, layer: d.layer, part: d.part, norm: Math.sqrt(s), params: n };
  });
}

let clone: GPT | null = null;

/** Reusable scratch model with the same config (weights copied in per request). */
function scratchClone(model: GPT): GPT {
  const c = model.config;
  const same = clone !== null && clone.F === model.F &&
    clone.config.nLayer === c.nLayer && clone.config.nHead === c.nHead && clone.config.dModel === c.dModel &&
    clone.config.ctx === c.ctx && clone.config.vocabSize === c.vocabSize;
  if (!same) clone = new GPT(c, { dtype: model.F });
  const m = clone as GPT;
  m.params.set(model.params);
  m.headOff.set(model.headOff);
  return m;
}

/** Per-position −log p(next) for tokens already in acts (n predictions); forward included. */
function positionLosses(m: GPT, n: number): number[] {
  const a = m.ensureActs(1);
  m.forward(a, 1, n);
  const V = m.config.vocabSize;
  const out: number[] = [];
  for (let t = 0; t < n; t++) out.push(-Math.log(softmaxRow(a.logits, t * V, V)[a.targets[t]]));
  return out;
}

const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;

export function learnTrace(model: GPT, tok: CharTokenizer, text: string, lr: number): LearnTrace {
  const cfg = model.config;
  const { nLayer: L, nHead: NH, dModel: C } = cfg;
  const { chars, ids } = encodeTrunc(tok, text, cfg.ctx);
  if (ids.length < 2) throw new Error('Need at least 2 known characters to learn from.');
  if (!(Number.isFinite(lr) && lr >= 0)) throw new Error('lr must be a non-negative number');
  const m = scratchClone(model);
  const n = ids.length - 1;
  const a = m.ensureActs(1);
  for (let t = 0; t < n; t++) { a.inputs[t] = ids[t]; a.targets[t] = ids[t + 1]; }

  const lossBefore = positionLosses(m, n); // forward; logits hold the logits
  m.zeroGrad();
  softmaxCrossEntropy(a.logits, a.targets, n, cfg.vocabSize, 1 / n); // logits → dlogits (mean loss)
  m.backward(a, 1, n);

  const groups = groupNorms(m);
  const layerNorms = new Array<number>(L).fill(0);
  let emb = 0, fin = 0;
  for (const g of groups) {
    if (g.layer !== null) layerNorms[g.layer] += g.norm * g.norm;
    else if (g.part === 'LNf') fin += g.norm * g.norm;
    else emb += g.norm * g.norm;
  }
  const totalNorm = m.gradNorm();

  // readable 8×8 slices: layer-0 head-0 Wq (rows = q units of head 0) and layer-0 MLP W1
  const hd = C / NH;
  const slice = (name: string, base: number, rowsN: number, colsN: number): WeightSlice => {
    const before = new Float32Array(rowsN * colsN), grad = new Float32Array(rowsN * colsN), after = new Float32Array(rowsN * colsN);
    for (let r = 0; r < rowsN; r++) for (let c = 0; c < colsN; c++) {
      const i = base + r * C + c;
      before[r * colsN + c] = m.params[i];
      grad[r * colsN + c] = m.grads[i];
      after[r * colsN + c] = m.params[i] - lr * m.grads[i];
    }
    return { name, rows: rowsN, cols: colsN, before, grad, after };
  };
  const slices = [
    slice('layer 0 · head 0 · Wq', m.p.offsets.qkvw, Math.min(8, hd), Math.min(8, C)),
    slice('layer 0 · MLP W1', m.p.offsets.fcw, 8, Math.min(8, C)),
  ];

  // plain SGD on the clone
  const P = m.params, G = m.grads;
  for (let i = 0; i < P.length; i++) P[i] -= lr * G[i];
  const lossAfter = positionLosses(m, n);

  return {
    tokens: chars, lr,
    lossBefore, meanBefore: mean(lossBefore), lossAfter, meanAfter: mean(lossAfter),
    groups, layerNorms: layerNorms.map(Math.sqrt), embeddingNorm: Math.sqrt(emb), finalNorm: Math.sqrt(fin), totalNorm,
    slices,
  };
}
