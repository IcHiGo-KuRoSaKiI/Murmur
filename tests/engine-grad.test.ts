import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GPT, PARAM_NAMES, type ParamName } from '../src/engine/model';
import {
  AttnScratch, attentionBackward, attentionBackwardRef, attentionForward, attentionForwardRef, gemmNT, gemmNTJS,
} from '../src/engine/kernels';
import { setWasmGemm, wasmGemmAvailable } from '../src/engine/wasm-gemm';
import { Rng } from '../src/engine/rng';
import type { ModelConfig } from '../src/engine/types';

const TINY: ModelConfig = { nLayer: 2, nHead: 2, dModel: 8, ctx: 6, vocabSize: 7 };
const B = 2, T = 6;

/** A tiny model with every parameter perturbed (so LN gains ≠ 1, biases ≠ 0, …). */
function tinyModel(dtype: Float32ArrayConstructor | Float64ArrayConstructor, seed = 3): GPT {
  const m = new GPT(TINY, { seed, dtype });
  const rng = new Rng(seed + 100);
  for (let i = 0; i < m.params.length; i++) m.params[i] += rng.normal() * 0.3;
  return m;
}

function batch(m: GPT, seed = 5) {
  const a = m.ensureActs(B);
  const rng = new Rng(seed);
  for (let i = 0; i < B * T; i++) { a.inputs[i] = rng.int(TINY.vocabSize); a.targets[i] = rng.int(TINY.vocabSize); }
  return a;
}

function meanLoss(m: GPT): number {
  const a = batch(m);
  return m.lossSum(a, B, T) / (B * T);
}

function analyticGrads(m: GPT): void {
  const a = batch(m);
  m.zeroGrad();
  m.forwardBackward(a, B, T, 1 / (B * T));
}

/** Central-difference check of up to `per` entries of every parameter group. */
function gradCheck(m: GPT, per = 16): Record<ParamName, number> {
  analyticGrads(m);
  const rng = new Rng(11);
  const eps = 1e-5;
  const out = {} as Record<ParamName, number>;
  for (const name of PARAM_NAMES) {
    const P = m.p.tensors[name], G = m.g.tensors[name];
    const idx = P.length <= per ? [...Array(P.length).keys()] : Array.from({ length: per }, () => rng.int(P.length));
    let diff = 0, na = 0, nn = 0;
    for (const i of idx) {
      const orig = P[i];
      P[i] = orig + eps; const lp = meanLoss(m);
      P[i] = orig - eps; const lm = meanLoss(m);
      P[i] = orig;
      const num = (lp - lm) / (2 * eps);
      const ana = G[i];
      diff += (num - ana) ** 2; na += ana * ana; nn += num * num;
    }
    out[name] = Math.sqrt(diff) / Math.max(Math.sqrt(na), Math.sqrt(nn), 1e-12);
  }
  return out;
}

test('gradient check: every parameter group vs central differences (Float64)', () => {
  const m = tinyModel(Float64Array);
  const rel = gradCheck(m);
  console.log('grad-check relative error per group:', Object.fromEntries(Object.entries(rel).map(([k, v]) => [k, v.toExponential(2)])));
  for (const name of PARAM_NAMES) assert.ok(rel[name] < 1e-2, `${name}: rel err ${rel[name]}`);
  // it is a real check: every group has a non-trivial gradient
  for (const name of PARAM_NAMES) {
    const g = m.g.tensors[name];
    assert.ok(g.some((x) => Math.abs(x) > 1e-8), `${name} gradient is all zero`);
  }
});

test('gradient check with a head ablated', () => {
  const m = tinyModel(Float64Array, 9);
  m.setHead(1, 0, true);
  const rel = gradCheck(m);
  console.log('grad-check (L1H0 off):', Object.fromEntries(Object.entries(rel).map(([k, v]) => [k, v.toExponential(2)])));
  for (const name of PARAM_NAMES) assert.ok(rel[name] < 1e-2, `${name}: rel err ${rel[name]}`);
});

test('Float32 (WASM SIMD path) gradients match Float64 gradients', () => {
  const m64 = tinyModel(Float64Array, 21);
  const m32 = new GPT(TINY, { dtype: Float32Array });
  m32.params.set(m64.params); // rounds to f32
  m64.params.set(m32.params); // identical weights
  analyticGrads(m64);
  analyticGrads(m32);
  for (const name of PARAM_NAMES) {
    const a = m64.g.tensors[name], b = m32.g.tensors[name];
    let d = 0, n = 0;
    for (let i = 0; i < a.length; i++) { d += (a[i] - b[i]) ** 2; n += a[i] * a[i]; }
    const rel = Math.sqrt(d) / Math.max(Math.sqrt(n), 1e-12);
    assert.ok(rel < 1e-3, `${name}: f32 vs f64 rel ${rel}`);
  }
});

test('WASM SIMD gemm matches the JS kernel on ragged shapes', () => {
  if (!wasmGemmAvailable()) { console.log('WASM SIMD unavailable: skipped'); return; }
  const rng = new Rng(1);
  for (const [M, N, K] of [[8, 8, 8], [13, 7, 12], [64, 65, 48], [5, 4, 4], [3, 9, 16], [36, 20, 7]]) {
    const A = Float32Array.from({ length: M * K }, () => rng.normal());
    const Bm = Float32Array.from({ length: N * K }, () => rng.normal());
    const bias = Float32Array.from({ length: N }, () => rng.normal());
    for (const [useBias, acc] of [[false, false], [true, false], [false, true]] as const) {
      const init = Float32Array.from({ length: M * N }, () => rng.normal());
      const o1 = init.slice(), o2 = init.slice();
      gemmNT(o1, A, Bm, useBias ? bias : null, M, N, K, acc);
      gemmNTJS(o2, A, Bm, useBias ? bias : null, M, N, K, acc);
      for (let i = 0; i < M * N; i++) assert.ok(Math.abs(o1[i] - o2[i]) < 1e-4 * (1 + Math.abs(o2[i])), `${M}x${N}x${K} [${i}]`);
    }
  }
});

test('matmul-form attention equals the llm.c reference loop (forward + backward)', () => {
  const rng = new Rng(2);
  const Bb = 2, Tt = 7, C = 12, NH = 3;
  const qkv = Float64Array.from({ length: Bb * Tt * 3 * C }, () => rng.normal());
  const dout = Float64Array.from({ length: Bb * Tt * C }, () => rng.normal());
  const off = new Uint8Array([0, 1, 0]);
  const o1 = new Float64Array(Bb * Tt * C), o2 = new Float64Array(Bb * Tt * C);
  const a1 = new Float64Array(Bb * NH * Tt * Tt), a2 = new Float64Array(Bb * NH * Tt * Tt);
  const S = new AttnScratch(Tt, C / NH, Float64Array);
  attentionForward(o1, a1, qkv, off, 0, Bb, Tt, C, NH, S);
  attentionForwardRef(o2, a2, qkv, off, 0, Bb, Tt, C, NH);
  for (let i = 0; i < o1.length; i++) assert.ok(Math.abs(o1[i] - o2[i]) < 1e-12);
  for (let i = 0; i < a1.length; i++) assert.ok(Math.abs(a1[i] - a2[i]) < 1e-12);
  const d1 = new Float64Array(qkv.length), d2 = new Float64Array(qkv.length);
  attentionBackward(d1, dout, qkv, a1, off, 0, Bb, Tt, C, NH, S);
  attentionBackwardRef(d2, dout, qkv, a2, off, 0, Bb, Tt, C, NH, new Float64Array(Tt));
  for (let i = 0; i < d1.length; i++) assert.ok(Math.abs(d1[i] - d2[i]) < 1e-12, `dqkv[${i}]`);
});

test('training step is the same with the WASM kernel on and off', () => {
  if (!wasmGemmAvailable()) return;
  const run = () => {
    const m = tinyModel(Float32Array, 4);
    analyticGrads(m);
    return Float64Array.from(m.grads);
  };
  const g1 = run();
  setWasmGemm(false);
  const g2 = run();
  setWasmGemm(true);
  let d = 0, n = 0;
  for (let i = 0; i < g1.length; i++) { d += (g1[i] - g2[i]) ** 2; n += g2[i] ** 2; }
  assert.ok(Math.sqrt(d / n) < 1e-4);
});
