/**
 * Layer kernels (forward + backward) for Murmur's tiny GPT.
 *
 * Ported from karpathy/llm.c (train_gpt2.c), adapted to TypeScript and to
 * character-level training. Original work:
 *
 *   MIT License — Copyright (c) 2024 Andrej Karpathy
 *   https://github.com/karpathy/llm.c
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
 * Differences from llm.c (all numerically equivalent):
 *  - matmuls are one register-tiled (4×4) "A·Bᵀ" kernel (WASM SIMD when
 *    available, scalar JS otherwise); the backward pass
 *    transposes operands into scratch so every inner loop is a contiguous dot.
 *  - attention backward uses the O(T) softmax-Jacobian identity
 *    dpre = att ⊙ (datt − Σ att·datt) instead of llm.c's O(T²) double loop.
 *  - GELU backward uses sech² = 1 − tanh² (no cosh overflow).
 *  - per-head ablation mask: an off head writes zeros and passes no gradient.
 *
 * Every kernel is generic over Float32Array | Float64Array so the gradient
 * check can run the exact same code in double precision.
 */

import { gemmNTWasm } from './wasm-gemm';

export type FArr = Float32Array | Float64Array;
export type FArrCtor = Float32ArrayConstructor | Float64ArrayConstructor;

/**
 * out[m, n] = base + Σ_k A[m, k] · B[n, k]   (A: M×K, B: N×K, both row-major)
 * base = out[m, n] when `acc`, else bias[n] (or 0 when bias is null).
 * 4×4 register tiles: 8 loads feed 16 multiply-adds per k.
 */
export function gemmNT(
  out: FArr, A: FArr, B: FArr, bias: FArr | null,
  M: number, N: number, K: number, acc: boolean,
): void {
  // Fast path: WASM SIMD does the full 4×4 tiles, JS finishes the ragged edges.
  const tiled =
    out instanceof Float32Array && A instanceof Float32Array && B instanceof Float32Array &&
    (bias === null || bias instanceof Float32Array) &&
    gemmNTWasm(out, A, B, bias, M, N, K, acc);
  gemmNTJS(out, A, B, bias, M, N, K, acc, tiled);
}

/** Scalar JS kernel. When `tilesDone`, only the ragged right/bottom edges are computed. */
export function gemmNTJS(
  out: FArr, A: FArr, B: FArr, bias: FArr | null,
  M: number, N: number, K: number, acc: boolean, tilesDone = false,
): void {
  const M4 = M - (M % 4);
  const N4 = N - (N % 4);
  for (let m = 0; m < M4; m += 4) {
    const a0 = m * K, a1 = a0 + K, a2 = a1 + K, a3 = a2 + K;
    const o0 = m * N, o1 = o0 + N, o2 = o1 + N, o3 = o2 + N;
    for (let n = tilesDone ? N4 : 0; n < N4; n += 4) {
      const b0 = n * K, b1 = b0 + K, b2 = b1 + K, b3 = b2 + K;
      let c00 = 0, c01 = 0, c02 = 0, c03 = 0;
      let c10 = 0, c11 = 0, c12 = 0, c13 = 0;
      let c20 = 0, c21 = 0, c22 = 0, c23 = 0;
      let c30 = 0, c31 = 0, c32 = 0, c33 = 0;
      for (let k = 0; k < K; k++) {
        const x0 = A[a0 + k], x1 = A[a1 + k], x2 = A[a2 + k], x3 = A[a3 + k];
        const y0 = B[b0 + k], y1 = B[b1 + k], y2 = B[b2 + k], y3 = B[b3 + k];
        c00 += x0 * y0; c01 += x0 * y1; c02 += x0 * y2; c03 += x0 * y3;
        c10 += x1 * y0; c11 += x1 * y1; c12 += x1 * y2; c13 += x1 * y3;
        c20 += x2 * y0; c21 += x2 * y1; c22 += x2 * y2; c23 += x2 * y3;
        c30 += x3 * y0; c31 += x3 * y1; c32 += x3 * y2; c33 += x3 * y3;
      }
      if (acc) {
        out[o0 + n] += c00; out[o0 + n + 1] += c01; out[o0 + n + 2] += c02; out[o0 + n + 3] += c03;
        out[o1 + n] += c10; out[o1 + n + 1] += c11; out[o1 + n + 2] += c12; out[o1 + n + 3] += c13;
        out[o2 + n] += c20; out[o2 + n + 1] += c21; out[o2 + n + 2] += c22; out[o2 + n + 3] += c23;
        out[o3 + n] += c30; out[o3 + n + 1] += c31; out[o3 + n + 2] += c32; out[o3 + n + 3] += c33;
      } else {
        let z0 = 0, z1 = 0, z2 = 0, z3 = 0;
        if (bias !== null) { z0 = bias[n]; z1 = bias[n + 1]; z2 = bias[n + 2]; z3 = bias[n + 3]; }
        out[o0 + n] = c00 + z0; out[o0 + n + 1] = c01 + z1; out[o0 + n + 2] = c02 + z2; out[o0 + n + 3] = c03 + z3;
        out[o1 + n] = c10 + z0; out[o1 + n + 1] = c11 + z1; out[o1 + n + 2] = c12 + z2; out[o1 + n + 3] = c13 + z3;
        out[o2 + n] = c20 + z0; out[o2 + n + 1] = c21 + z1; out[o2 + n + 2] = c22 + z2; out[o2 + n + 3] = c23 + z3;
        out[o3 + n] = c30 + z0; out[o3 + n + 1] = c31 + z1; out[o3 + n + 2] = c32 + z2; out[o3 + n + 3] = c33 + z3;
      }
    }
    // leftover columns: 4 rows × 1 column
    for (let n = N4; n < N; n++) {
      const b0 = n * K;
      let c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (let k = 0; k < K; k++) {
        const y = B[b0 + k];
        c0 += A[a0 + k] * y; c1 += A[a1 + k] * y; c2 += A[a2 + k] * y; c3 += A[a3 + k] * y;
      }
      if (acc) {
        out[o0 + n] += c0; out[o1 + n] += c1; out[o2 + n] += c2; out[o3 + n] += c3;
      } else {
        const z = bias !== null ? bias[n] : 0;
        out[o0 + n] = c0 + z; out[o1 + n] = c1 + z; out[o2 + n] = c2 + z; out[o3 + n] = c3 + z;
      }
    }
  }
  // leftover rows: 1 row × 4 columns, then 1 × 1
  for (let m = M4; m < M; m++) {
    const a0 = m * K, o0 = m * N;
    for (let n = 0; n < N4; n += 4) {
      const b0 = n * K, b1 = b0 + K, b2 = b1 + K, b3 = b2 + K;
      let c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (let k = 0; k < K; k++) {
        const x = A[a0 + k];
        c0 += x * B[b0 + k]; c1 += x * B[b1 + k]; c2 += x * B[b2 + k]; c3 += x * B[b3 + k];
      }
      if (acc) {
        out[o0 + n] += c0; out[o0 + n + 1] += c1; out[o0 + n + 2] += c2; out[o0 + n + 3] += c3;
      } else if (bias !== null) {
        out[o0 + n] = c0 + bias[n]; out[o0 + n + 1] = c1 + bias[n + 1];
        out[o0 + n + 2] = c2 + bias[n + 2]; out[o0 + n + 3] = c3 + bias[n + 3];
      } else {
        out[o0 + n] = c0; out[o0 + n + 1] = c1; out[o0 + n + 2] = c2; out[o0 + n + 3] = c3;
      }
    }
    for (let n = N4; n < N; n++) {
      const b0 = n * K;
      let c = 0;
      for (let k = 0; k < K; k++) c += A[a0 + k] * B[b0 + k];
      if (acc) out[o0 + n] += c;
      else out[o0 + n] = c + (bias !== null ? bias[n] : 0);
    }
  }
}

/** dst (C×R) = transpose of src (R×C). Blocked 8×8 for cache friendliness. */
export function transpose(dst: FArr, src: FArr, R: number, C: number): void {
  const BS = 8;
  for (let r0 = 0; r0 < R; r0 += BS) {
    const r1 = r0 + BS < R ? r0 + BS : R;
    for (let c0 = 0; c0 < C; c0 += BS) {
      const c1 = c0 + BS < C ? c0 + BS : C;
      for (let r = r0; r < r1; r++) {
        const s = r * C;
        for (let c = c0; c < c1; c++) dst[c * R + r] = src[s + c];
      }
    }
  }
}

/** Forward matmul, llm.c layout: out (BT×OC) = inp (BT×C) · Wᵀ (W: OC×C) + b. */
export function matmulForward(
  out: FArr, inp: FArr, W: FArr, bias: FArr | null, BT: number, C: number, OC: number,
): void {
  gemmNT(out, inp, W, bias, BT, OC, C, false);
}

/**
 * Backward matmul. dinp (BT×C) is OVERWRITTEN (not accumulated); dW/db accumulate.
 * scratchW ≥ OC·C, scratchA ≥ BT·OC, scratchB ≥ BT·C.
 */
export function matmulBackward(
  dinp: FArr | null, dW: FArr, db: FArr | null,
  dout: FArr, inp: FArr, W: FArr,
  BT: number, C: number, OC: number,
  scratchW: FArr, scratchA: FArr, scratchB: FArr,
): void {
  if (dinp !== null) {
    // dinp = dout · W  ==  dout · (Wᵀ)ᵀ, Wᵀ: C×OC
    transpose(scratchW, W, OC, C);
    gemmNT(dinp, dout, scratchW, null, BT, C, OC, false);
  }
  // dW += doutᵀ · inp  (reduction over BT, made contiguous by transposing both)
  transpose(scratchA, dout, BT, OC); // OC×BT
  transpose(scratchB, inp, BT, C);   // C×BT
  gemmNT(dW, scratchA, scratchB, null, OC, C, BT, true);
  if (db !== null) {
    for (let o = 0; o < OC; o++) {
      const row = o * BT;
      let s = 0;
      for (let i = 0; i < BT; i++) s += scratchA[row + i];
      db[o] += s;
    }
  }
}

export function encoderForward(
  out: FArr, inp: Int32Array, wte: FArr, wpe: FArr, B: number, T: number, C: number,
): void {
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      const o = (b * T + t) * C;
      const e = inp[b * T + t] * C;
      const p = t * C;
      for (let i = 0; i < C; i++) out[o + i] = wte[e + i] + wpe[p + i];
    }
  }
}

export function encoderBackward(
  dwte: FArr, dwpe: FArr, dout: FArr, inp: Int32Array, B: number, T: number, C: number,
): void {
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      const o = (b * T + t) * C;
      const e = inp[b * T + t] * C;
      const p = t * C;
      for (let i = 0; i < C; i++) {
        const d = dout[o + i];
        dwte[e + i] += d;
        dwpe[p + i] += d;
      }
    }
  }
}

const LN_EPS = 1e-5;

/** LayerNorm over the last dim; saves mean + rstd per row for backward. */
export function layernormForward(
  out: FArr, mean: FArr, rstd: FArr, inp: FArr, w: FArr, b: FArr, N: number, C: number,
): void {
  for (let r = 0; r < N; r++) {
    const x = r * C;
    let m = 0;
    for (let i = 0; i < C; i++) m += inp[x + i];
    m /= C;
    let v = 0;
    for (let i = 0; i < C; i++) { const d = inp[x + i] - m; v += d * d; }
    v /= C;
    const s = 1 / Math.sqrt(v + LN_EPS);
    for (let i = 0; i < C; i++) out[x + i] = (inp[x + i] - m) * s * w[i] + b[i];
    mean[r] = m;
    rstd[r] = s;
  }
}

/** LayerNorm backward; ACCUMULATES into dinp, dw, db (as in llm.c). */
export function layernormBackward(
  dinp: FArr, dw: FArr, db: FArr, dout: FArr, inp: FArr, w: FArr, mean: FArr, rstd: FArr,
  N: number, C: number,
): void {
  for (let r = 0; r < N; r++) {
    const x = r * C;
    const m = mean[r], s = rstd[r];
    let dnormMean = 0, dnormNormMean = 0;
    for (let i = 0; i < C; i++) {
      const norm = (inp[x + i] - m) * s;
      const dnorm = w[i] * dout[x + i];
      dnormMean += dnorm;
      dnormNormMean += dnorm * norm;
    }
    dnormMean /= C;
    dnormNormMean /= C;
    for (let i = 0; i < C; i++) {
      const d = dout[x + i];
      const norm = (inp[x + i] - m) * s;
      db[i] += d;
      dw[i] += norm * d;
      dinp[x + i] += (w[i] * d - dnormMean - norm * dnormNormMean) * s;
    }
  }
}

const GELU_K = Math.sqrt(2 / Math.PI);

/** GELU (tanh approximation). Also stores tanh(·) in `th` for the backward pass. */
export function geluForward(out: FArr, th: FArr, inp: FArr, N: number): void {
  for (let i = 0; i < N; i++) {
    const x = inp[i];
    // tanh(u) = 1 − 2/(e^{2u}+1): exact to ~1e-16 and ~1.7× faster than Math.tanh in V8
    const t = 1 - 2 / (Math.exp(2 * GELU_K * (x + 0.044715 * x * x * x)) + 1);
    th[i] = t;
    out[i] = 0.5 * x * (1 + t);
  }
}

/** GELU backward, in place on d (dout → dinp), using the cached tanh. */
export function geluBackwardInPlace(d: FArr, inp: FArr, th: FArr, N: number): void {
  for (let i = 0; i < N; i++) {
    const x = inp[i];
    const t = th[i];
    const sech2 = 1 - t * t;
    d[i] *= 0.5 * (1 + t) + x * 0.5 * sech2 * GELU_K * (1 + 3 * 0.044715 * x * x);
  }
}

/**
 * Reference causal multi-head attention forward — a direct port of llm.c's loop
 * (kept for tests; the engine uses the matmul formulation below).
 * qkv: (B,T,3C) packed [q|k|v]; out: (B,T,C); att: (B,NH,T,T) probabilities (0 above diagonal).
 * headOff[h] = 1 → that head's output is zeroed (probabilities still computed, for display).
 */
export function attentionForwardRef(
  out: FArr, att: FArr, qkv: FArr, headOff: Uint8Array, hOff: number,
  B: number, T: number, C: number, NH: number,
): void {
  const C3 = C * 3;
  const hs = C / NH;
  const scale = 1 / Math.sqrt(hs);
  for (let b = 0; b < B; b++) {
    for (let h = 0; h < NH; h++) {
      const off = headOff[hOff + h] === 1;
      const attBase = (b * NH + h) * T * T;
      for (let t = 0; t < T; t++) {
        const q = (b * T + t) * C3 + h * hs;
        const a = attBase + t * T;
        let maxv = -Infinity;
        for (let t2 = 0; t2 <= t; t2++) {
          const k = (b * T + t2) * C3 + h * hs + C;
          let s = 0;
          for (let i = 0; i < hs; i++) s += qkv[q + i] * qkv[k + i];
          s *= scale;
          att[a + t2] = s;
          if (s > maxv) maxv = s;
        }
        // causal mask is applied before exp: only t2 <= t is ever exponentiated
        let sum = 0;
        for (let t2 = 0; t2 <= t; t2++) {
          const e = Math.exp(att[a + t2] - maxv);
          att[a + t2] = e;
          sum += e;
        }
        const inv = 1 / sum;
        for (let t2 = 0; t2 <= t; t2++) att[a + t2] *= inv;
        for (let t2 = t + 1; t2 < T; t2++) att[a + t2] = 0;

        const o = (b * T + t) * C + h * hs;
        for (let i = 0; i < hs; i++) out[o + i] = 0;
        if (off) continue;
        for (let t2 = 0; t2 <= t; t2++) {
          const v = (b * T + t2) * C3 + h * hs + 2 * C;
          const p = att[a + t2];
          for (let i = 0; i < hs; i++) out[o + i] += p * qkv[v + i];
        }
      }
    }
  }
}

/**
 * Reference attention backward (llm.c loop, O(T) softmax Jacobian). dqkv is
 * ACCUMULATED (zero it first). `row` is scratch ≥ T. Off heads get zero gradient.
 */
export function attentionBackwardRef(
  dqkv: FArr, dout: FArr, qkv: FArr, att: FArr, headOff: Uint8Array, hOff: number,
  B: number, T: number, C: number, NH: number, row: FArr,
): void {
  const C3 = C * 3;
  const hs = C / NH;
  const scale = 1 / Math.sqrt(hs);
  for (let b = 0; b < B; b++) {
    for (let h = 0; h < NH; h++) {
      if (headOff[hOff + h] === 1) continue;
      const attBase = (b * NH + h) * T * T;
      for (let t = 0; t < T; t++) {
        const a = attBase + t * T;
        const d = (b * T + t) * C + h * hs;
        const q = (b * T + t) * C3 + h * hs;
        // datt[t2] = v_t2 · dout ; dv_t2 += att[t2] · dout
        let dot = 0;
        for (let t2 = 0; t2 <= t; t2++) {
          const v = (b * T + t2) * C3 + h * hs + 2 * C;
          const p = att[a + t2];
          let s = 0;
          for (let i = 0; i < hs; i++) {
            const g = dout[d + i];
            s += qkv[v + i] * g;
            dqkv[v + i] += p * g;
          }
          row[t2] = s;
          dot += p * s;
        }
        // softmax backward: dpre = att ⊙ (datt − Σ att·datt), then through q·k·scale
        for (let t2 = 0; t2 <= t; t2++) {
          const dp = att[a + t2] * (row[t2] - dot) * scale;
          if (dp === 0) continue;
          const k = (b * T + t2) * C3 + h * hs + C;
          for (let i = 0; i < hs; i++) {
            dqkv[q + i] += qkv[k + i] * dp;
            dqkv[k + i] += qkv[q + i] * dp;
          }
        }
      }
    }
  }
}

/** Per-(batch, head) scratch for the matmul formulation of attention. */
export class AttnScratch {
  readonly q: FArr; readonly k: FArr; readonly v: FArr; readonly o: FArr;
  readonly qT: FArr; readonly kT: FArr; readonly vT: FArr; readonly oT: FArr;
  readonly p: FArr; readonly pT: FArr; readonly s: FArr; readonly sT: FArr;
  constructor(T: number, hs: number, F: FArrCtor) {
    const n = T * hs, tt = T * T;
    this.q = new F(n); this.k = new F(n); this.v = new F(n); this.o = new F(n);
    this.qT = new F(n); this.kT = new F(n); this.vT = new F(n); this.oT = new F(n);
    this.p = new F(tt); this.pT = new F(tt); this.s = new F(tt); this.sT = new F(tt);
  }
}

/**
 * Causal multi-head attention forward, as per-head matmuls (S = Q·Kᵀ, O = P·V)
 * so the SIMD kernel does the work. Same math as llm.c's attention_forward:
 * scale by 1/√hs, causal mask before exp, subtract row max, normalise.
 * qkv: (B,T,3C) packed [q|k|v]; out: (B,T,C); att: (B,NH,T,T) probabilities (0 above diagonal).
 * headOff[hOff + h] = 1 → that head's output is zeroed (probabilities still computed, for display).
 */
export function attentionForward(
  out: FArr, att: FArr, qkv: FArr, headOff: Uint8Array, hOff: number,
  B: number, T: number, C: number, NH: number, S: AttnScratch,
): void {
  const C3 = C * 3;
  const hs = C / NH;
  const scale = 1 / Math.sqrt(hs);
  const { q, k, vT, o, s, p } = S;
  for (let b = 0; b < B; b++) {
    for (let h = 0; h < NH; h++) {
      // gather this head's q, k (T×hs) and vᵀ (hs×T)
      for (let t = 0; t < T; t++) {
        const src = (b * T + t) * C3 + h * hs;
        const d = t * hs;
        for (let i = 0; i < hs; i++) {
          q[d + i] = qkv[src + i];
          k[d + i] = qkv[src + C + i];
          vT[i * T + t] = qkv[src + 2 * C + i];
        }
      }
      gemmNT(s, q, k, null, T, T, hs, false); // raw scores, T×T
      const attBase = (b * NH + h) * T * T;
      for (let t = 0; t < T; t++) {
        const r = t * T;
        let maxv = -Infinity;
        for (let t2 = 0; t2 <= t; t2++) { const x = s[r + t2] * scale; s[r + t2] = x; if (x > maxv) maxv = x; }
        let sum = 0;
        for (let t2 = 0; t2 <= t; t2++) { const e = Math.exp(s[r + t2] - maxv); s[r + t2] = e; sum += e; }
        const inv = 1 / sum;
        for (let t2 = 0; t2 <= t; t2++) { const x = s[r + t2] * inv; p[r + t2] = x; att[attBase + r + t2] = x; }
        for (let t2 = t + 1; t2 < T; t2++) { p[r + t2] = 0; att[attBase + r + t2] = 0; }
      }
      if (headOff[hOff + h] === 1) {
        for (let t = 0; t < T; t++) {
          const dst = (b * T + t) * C + h * hs;
          for (let i = 0; i < hs; i++) out[dst + i] = 0;
        }
        continue;
      }
      gemmNT(o, p, vT, null, T, hs, T, false); // O = P·V, T×hs
      for (let t = 0; t < T; t++) {
        const dst = (b * T + t) * C + h * hs, src = t * hs;
        for (let i = 0; i < hs; i++) out[dst + i] = o[src + i];
      }
    }
  }
}

/**
 * Attention backward (matmul formulation). dqkv is OVERWRITTEN for every
 * active head's slots; off heads' slots are left untouched (zero them first).
 *   dP = dO·Vᵀ,  dV = Pᵀ·dO,  dS = P ⊙ (dP − rowsum(P ⊙ dP)) / √hs,
 *   dQ = dS·K,   dK = dSᵀ·Q.
 */
export function attentionBackward(
  dqkv: FArr, dout: FArr, qkv: FArr, att: FArr, headOff: Uint8Array, hOff: number,
  B: number, T: number, C: number, NH: number, S: AttnScratch,
): void {
  const C3 = C * 3;
  const hs = C / NH;
  const scale = 1 / Math.sqrt(hs);
  const { q, v, o, qT, kT, oT, p, pT, s, sT } = S;
  const dO = o, dOT = oT;
  for (let b = 0; b < B; b++) {
    for (let h = 0; h < NH; h++) {
      if (headOff[hOff + h] === 1) continue;
      for (let t = 0; t < T; t++) {
        const src = (b * T + t) * C3 + h * hs;
        const g = (b * T + t) * C + h * hs;
        const d = t * hs;
        for (let i = 0; i < hs; i++) {
          const qi = qkv[src + i], ki = qkv[src + C + i], vi = qkv[src + 2 * C + i], gi = dout[g + i];
          q[d + i] = qi; v[d + i] = vi; dO[d + i] = gi;
          qT[i * T + t] = qi; kT[i * T + t] = ki; dOT[i * T + t] = gi;
        }
      }
      const attBase = (b * NH + h) * T * T;
      for (let t = 0; t < T; t++) {
        const r = t * T;
        for (let t2 = 0; t2 < T; t2++) { const x = att[attBase + r + t2]; p[r + t2] = x; pT[t2 * T + t] = x; }
      }
      gemmNT(s, dO, v, null, T, T, hs, false); // dP (T×T)
      // softmax backward, masked; build dS and dSᵀ
      for (let t = 0; t < T; t++) {
        const r = t * T;
        let dot = 0;
        for (let t2 = 0; t2 <= t; t2++) dot += p[r + t2] * s[r + t2];
        for (let t2 = 0; t2 <= t; t2++) { const x = p[r + t2] * (s[r + t2] - dot) * scale; s[r + t2] = x; sT[t2 * T + t] = x; }
        for (let t2 = t + 1; t2 < T; t2++) { s[r + t2] = 0; sT[t2 * T + t] = 0; }
      }
      // dV = Pᵀ·dO → reuse v as output (T×hs)
      gemmNT(v, pT, dOT, null, T, hs, T, false);
      // dQ = dS·K → q ; dK = dSᵀ·Q → o (dO no longer needed)
      gemmNT(o, sT, qT, null, T, hs, T, false);
      gemmNT(q, s, kT, null, T, hs, T, false);
      for (let t = 0; t < T; t++) {
        const dst = (b * T + t) * C3 + h * hs, src = t * hs;
        for (let i = 0; i < hs; i++) {
          dqkv[dst + i] = q[src + i];
          dqkv[dst + C + i] = o[src + i];
          dqkv[dst + 2 * C + i] = v[src + i];
        }
      }
    }
  }
}

/**
 * Fused softmax + cross-entropy over N rows of V logits. Returns the SUM of losses.
 * When `dscale` > 0, overwrites logits with dlogits = (softmax − onehot) · dscale.
 * Subtracts the row max before exp.
 */
export function softmaxCrossEntropy(
  logits: FArr, targets: Int32Array, N: number, V: number, dscale: number,
): number {
  let total = 0;
  for (let r = 0; r < N; r++) {
    const x = r * V;
    let maxv = -Infinity;
    for (let i = 0; i < V; i++) if (logits[x + i] > maxv) maxv = logits[x + i];
    let sum = 0;
    for (let i = 0; i < V; i++) sum += Math.exp(logits[x + i] - maxv);
    const logSum = Math.log(sum);
    const y = targets[r];
    total += logSum - (logits[x + y] - maxv);
    if (dscale > 0) {
      const inv = 1 / sum;
      for (let i = 0; i < V; i++) logits[x + i] = Math.exp(logits[x + i] - maxv) * inv * dscale;
      logits[x + y] -= dscale;
    }
  }
  return total;
}

/** out (N) = W (N×K) · x (K) + b. */
export function matvec(out: FArr, W: FArr, x: FArr, b: FArr | null, N: number, K: number): void {
  for (let n = 0; n < N; n++) {
    const w = n * K;
    let s0 = 0, s1 = 0;
    let k = 0;
    for (; k + 1 < K; k += 2) { s0 += W[w + k] * x[k]; s1 += W[w + k + 1] * x[k + 1]; }
    if (k < K) s0 += W[w + k] * x[k];
    out[n] = s0 + s1 + (b !== null ? b[n] : 0);
  }
}
