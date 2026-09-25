/**
 * Model file format (little-endian):
 *   0  "MRMR"                 magic (4 bytes)
 *   4  u32 version (= 1)
 *   8  u32 headerBytes        UTF-8 JSON { config, meta }
 *      u32 vocabBytes         UTF-8 JSON string[] (one entry per token)
 *      u32 numParams
 *      (pad to 2 bytes)
 *      u16[numParams]         fp16 weights, llm.c tensor order
 */
import type { ModelConfig } from './types';
import { GPT, countParams } from './model';

const MAGIC = 'MRMR';
const VERSION = 1;

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** float → IEEE half, round-to-nearest-even, with overflow → ±Inf and subnormals. */
export function toHalf(val: number): number {
  f32[0] = val;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0); // Inf / NaN
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00; // overflow
  if (e <= 0) {
    if (e < -10) return sign; // underflow to ±0
    mant |= 0x800000;
    const shift = 14 - e;
    let h = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    if (rem > half || (rem === half && (h & 1))) h++;
    return sign | h;
  }
  let h = (e << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++; // may carry into exponent: still correct
  return sign | h;
}

export function fromHalf(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return sign * m * 2 ** -24;
  if (e === 0x1f) return m ? NaN : sign * Infinity;
  return sign * (1 + m / 1024) * 2 ** (e - 15);
}

export interface ModelMeta { step?: number; [k: string]: unknown }

export function exportModel(model: GPT, vocab: string[], meta: ModelMeta = {}): ArrayBuffer {
  const enc = new TextEncoder();
  const header = enc.encode(JSON.stringify({ config: model.config, meta }));
  const vocabBytes = enc.encode(JSON.stringify(vocab));
  const n = model.numParams;
  let off = 4 + 4 + 4 + header.length + 4 + vocabBytes.length + 4;
  if (off % 2) off++;
  const buf = new ArrayBuffer(off + n * 2);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  for (let i = 0; i < 4; i++) u8[i] = MAGIC.charCodeAt(i);
  let p = 4;
  dv.setUint32(p, VERSION, true); p += 4;
  dv.setUint32(p, header.length, true); p += 4;
  u8.set(header, p); p += header.length;
  dv.setUint32(p, vocabBytes.length, true); p += 4;
  u8.set(vocabBytes, p); p += vocabBytes.length;
  dv.setUint32(p, n, true);
  const w = model.params;
  for (let i = 0; i < n; i++) dv.setUint16(off + i * 2, toHalf(w[i]), true);
  return buf;
}

export interface Imported { model: GPT; vocab: string[]; meta: ModelMeta }

export function importModel(data: ArrayBuffer): Imported {
  const u8 = new Uint8Array(data);
  const dv = new DataView(data);
  const bad = (why: string) => new Error(`Not a Murmur model file (${why}).`);
  if (data.byteLength < 16) throw bad('too short');
  for (let i = 0; i < 4; i++) if (u8[i] !== MAGIC.charCodeAt(i)) throw bad('magic');
  let p = 4;
  const version = dv.getUint32(p, true); p += 4;
  if (version !== VERSION) throw bad(`version ${version}`);
  const dec = new TextDecoder();
  const hLen = dv.getUint32(p, true); p += 4;
  const header = JSON.parse(dec.decode(u8.subarray(p, p + hLen))) as { config: ModelConfig; meta?: ModelMeta };
  p += hLen;
  const vLen = dv.getUint32(p, true); p += 4;
  const vocab = JSON.parse(dec.decode(u8.subarray(p, p + vLen))) as string[];
  p += vLen;
  const n = dv.getUint32(p, true); p += 4;
  if (p % 2) p++;
  const cfg = header.config;
  for (const k of ['nLayer', 'nHead', 'dModel', 'ctx', 'vocabSize'] as const) {
    if (!Number.isInteger(cfg[k]) || cfg[k] <= 0 || cfg[k] > 4096) throw bad(`config.${k}`);
  }
  if (vocab.length !== cfg.vocabSize) throw bad('vocab size mismatch');
  if (n !== countParams(cfg)) throw bad('parameter count mismatch');
  if (p + n * 2 > data.byteLength) throw bad('truncated weights');
  const model = new GPT(cfg);
  const w = model.params;
  for (let i = 0; i < n; i++) w[i] = fromHalf(dv.getUint16(p + i * 2, true));
  model.resetOptimizer();
  return { model, vocab, meta: header.meta ?? {} };
}
