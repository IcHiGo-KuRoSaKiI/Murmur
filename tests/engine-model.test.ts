import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GPT, countParams } from '../src/engine/model';
import { CharTokenizer, splitData } from '../src/engine/data';
import { Rng } from '../src/engine/rng';
import { exportModel, fromHalf, importModel, toHalf } from '../src/engine/serialize';
import { Trainer, configFor } from '../src/engine/trainer';
import { SIZE_PRESETS, type ModelConfig } from '../src/engine/types';

const SMALL: ModelConfig = { nLayer: 2, nHead: 4, dModel: 16, ctx: 12, vocabSize: 11 };

function randomModel(cfg = SMALL, seed = 1): GPT {
  const m = new GPT(cfg, { seed });
  const rng = new Rng(seed + 1);
  for (let i = 0; i < m.params.length; i++) m.params[i] += rng.normal() * 0.2;
  return m;
}

test('parameter counts for S/M/L (vocab 65)', () => {
  const expect = (p: 'S' | 'M' | 'L') => {
    const { nLayer: L, dModel: C, ctx } = SIZE_PRESETS[p];
    return 65 * C + ctx * C + L * (12 * C * C + 13 * C) + 2 * C;
  };
  const counts = { S: countParams(configFor('S', 65)), M: countParams(configFor('M', 65)), L: countParams(configFor('L', 65)) };
  console.log('param counts (V=65):', counts);
  assert.equal(counts.S, expect('S'));
  assert.equal(counts.M, expect('M'));
  assert.equal(counts.L, expect('L'));
  assert.equal(counts.S, 61296);
  assert.equal(counts.M, 108352);
  assert.equal(counts.L, 466080);
  assert.equal(new GPT(configFor('M', 65)).numParams, counts.M);
});

test('tokenizer: sorted unique chars, unknown chars dropped, 90/10 split', () => {
  const tok = CharTokenizer.fromText('banana band!');
  assert.deepEqual(tok.vocab, [' ', '!', 'a', 'b', 'd', 'n']);
  assert.equal(tok.decode(tok.encode('bandz?')), 'band');
  assert.deepEqual(tok.keptChars('b?a'), ['b', 'a']);
  const tokens = new Int32Array(1000).map((_, i) => i % 5);
  const s = splitData(tokens, 16);
  assert.equal(s.trainChars, 900);
  assert.equal(s.valChars, 100);
  assert.equal(s.val[0], tokens[900]);
});

test('ablation zeroes that head\'s output, changes the loss, and blocks its gradient', () => {
  const m = randomModel();
  const B = 2, T = 12, C = SMALL.dModel, hs = C / SMALL.nHead;
  const a = m.ensureActs(B);
  const rng = new Rng(3);
  for (let i = 0; i < B * T; i++) { a.inputs[i] = rng.int(11); a.targets[i] = rng.int(11); }
  const base = m.lossSum(a, B, T);
  m.setHead(0, 2, true);
  m.zeroGrad();
  const off = m.forwardBackward(a, B, T, 1 / (B * T));
  assert.notEqual(off, base);
  // head 2's slice of layer 0's attention output is all zero
  const atty = a.layers[0].atty;
  for (let bt = 0; bt < B * T; bt++) for (let i = 0; i < hs; i++) assert.equal(atty[bt * C + 2 * hs + i], 0);
  // …while the other heads are not
  assert.ok(atty.subarray(0, hs).some((x) => x !== 0));
  // zero gradient for that head's q, k, v weights and biases
  const qkvw = m.g.layers[0].qkvw, qkvb = m.g.layers[0].qkvb;
  for (let part = 0; part < 3; part++) {
    for (let r = part * C + 2 * hs; r < part * C + 3 * hs; r++) {
      assert.equal(qkvb[r], 0);
      for (let i = 0; i < C; i++) assert.equal(qkvw[r * C + i], 0);
    }
  }
  assert.ok(qkvw.some((x) => x !== 0));
  assert.deepEqual(m.ablatedHeads(), [[0, 2]]);
  m.setHead(0, 2, false);
  assert.equal(m.lossSum(a, B, T), base);
});

test('KV-cached inference matches the batched forward pass', () => {
  const m = randomModel();
  m.setHead(1, 1, true);
  const toks = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
  const a = m.forwardOne(toks);
  const V = SMALL.vocabSize;
  for (let t = 0; t < toks.length; t++) {
    const l = m.stepToken(toks[t], t);
    for (let v = 0; v < V; v++) assert.ok(Math.abs(l[v] - a.logits[t * V + v]) < 1e-4, `t${t} v${v}`);
  }
});

test('attention rows sum to 1 and are causal', () => {
  const m = randomModel();
  const toks = [1, 2, 3, 4, 5, 6, 7, 8];
  const att = m.attention(toks);
  const T = toks.length;
  assert.equal(att.length, SMALL.nLayer);
  for (const layer of att) {
    assert.equal(layer.length, SMALL.nHead);
    for (const A of layer) {
      assert.equal(A.length, T * T);
      for (let t = 0; t < T; t++) {
        let s = 0;
        for (let t2 = 0; t2 < T; t2++) {
          if (t2 > t) assert.equal(A[t * T + t2], 0);
          else { assert.ok(A[t * T + t2] >= 0); s += A[t * T + t2]; }
        }
        assert.ok(Math.abs(s - 1) < 1e-5);
      }
    }
  }
});

test('sampling respects top-k and temperature 0 is greedy', () => {
  const m = randomModel();
  const rng = new Rng(9);
  const logits = new Float32Array(SMALL.vocabSize).map(() => rng.normal() * 2);
  const order = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
  const seen = new Set<number>();
  for (let i = 0; i < 3000; i++) seen.add(m.sampleFrom(logits, 1.5, 3, rng));
  assert.deepEqual([...seen].sort(), order.slice(0, 3).sort());
  for (let i = 0; i < 50; i++) assert.equal(m.sampleFrom(logits, 1, 1, rng), order[0]);
  assert.equal(m.sampleFrom(logits, 0, 0, rng), order[0]);
  // end to end: generation past the context window, with top-k 2 honoured at every step
  const prompt = [1, 2, 3];
  const out = m.generate(prompt, 40, 1, 2, new Rng(4));
  assert.equal(out.length, 40);
  const hist = [...prompt];
  for (const tok of out) {
    const win = hist.slice(-SMALL.ctx);
    const l = Array.from(m.nextProbs(win.length > SMALL.ctx ? win.slice(-SMALL.ctx) : win, 1));
    const top2 = l.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 2).map((x) => x[1]);
    // generate() re-prefills with ctx/2 when the window fills, so only check while the window is contiguous
    if (hist.length < SMALL.ctx) assert.ok(top2.includes(tok), `token ${tok} not in top-2`);
    hist.push(tok);
  }
});

test('next-char probabilities are a distribution; temperature sharpens', () => {
  const m = randomModel();
  const p1 = m.nextProbs([1, 2, 3], 1);
  const p2 = m.nextProbs([1, 2, 3], 0.3);
  const sum = p1.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-9);
  assert.ok(Math.max(...p2) > Math.max(...p1));
});

test('fp16 conversion', () => {
  for (const x of [0, 1, -2, 0.5, 65504, 1e-3, -3.14159, 6e-8, 1e-9]) {
    const y = fromHalf(toHalf(x));
    const tol = Math.abs(x) < 6.1e-5 ? 6e-8 : Math.abs(x) * 1e-3;
    assert.ok(Math.abs(y - x) <= tol, `${x} → ${y}`);
  }
  assert.equal(fromHalf(toHalf(1e6)), Infinity);
  assert.equal(toHalf(1.0), 0x3c00);
});

test('export → import round-trip: same config, vocab and logits (fp16 tolerance)', () => {
  const tok = CharTokenizer.fromText('hello world, hello murmur!');
  const cfg = { ...SMALL, vocabSize: tok.size };
  const m = randomModel(cfg, 5);
  const buf = exportModel(m, tok.vocab, { step: 123 });
  console.log(`export: ${m.numParams} params → ${buf.byteLength} bytes`);
  const { model: m2, vocab, meta } = importModel(buf);
  assert.deepEqual(m2.config, m.config);
  assert.deepEqual(vocab, tok.vocab);
  assert.equal(meta.step, 123);
  const toks = Array.from(tok.encode('hello wor'));
  const a = Float32Array.from(m.forwardOne(toks).logits.subarray(0, toks.length * cfg.vocabSize));
  const b = m2.forwardOne(toks).logits;
  let maxd = 0;
  for (let i = 0; i < a.length; i++) maxd = Math.max(maxd, Math.abs(a[i] - b[i]));
  assert.ok(maxd < 2e-2, `max logit diff ${maxd}`);
  // exporting the imported model reproduces the same bytes
  assert.deepEqual(new Uint8Array(exportModel(m2, vocab, { step: 123 })), new Uint8Array(buf));
  assert.throws(() => importModel(new ArrayBuffer(64)));
});

test('embedding PCA: one point per token, sensible explained-variance ratios', () => {
  const tr = Trainer.create('abcabcabd xyz xyz. '.repeat(50), 'S', 1);
  const { xy, explained } = tr.model.embeddingPCA();
  assert.equal(xy.length, tr.tok.size * 2);
  assert.ok(explained[0] > 0 && explained[0] <= 1);
  assert.ok(explained[1] >= 0 && explained[1] <= explained[0] + 1e-9);
  assert.ok(explained[0] + explained[1] <= 1 + 1e-9);
  assert.ok(xy.every(Number.isFinite));
});
