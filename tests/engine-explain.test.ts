import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { Trainer } from '../src/engine/trainer';
import { GPT } from '../src/engine/model';
import { gemmNT } from '../src/engine/kernels';
import { groupNorms, learnTrace, traceBuffers, traceForward } from '../src/engine/explain';
import { EngineHost } from '../src/engine/host';
import type { FromWorker } from '../src/engine/types';

const TEXT = 'the quick brown fox jumps over the lazy dog. '.repeat(80);

function trained(preset: 'S' | 'M' | 'L' = 'S', steps = 30): Trainer {
  const tr = Trainer.create(TEXT, preset, 3, { batchSize: 8, learningRate: 3e-3 });
  for (let i = 0; i < steps; i++) tr.trainStep();
  return tr;
}

const close = (a: number, b: number, tol = 1e-4) => Math.abs(a - b) <= tol * (1 + Math.abs(b));

test('trace: shapes, truncation, unknown chars dropped', () => {
  const tr = trained();
  const t = traceForward(tr.model, tr.tok, 'the~ quick brown fox jumps over the lazy dog, again and again');
  const { nLayer, nHead, dModel: d } = tr.model.config;
  const hd = d / nHead;
  assert.equal(t.tokens.length, Math.min(tr.model.config.ctx, 32));
  assert.ok(!t.tokens.includes('~'));
  assert.equal(t.tokens.join(''), 'the quick brown fox jumps over t'.slice(0, t.tokens.length));
  const T = t.tokens.length;
  assert.equal(t.layers.length, nLayer);
  assert.equal(t.x0.length, T);
  assert.equal(t.x0[0].length, d);
  const L0 = t.layers[0];
  assert.equal(L0.heads.length, nHead);
  assert.equal(L0.heads[0].q[0].length, hd);
  assert.equal(L0.heads[0].scores[0].length, T);
  assert.equal(L0.mlpPre[0].length, 4 * d);
  assert.equal(t.probs.length, tr.tok.size);
  assert.equal(t.nextProb.length, T - 1);
});

test('trace intermediates are self-consistent', () => {
  const tr = trained();
  const m = tr.model;
  const t = traceForward(m, tr.tok, 'the lazy dog jumps over the fox');
  const T = t.tokens.length;
  const { dModel: d, nHead } = m.config;
  const hd = d / nHead;
  for (let i = 0; i < T; i++) for (let c = 0; c < d; c++) assert.ok(close(t.x0[i][c], t.tokEmb[i][c] + t.posEmb[i][c]));
  let x = t.x0;
  for (const L of t.layers) {
    for (const h of L.heads) {
      for (let r = 0; r < T; r++) {
        let sum = 0;
        let maxv = -Infinity;
        for (let c = 0; c <= r; c++) maxv = Math.max(maxv, h.scores[r][c]);
        let z = 0;
        for (let c = 0; c <= r; c++) z += Math.exp(h.scores[r][c] - maxv);
        for (let c = 0; c < T; c++) {
          if (c > r) {
            assert.ok(Number.isNaN(h.scores[r][c]), 'masked score is NaN');
            assert.equal(h.attn[r][c], 0, 'future excluded');
          } else {
            assert.ok(close(h.attn[r][c], Math.exp(h.scores[r][c] - maxv) / z, 1e-4), 'attn = softmax(scores)');
            // score = q·k/√hd
            let dot = 0;
            for (let i = 0; i < hd; i++) dot += h.q[r][i] * h.k[c][i];
            assert.ok(close(h.scores[r][c], dot / Math.sqrt(hd), 1e-4));
          }
          sum += h.attn[r][c];
        }
        assert.ok(Math.abs(sum - 1) < 1e-5, 'attn row sums to 1');
        // out = attn·v
        for (let i = 0; i < hd; i++) {
          let o = 0;
          for (let c = 0; c <= r; c++) o += h.attn[r][c] * h.v[c][i];
          assert.ok(close(h.out[r][i], o, 1e-3));
        }
      }
    }
    for (let i = 0; i < T; i++) for (let c = 0; c < d; c++) {
      assert.ok(close(L.resid1[i][c], x[i][c] + L.attnProj[i][c], 1e-5), 'resid1 = x + attnProj');
      assert.ok(close(L.resid2[i][c], L.resid1[i][c] + L.mlpOut[i][c], 1e-5), 'resid2 = resid1 + mlpOut');
    }
    for (let i = 0; i < T; i++) for (let c = 0; c < 4 * d; c++) {
      const u = L.mlpPre[i][c];
      const g = 0.5 * u * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (u + 0.044715 * u ** 3)));
      assert.ok(close(L.mlpAct[i][c], g, 1e-4), 'mlpAct = GELU(mlpPre)');
    }
    x = L.resid2;
  }
  // loss recomputed from the trace's probabilities matches the model's own loss on the same text
  const a = m.ensureActs(1);
  for (let i = 0; i + 1 < T; i++) { a.inputs[i] = t.ids[i]; a.targets[i] = t.ids[i + 1]; }
  const modelLoss = m.lossSum(a, 1, T - 1) / (T - 1);
  const traceLoss = t.nextProb.reduce((s, p) => s - Math.log(p), 0) / t.nextProb.length;
  assert.ok(close(traceLoss, modelLoss, 1e-5), `${traceLoss} vs ${modelLoss}`);
  assert.ok(t.loss !== null && close(t.loss, modelLoss, 1e-5));
  // last-position probabilities: distribution + top 12 + rest
  assert.ok(Math.abs(t.probs.reduce((s, p) => s + p, 0) - 1) < 1e-5);
  assert.equal(t.top.length, Math.min(12, t.probs.length));
  assert.ok(Math.abs(t.top.reduce((s, p) => s + p.p, 0) + t.rest - 1) < 1e-6);
});

test('trace reflects ablation (head output zeroed and flagged)', () => {
  const tr = trained();
  tr.model.setHead(1, 2, true);
  const t = traceForward(tr.model, tr.tok, 'over the lazy dog');
  const h = t.layers[1].heads[2];
  assert.equal(h.ablated, true);
  assert.ok(h.out.every((r) => r.every((v) => v === 0)));
  assert.ok(h.attn[3].some((v) => v > 0), 'its attention pattern is still shown');
  assert.equal(t.layers[0].heads[0].ablated, false);
});

test('trace and learnTrace have no training side-effects', () => {
  const a = trained('S', 5), b = trained('S', 5);
  const params = Float32Array.from(a.model.params), mom = Float32Array.from(a.model.m), vel = Float32Array.from(a.model.v);
  const grads = Float32Array.from(a.model.grads);
  const stepT = a.model.t;
  traceForward(a.model, a.tok, 'the quick brown fox');
  learnTrace(a.model, a.tok, 'the quick brown fox jumps', 0.5);
  assert.deepEqual(a.model.params, params);
  assert.deepEqual(a.model.m, mom);
  assert.deepEqual(a.model.v, vel);
  assert.deepEqual(a.model.grads, grads);
  assert.equal(a.model.t, stepT);
  // the batch RNG and everything else is untouched: training continues identically
  for (let i = 0; i < 3; i++) assert.equal(a.trainStep().loss, b.trainStep().loss);
  assert.deepEqual(a.model.params, b.model.params);
});

test('learnTrace: SGD step lowers the loss on that text; grad norms match a direct backward', () => {
  const tr = trained();
  const text = 'the lazy dog jumps over the quick brown fox';
  const lt = learnTrace(tr.model, tr.tok, text, 0.05);
  const n = lt.tokens.length - 1;
  assert.equal(lt.lossBefore.length, n);
  assert.equal(lt.lossAfter.length, n);
  console.log(`learnTrace: loss on "${lt.tokens.join('')}" ${lt.meanBefore.toFixed(4)} → ${lt.meanAfter.toFixed(4)} (SGD lr 0.05)`);
  assert.ok(lt.meanAfter < lt.meanBefore);

  // direct backward on an independent copy
  const m = new GPT(tr.model.config);
  m.params.set(tr.model.params);
  const a = m.ensureActs(1);
  const ids = lt.tokens.map((c) => tr.tok.id(c) as number);
  for (let t = 0; t < n; t++) { a.inputs[t] = ids[t]; a.targets[t] = ids[t + 1]; }
  m.zeroGrad();
  const lossSum = m.forwardBackward(a, 1, n, 1 / n);
  assert.ok(close(lossSum / n, lt.meanBefore, 1e-5));
  const direct = groupNorms(m);
  assert.equal(direct.length, lt.groups.length);
  for (let i = 0; i < direct.length; i++) {
    assert.equal(lt.groups[i].name, direct[i].name);
    assert.ok(close(lt.groups[i].norm, direct[i].norm, 1e-5), lt.groups[i].name);
  }
  assert.ok(close(lt.totalNorm, m.gradNorm(), 1e-5));
  // group norms partition the whole gradient
  const sq = lt.groups.reduce((s, g) => s + g.norm ** 2, 0);
  assert.ok(close(Math.sqrt(sq), lt.totalNorm, 1e-5));
  assert.equal(lt.groups.reduce((s, g) => s + g.params, 0), m.numParams);
  const layerSq = lt.layerNorms.reduce((s, x) => s + x * x, 0) + lt.embeddingNorm ** 2 + lt.finalNorm ** 2;
  assert.ok(close(Math.sqrt(layerSq), lt.totalNorm, 1e-5));
  assert.ok(lt.groups.some((g) => g.name === 'layer 0 · attention Wq') && lt.groups.some((g) => g.name === 'layer 1 · MLP W1'));
  // slices: before − lr·grad = after, and they are the real weights/grads
  const wq = lt.slices[0];
  assert.equal(wq.name, 'layer 0 · head 0 · Wq');
  const C = m.config.dModel;
  for (let r = 0; r < wq.rows; r++) for (let c = 0; c < wq.cols; c++) {
    const i = r * wq.cols + c;
    assert.equal(wq.before[i], tr.model.p.layers[0].qkvw[r * C + c]);
    assert.ok(close(wq.grad[i], m.g.layers[0].qkvw[r * C + c], 1e-6));
    assert.ok(close(wq.after[i], wq.before[i] - 0.05 * wq.grad[i], 1e-6));
  }
  assert.equal(lt.slices[1].name, 'layer 0 · MLP W1');
  assert.equal(lt.slices[1].before[9], tr.model.p.layers[0].fcw[1 * C + 1]);
});

test('attnProj matches concatenated head outputs through Wo', () => {
  const tr = trained();
  const t = traceForward(tr.model, tr.tok, 'fox jumps');
  const T = t.tokens.length, { dModel: d, nHead } = tr.model.config, hd = d / nHead;
  const cat = new Float32Array(T * d);
  t.layers[0].heads.forEach((h, hi) => h.out.forEach((row, r) => cat.set(row, r * d + hi * hd)));
  const out = new Float32Array(T * d);
  const w = tr.model.p.layers[0];
  gemmNT(out, cat, w.attprojw, w.attprojb, T, d, d, false);
  for (let r = 0; r < T; r++) for (let c = 0; c < d; c++) assert.ok(close(t.layers[0].attnProj[r][c], out[r * d + c], 1e-5));
});

test('trace payload size for L stays small', () => {
  const text = existsSync('public/corpora/sonnets.txt') ? readFileSync('public/corpora/sonnets.txt', 'utf8').slice(0, 20000) : TEXT;
  const tr = Trainer.create(text, 'L', 1);
  const t = traceForward(tr.model, tr.tok, text.slice(200, 300));
  const bytes = traceBuffers(t).reduce((s, b) => s + b.byteLength, 0);
  const lt = learnTrace(tr.model, tr.tok, text.slice(200, 400), 1e-3);
  const lbytes = traceBuffers(lt).reduce((s, b) => s + b.byteLength, 0);
  console.log(`L trace: T=${t.tokens.length}, ${(bytes / 1e6).toFixed(2)} MB in ${traceBuffers(t).length} buffers; learnTrace ${(lbytes / 1e3).toFixed(1)} kB`);
  assert.ok(bytes < 2e6);
});

test('host answers trace and learnTrace with transferable buffers', async () => {
  const got: FromWorker[] = [];
  let transfers = 0;
  const host = new EngineHost((m, tr) => { got.push(m); transfers += tr?.length ?? 0; });
  try {
    host.handle({ type: 'init', text: TEXT, preset: 'S', seed: 1 });
    host.handle({ type: 'trace', id: 7, text: 'the dog' });
    host.handle({ type: 'learnTrace', id: 8, text: 'the dog' });
    host.handle({ type: 'learnTrace', id: 9, text: 'the dog', lr: 0.1 });
    host.handle({ type: 'trace', id: 10, text: '~~~' });
    const tr = got.find((m) => m.type === 'trace');
    assert.ok(tr && tr.type === 'trace' && tr.id === 7 && tr.trace.tokens.join('') === 'the dog');
    const lts = got.filter((m) => m.type === 'learnTrace');
    assert.equal(lts.length, 2);
    assert.ok(lts[0].type === 'learnTrace' && lts[0].trace.lr === 1e-3);
    assert.ok(lts[1].type === 'learnTrace' && lts[1].trace.lr === 0.1);
    assert.ok(transfers > 0);
    assert.equal(got.filter((m) => m.type === 'error').length, 1, 'unknown-only text reports an error');
  } finally {
    host.dispose();
  }
});
