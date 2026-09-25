import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EngineHost, isSnapshotStep } from '../src/engine/host';
import type { FromWorker } from '../src/engine/types';

const TEXT = 'Shall I compare thee to a summer\'s day?\nThou art more lovely and more temperate.\n'.repeat(40);

type Msg<K extends FromWorker['type']> = Extract<FromWorker, { type: K }>;

function harness() {
  const got: FromWorker[] = [];
  const waiters: { pred: (m: FromWorker) => boolean; res: (m: FromWorker) => void }[] = [];
  const host = new EngineHost((m) => {
    got.push(m);
    for (let i = waiters.length - 1; i >= 0; i--) if (waiters[i].pred(m)) { waiters[i].res(m); waiters.splice(i, 1); }
  });
  const next = <K extends FromWorker['type']>(type: K, pred: (m: Msg<K>) => boolean = () => true, ms = 20000) =>
    new Promise<Msg<K>>((res, rej) => {
      const hit = got.find((m) => m.type === type && pred(m as Msg<K>));
      if (hit) { got.splice(got.indexOf(hit), 1); res(hit as Msg<K>); return; }
      const timer = setTimeout(() => rej(new Error(`timeout waiting for ${type}`)), ms);
      waiters.push({
        pred: (m) => m.type === type && pred(m as Msg<K>),
        res: (m) => { clearTimeout(timer); got.splice(got.indexOf(m), 1); res(m as Msg<K>); },
      });
    });
  return { host, got, next };
}

test('snapshot schedule', () => {
  const at = Array.from({ length: 1300 }, (_, i) => i).filter(isSnapshotStep);
  assert.deepEqual(at, [0, 10, 25, 50, 100, 200, 400, 800, 1200]);
});

test('worker protocol end to end (init, train, knobs, requests, ablate, export/import)', async () => {
  const { host, next, got } = harness();
  try {
    host.handle({ type: 'init', text: TEXT, preset: 'S', seed: 3, knobs: { batchSize: 8 } });
    const ready = await next('ready');
    assert.equal(ready.config.nLayer, 2);
    assert.equal(ready.vocab.length, ready.config.vocabSize);
    assert.equal(ready.knobs.batchSize, 8);
    assert.ok(ready.trainChars > ready.valChars && ready.valChars > 0);
    const snap0 = await next('snapshot', (m) => m.step === 0);
    assert.equal(snap0.text.length, 120);

    host.handle({ type: 'train', running: true });
    const s1 = await next('step');
    assert.ok(s1.stats.step >= 1 && Number.isFinite(s1.stats.loss));
    await next('snapshot', (m) => m.step === 10);

    // requests are answered while training runs
    const t0 = performance.now();
    host.handle({ type: 'knobs', knobs: { learningRate: 2e-3 } });
    host.handle({ type: 'sample', id: 1, prompt: 'Shall ', settings: { temperature: 0.8, topK: 5, length: 50 } });
    const sample = await next('sample', (m) => m.id === 1);
    assert.equal(sample.text.length, 50);
    console.log(`sample answered in ${(performance.now() - t0).toFixed(1)} ms while training`);

    host.handle({ type: 'probs', id: 2, prompt: 'thee', temperature: 1 });
    const probs = await next('probs');
    assert.equal(probs.top.length, 12);
    const total = probs.top.reduce((a, t) => a + t.p, 0) + probs.rest;
    assert.ok(Math.abs(total - 1) < 1e-6);
    for (let i = 1; i < probs.top.length; i++) assert.ok(probs.top[i - 1].p >= probs.top[i].p);

    host.handle({ type: 'attention', id: 3, text: 'Shall I☃ compare' });
    const att = await next('attention');
    assert.deepEqual(att.tokens.join(''), 'Shall I compare');
    assert.equal(att.attention.length, 2);
    assert.equal(att.attention[0][0].length, att.tokens.length ** 2);

    host.handle({ type: 'embeddings', id: 4 });
    const emb = await next('embeddings');
    assert.equal(emb.points.length, ready.vocab.length);

    const withLr = await next('step', (m) => m.stats.learningRate === 2e-3);
    assert.ok(withLr.stats.stepsPerSec > 0);
    const withVal = await next('step', (m) => m.stats.valLoss !== undefined);
    assert.equal(withVal.stats.step % 50, 0);

    host.handle({ type: 'evaluate', id: 5 });
    const e1 = await next('evaluate');
    host.handle({ type: 'ablate', layer: 1, head: 2, off: true });
    host.handle({ type: 'evaluate', id: 6 });
    const e2 = await next('evaluate', (m) => m.id === 6);
    assert.deepEqual(e2.ablated, [[1, 2]]);
    assert.notEqual(e1.valLoss, e2.valLoss);
    host.handle({ type: 'ablate', layer: 9, head: 0, off: true });
    await next('error');

    host.handle({ type: 'train', running: false });
    host.handle({ type: 'export' });
    const ex = await next('exported');
    assert.ok(ex.data.byteLength > 2 * ready.params);
    host.handle({ type: 'import', data: ex.data });
    const ready2 = await next('ready');
    assert.deepEqual(ready2.vocab, ready.vocab);
    assert.equal(ready2.params, ready.params);
    // no stray errors
    assert.equal(got.filter((m) => m.type === 'error').length, 0);
  } finally {
    host.dispose();
  }
});

test('requests before init report an error; bad import reports an error', async () => {
  const { host, next } = harness();
  try {
    host.handle({ type: 'sample', id: 1, prompt: 'x', settings: { temperature: 1, topK: 0, length: 5 } });
    assert.match((await next('error')).message, /init/);
    host.handle({ type: 'import', data: new ArrayBuffer(10) });
    assert.match((await next('error')).message, /Murmur model/);
  } finally {
    host.dispose();
  }
});

test('bench: all presets timed, recommendation is the largest preset ≥ 2 steps/s', async () => {
  const { benchAll, recommend } = await import('../src/engine/bench');
  const r = await benchAll(40, () => Promise.resolve(), 50);
  console.log('quick bench (steps/s @ batch 16):', r.stepsPerSec, 'recommended', r.recommended);
  for (const p of ['S', 'M', 'L'] as const) assert.ok(r.stepsPerSec[p] > 0);
  assert.equal(r.recommended, recommend(r.stepsPerSec));
  assert.equal(recommend({ S: 10, M: 3, L: 1 }), 'M');
  assert.equal(recommend({ S: 1, M: 0.5, L: 0.1 }), 'S');
  assert.equal(recommend({ S: 50, M: 20, L: 2.5 }), 'L');
});
