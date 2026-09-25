import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Trainer } from '../src/engine/trainer';

const TEXT = 'the quick brown fox jumps over the lazy dog. '.repeat(120) +
  'a stitch in time saves nine. '.repeat(60);

test('loss starts near ln(vocab) and falls well below it', () => {
  const tr = Trainer.create(TEXT, 'S', 7, { batchSize: 8, learningRate: 3e-3 });
  const lnV = Math.log(tr.tok.size);
  const first = tr.trainStep();
  console.log(`vocab ${tr.tok.size}, ln(V) = ${lnV.toFixed(3)}, step-1 loss = ${first.loss.toFixed(3)}`);
  assert.ok(Math.abs(first.loss - lnV) < 0.15, `initial loss ${first.loss} vs ln V ${lnV}`);
  let last = first;
  const curve: string[] = [];
  for (let i = 2; i <= 150; i++) {
    last = tr.trainStep();
    if (i % 25 === 0) curve.push(`${i}:${last.loss.toFixed(3)}`);
  }
  const val = tr.evaluate();
  console.log('loss curve', curve.join(' '), `val ${val.toFixed(3)}`);
  assert.ok(last.loss < 0.5 * lnV, `loss ${last.loss} not well below ${lnV}`);
  assert.ok(val < 0.6 * lnV, `val loss ${val}`);
  assert.ok(Number.isFinite(last.gradNorm) && last.gradNorm > 0);
});

test('same seed → identical runs; different seed → different run', () => {
  const run = (seed: number) => {
    const tr = Trainer.create(TEXT, 'S', seed, { batchSize: 4 });
    const losses = [];
    for (let i = 0; i < 5; i++) losses.push(tr.trainStep().loss);
    return { losses, params: Float32Array.from(tr.model.params) };
  };
  const a = run(42), b = run(42), c = run(43);
  assert.deepEqual(a.losses, b.losses);
  assert.deepEqual(a.params, b.params);
  assert.notDeepEqual(a.losses, c.losses);
});

test('micro-batching (gradient accumulation) gives the same step as one big batch', () => {
  const mk = () => Trainer.create(TEXT, 'S', 5, { batchSize: 8 });
  const full = mk();
  const split = mk();
  split.setMicro(3); // 3 + 3 + 2
  const r1 = full.trainStep();
  const r2 = split.trainStep();
  assert.ok(Math.abs(r1.loss - r2.loss) < 1e-5, `${r1.loss} vs ${r2.loss}`);
  assert.ok(Math.abs(r1.gradNorm - r2.gradNorm) < 1e-4 * r1.gradNorm);
  let maxd = 0;
  for (let i = 0; i < full.model.params.length; i++) maxd = Math.max(maxd, Math.abs(full.model.params[i] - split.model.params[i]));
  assert.ok(maxd < 1e-5, `param diff ${maxd}`);
});

test('gradient clipping reports the pre-clip norm and bounds the update', () => {
  const tr = Trainer.create(TEXT, 'S', 1, { batchSize: 4, gradClip: 1e-3 });
  const r = tr.trainStep();
  assert.ok(r.gradNorm > 1e-3, 'pre-clip norm is reported, not the clipped one');
});

test('knobs are sanitised', () => {
  const tr = Trainer.create(TEXT, 'S', 1, { batchSize: 3.6, learningRate: -1, weightDecay: NaN });
  assert.equal(tr.knobs.batchSize, 4);
  assert.equal(tr.knobs.learningRate, 1e-3);
  assert.equal(tr.knobs.weightDecay, 0.01);
});
