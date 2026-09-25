import { test } from 'node:test';
import assert from 'node:assert/strict';
import type { StepStats } from '../src/engine/types';
import {
  MAX_CUSTOM_TEXT_BYTES, SESSION_TTL_MS, capCustomText, downsampleHistory, isExpired,
  serialiseSession, sessionSize, textBytes, type SessionRecord,
} from '../src/ui/session-store';

function step(n: number, val = false): StepStats {
  return {
    step: n, loss: 4 - n / 1000, valLoss: val ? 4.1 - n / 1000 : undefined,
    tokensSeen: n * 64, stepsPerSec: 20, gradNorm: 0.8, learningRate: 1e-3,
  };
}

function record(modelBytes = 16): SessionRecord {
  return {
    version: 1, savedAt: 123, corpusId: 'sonnets', customText: null, preset: 'M',
    knobs: { learningRate: 1e-3, batchSize: 16, weightDecay: 0.01, gradClip: 1 },
    step: 2, model: new Uint8Array(modelBytes).fill(7).buffer,
    tape: [{ step: 0, loss: 4, text: 'abc' }], lossHistory: [step(1), step(2, true)],
  };
}

test('sessions expire only after 24 hours', () => {
  const savedAt = 10_000;
  assert.equal(isExpired(savedAt, savedAt + SESSION_TTL_MS), false);
  assert.equal(isExpired(savedAt, savedAt + SESSION_TTL_MS + 1), true);
  assert.equal(isExpired(Number.NaN, savedAt), true);
});

test('serialization contains metadata followed by the exact model bytes', () => {
  const r = record(5);
  new Uint8Array(r.model).set([1, 2, 3, 4, 5]);
  const bytes = serialiseSession(r);
  const jsonLength = new DataView(bytes.buffer).getUint32(0, true);
  const metadata = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + jsonLength))) as { corpusId: string; step: number };
  assert.equal(metadata.corpusId, 'sonnets');
  assert.equal(metadata.step, 2);
  assert.deepEqual([...bytes.subarray(4 + jsonLength)], [1, 2, 3, 4, 5]);
  assert.equal(sessionSize(r), bytes.byteLength);
});

test('size accounting counts UTF-8 metadata and model bytes', () => {
  const plain = record(8);
  const unicode = { ...plain, customText: '🍓'.repeat(10), corpusId: null };
  assert.equal(textBytes('🍓'), 4);
  assert.ok(sessionSize(unicode) > sessionSize(plain) + 30);
});

test('custom text is kept through the exact 1 MB boundary', () => {
  const exact = 'a'.repeat(MAX_CUSTOM_TEXT_BYTES);
  assert.equal(capCustomText(exact), exact);
  assert.equal(capCustomText(exact + 'a'), null);
  assert.equal(capCustomText('🍓'.repeat(MAX_CUSTOM_TEXT_BYTES / 4 + 1)), null);
});

test('loss history is capped at 400 and keeps endpoints and validation readings', () => {
  const source = Array.from({ length: 1000 }, (_, i) => step(i, i % 50 === 0));
  const sampled = downsampleHistory(source);
  assert.equal(sampled.length, 400);
  assert.equal(sampled[0].step, 0);
  assert.equal(sampled.at(-1)?.step, 999);
  for (const validation of source.filter((item) => item.valLoss != null)) {
    assert.ok(sampled.some((item) => item.step === validation.step && item.valLoss === validation.valLoss));
  }
  assert.ok(sampled.every((item, i) => i === 0 || sampled[i - 1].step < item.step));
});

test('downsampling returns independent points and respects small limits', () => {
  const source = [step(1), step(2, true), step(3)];
  const copied = downsampleHistory(source, 10);
  copied[0].loss = 99;
  assert.notEqual(source[0].loss, copied[0].loss);
  assert.equal(downsampleHistory(source, 0).length, 0);
  assert.ok(downsampleHistory(Array.from({ length: 20 }, (_, i) => step(i)), 2).length <= 2);
});
