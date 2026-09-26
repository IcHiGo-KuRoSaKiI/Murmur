/**
 * The engine side of the ToWorker/FromWorker protocol, independent of the
 * Worker global so it can be tested in Node. worker.ts wires it to `self`.
 *
 * Training runs continuously while `running`, one micro-batch at a time in
 * ~25 ms slices that yield to the event loop (MessageChannel), so knob
 * changes, requests and pause are handled promptly. The micro-batch size
 * adapts so one micro-batch stays under ~40 ms on slow devices.
 */
import {
  DEFAULT_KNOBS, SIZE_PRESETS, type FromWorker, type LiveKnobs, type SizePreset, type StepStats, type ToWorker,
} from './types';
import { CharTokenizer } from './data';
import { Rng } from './rng';
import { Trainer, VAL_SEQS, sanitizeKnobs, type StepResult } from './trainer';
import { exportModel, importModel } from './serialize';
import { benchAll } from './bench';
import { learnTrace, traceBuffers, traceForward } from './explain';

export type Post = (msg: FromWorker, transfer?: Transferable[]) => void;

const SLICE_MS = 25;
const MICRO_TARGET_MS = 40;
const STEP_EMIT_MS = 100;
const VAL_EVERY = 50;
const SNAPSHOT_STEPS = [0, 10, 25, 50, 100, 200, 400];
const SNAPSHOT_EVERY = 400;
const SNAPSHOT_LEN = 120;
const SNAPSHOT_SEED = 4242;
const SNAPSHOT_TEMP = 0.8;
const MAX_SAMPLE_LEN = 4000;

/** Steps at which a film-strip snapshot is taken: 0, 10, 25, 50, 100, 200, 400, then every 400. */
export function isSnapshotStep(step: number): boolean {
  return SNAPSHOT_STEPS.includes(step) || (step > 400 && step % SNAPSHOT_EVERY === 0);
}

export class EngineHost {
  private tr: Trainer | null = null;
  private text: string | null = null;
  private seed = 1337;
  private knobs: LiveKnobs = { ...DEFAULT_KNOBS };
  private running = false;
  private benchBusy = false;
  private scheduled = false;
  private disposed = false;
  private readonly chan: MessageChannel;
  private rng = new Rng(1);
  // stats
  private sps = 0;
  private lastStepAt = 0;
  private lastEmitAt = -Infinity;
  private msPerSeq = 0;
  private val: { from: number; sum: number; r: StepResult } | null = null;

  constructor(private readonly post: Post) {
    this.chan = new MessageChannel();
    this.chan.port1.onmessage = () => this.tick();
  }

  dispose(): void {
    this.disposed = true;
    this.running = false;
    this.chan.port1.onmessage = null;
    this.chan.port1.close();
    this.chan.port2.close();
  }

  /** Handle one message from the UI. Errors are reported as {type:'error'}. */
  handle(msg: ToWorker): void {
    try {
      this.dispatch(msg);
    } catch (e) {
      this.post({ type: 'error', message: e instanceof Error ? e.message : String(e) });
    }
  }

  private need(): Trainer {
    if (!this.tr) throw new Error('No model yet: send init (or import) first.');
    return this.tr;
  }

  private dispatch(msg: ToWorker): void {
    switch (msg.type) {
      case 'init': {
        if (typeof msg.text !== 'string' || msg.text.length < 2) throw new Error('Training text needs at least 2 characters.');
        if (!Object.prototype.hasOwnProperty.call(SIZE_PRESETS, msg.preset)) throw new Error(`Unknown size preset: ${String(msg.preset)}`);
        this.seed = Number.isFinite(msg.seed) ? (msg.seed as number) : 1337;
        this.knobs = sanitizeKnobs(this.knobs, msg.knobs);
        this.text = msg.text;
        this.tr = Trainer.create(msg.text, msg.preset, this.seed, this.knobs);
        this.resetRun();
        this.postReady();
        this.snapshot(this.tr.evaluate());
        this.schedule();
        return;
      }
      case 'train': {
        this.running = !!msg.running;
        if (this.running) {
          const tr = this.need();
          if (!tr.canTrain) { this.running = false; throw new Error('No training text for this model: send init.'); }
          this.lastStepAt = 0; // don't count the pause in steps/s
          this.schedule();
        }
        return;
      }
      case 'knobs': {
        this.knobs = sanitizeKnobs(this.knobs, msg.knobs);
        if (this.tr) this.tr.knobs = { ...this.knobs };
        return;
      }
      case 'sample': {
        const tr = this.need();
        const s = msg.settings;
        const len = Math.max(0, Math.min(MAX_SAMPLE_LEN, Math.floor(s.length)));
        const text = tr.sample(msg.prompt, len, s.temperature, Math.floor(s.topK), this.rng.int(2 ** 31));
        this.post({ type: 'sample', id: msg.id, text });
        return;
      }
      case 'probs': {
        const tr = this.need();
        const p = tr.model.nextProbs(tr.promptTokens(msg.prompt), msg.temperature);
        const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, 12);
        const top = order.map((i) => ({ char: tr.tok.vocab[i], p: p[i] }));
        const rest = Math.max(0, 1 - top.reduce((acc, t) => acc + t.p, 0));
        this.post({ type: 'probs', id: msg.id, top, rest });
        return;
      }
      case 'attention': {
        const tr = this.need();
        const kept = tr.tok.keptChars(msg.text).slice(0, tr.model.config.ctx);
        if (kept.length === 0) {
          this.post({ type: 'attention', id: msg.id, tokens: [], attention: [] });
          return;
        }
        const attention = tr.model.attention(tr.tok.encode(kept.join('')));
        const transfer = attention.flat().map((a) => a.buffer as ArrayBuffer);
        this.post({ type: 'attention', id: msg.id, tokens: kept, attention }, transfer);
        return;
      }
      case 'embeddings': {
        const tr = this.need();
        const { xy, explained } = tr.model.embeddingPCA();
        const points = tr.tok.vocab.map((char, i) => ({ char, x: xy[2 * i], y: xy[2 * i + 1] }));
        this.post({ type: 'embeddings', id: msg.id, points, explained });
        return;
      }
      case 'ablate': {
        const tr = this.need();
        const { nLayer, nHead } = tr.model.config;
        if (!Number.isInteger(msg.layer) || msg.layer < 0 || msg.layer >= nLayer ||
            !Number.isInteger(msg.head) || msg.head < 0 || msg.head >= nHead) {
          throw new Error(`No head L${msg.layer}H${msg.head} in a ${nLayer}×${nHead} model.`);
        }
        tr.model.setHead(msg.layer, msg.head, !!msg.off);
        return;
      }
      case 'evaluate': {
        const tr = this.need();
        if (!tr.canTrain) throw new Error('No validation text for this model: send init.');
        this.post({ type: 'evaluate', id: msg.id, valLoss: tr.evaluate(), ablated: tr.model.ablatedHeads() });
        return;
      }
      case 'trace': {
        const tr = this.need();
        const trace = traceForward(tr.model, tr.tok, String(msg.text ?? ''));
        this.post({ type: 'trace', id: msg.id, trace }, traceBuffers(trace));
        return;
      }
      case 'learnTrace': {
        const tr = this.need();
        const lr = typeof msg.lr === 'number' ? msg.lr : tr.knobs.learningRate;
        const trace = learnTrace(tr.model, tr.tok, String(msg.text ?? ''), lr);
        this.post({ type: 'learnTrace', id: msg.id, trace }, traceBuffers(trace));
        return;
      }
      case 'bench': {
        void this.runBench();
        return;
      }
      case 'export': {
        const tr = this.need();
        const data = exportModel(tr.model, tr.tok.vocab, { step: tr.step });
        this.post({ type: 'exported', data }, [data]);
        return;
      }
      case 'import': {
        const { model, vocab, meta } = importModel(msg.data);
        const tr = new Trainer(model, new CharTokenizer(vocab), this.text, this.seed, this.knobs);
        if (typeof meta.step === 'number' && meta.step >= 0) tr.step = Math.floor(meta.step);
        this.tr = tr;
        this.resetRun();
        if (!tr.canTrain) this.running = false;
        this.postReady();
        this.schedule();
        return;
      }
      default: {
        const t = (msg as { type?: unknown }).type;
        throw new Error(`Unknown message type: ${String(t)}`);
      }
    }
  }

  private resetRun(): void {
    this.val = null;
    this.sps = 0;
    this.lastStepAt = 0;
    this.lastEmitAt = -Infinity;
    this.msPerSeq = 0;
    this.rng = new Rng(this.seed ^ 0x2545f491);
  }

  private postReady(): void {
    const tr = this.need();
    this.post({
      type: 'ready', config: { ...tr.model.config }, vocab: [...tr.tok.vocab], params: tr.model.numParams,
      knobs: { ...tr.knobs }, trainChars: tr.split?.trainChars ?? 0, valChars: tr.split?.valChars ?? 0,
    });
  }

  private snapshot(loss: number): void {
    const tr = this.need();
    const text = tr.sample('\n', SNAPSHOT_LEN, SNAPSHOT_TEMP, 0, SNAPSHOT_SEED);
    this.post({ type: 'snapshot', step: tr.step, loss, text });
  }

  private schedule(): void {
    if (this.scheduled || this.disposed || !this.running || this.benchBusy) return;
    this.scheduled = true;
    this.chan.port2.postMessage(0);
  }

  private tick(): void {
    this.scheduled = false;
    const tr = this.tr;
    if (!this.running || !tr || this.benchBusy || this.disposed) return;
    const t0 = performance.now();
    try {
      do {
        if (this.val) this.valSlice(tr);
        else this.trainSlice(tr);
      } while (this.running && performance.now() - t0 < SLICE_MS);
    } catch (e) {
      this.running = false;
      this.post({ type: 'error', message: e instanceof Error ? e.message : String(e) });
      return;
    }
    this.schedule();
  }

  private trainSlice(tr: Trainer): void {
    const t = performance.now();
    const r = tr.microStep();
    const dt = performance.now() - t;
    // adapt the micro-batch so one slice of work stays short on slow devices
    const per = dt / Math.max(1, tr.lastMicro);
    this.msPerSeq = this.msPerSeq === 0 ? per : 0.8 * this.msPerSeq + 0.2 * per;
    tr.setMicro(MICRO_TARGET_MS / this.msPerSeq);
    if (r) this.onStep(r);
  }

  private valSlice(tr: Trainer): void {
    const v = this.val!;
    const n = tr.microCap;
    v.sum += tr.valChunk(v.from, n);
    v.from += n;
    if (v.from >= VAL_SEQS) {
      this.val = null;
      this.emit(v.r, v.sum / (VAL_SEQS * tr.model.config.ctx));
      if (isSnapshotStep(v.r.step)) this.snapshot(v.r.loss);
    }
  }

  private onStep(r: StepResult): void {
    const now = performance.now();
    if (this.lastStepAt > 0) {
      const inst = 1000 / Math.max(1e-3, now - this.lastStepAt);
      this.sps = this.sps === 0 ? inst : 0.85 * this.sps + 0.15 * inst;
    }
    this.lastStepAt = now;
    if (r.step % VAL_EVERY === 0) {
      this.val = { from: 0, sum: 0, r }; // step message goes out with its valLoss when done
      return;
    }
    if (now - this.lastEmitAt >= STEP_EMIT_MS) this.emit(r);
    if (isSnapshotStep(r.step)) this.snapshot(r.loss);
  }

  private emit(r: StepResult, valLoss?: number): void {
    this.lastEmitAt = performance.now();
    const stats: StepStats = {
      step: r.step, loss: r.loss, tokensSeen: r.tokensSeen, stepsPerSec: this.sps,
      gradNorm: r.gradNorm, learningRate: r.learningRate,
    };
    if (valLoss !== undefined) stats.valLoss = valLoss;
    this.post({ type: 'step', stats });
  }

  private async runBench(): Promise<void> {
    if (this.benchBusy) return;
    this.benchBusy = true;
    try {
      const vocab = this.tr?.model.config.vocabSize ?? 65;
      const yieldFn = () => new Promise<void>((res) => setTimeout(res, 0));
      const { stepsPerSec, recommended } = await benchAll(vocab, yieldFn);
      this.post({ type: 'bench', stepsPerSec: stepsPerSec as Record<SizePreset, number>, recommended });
    } catch (e) {
      this.post({ type: 'error', message: e instanceof Error ? e.message : String(e) });
    } finally {
      this.benchBusy = false;
      this.lastStepAt = 0;
      this.schedule();
    }
  }
}
