/**
 * The UI's only door to the engine. Wraps the worker's message protocol
 * (src/engine/types.ts) in promises for request/response pairs and a small
 * event emitter for the stream of steps and snapshots.
 */
import type { ForwardTrace, FromWorker, LearnTrace, LiveKnobs, ModelConfig, SampleSettings, SizePreset, StepStats, ToWorker } from '../engine/types';

export interface WorkerLike {
  postMessage(msg: ToWorker, transfer?: Transferable[]): void;
  onmessage: ((ev: MessageEvent<FromWorker>) => void) | null;
  onerror?: ((ev: ErrorEvent) => void) | null;
  terminate(): void;
}

export type ReadyMsg = Extract<FromWorker, { type: 'ready' }>;
export type Snapshot = { step: number; loss: number; text: string };
export type ProbsResult = { top: { char: string; p: number }[]; rest: number };
export type AttentionResult = { tokens: string[]; attention: Float32Array[][] };
export type EmbeddingResult = { points: { char: string; x: number; y: number }[]; explained: [number, number] };
export type EvaluateResult = { valLoss: number; ablated: [number, number][] };
export type BenchResult = { stepsPerSec: Record<SizePreset, number>; recommended: SizePreset };
export type { ModelConfig, LiveKnobs, SampleSettings, SizePreset, StepStats };

export interface EngineEvents {
  ready: ReadyMsg;
  step: StepStats;
  snapshot: Snapshot;
  error: string;
}

type Pending = { resolve: (v: unknown) => void; reject: (e: Error) => void; kind: string };

export class EngineClient {
  private worker: WorkerLike;
  private nextId = 1;
  private pending = new Map<number, Pending>();
  /** Requests without an id in the protocol: one outstanding each. */
  private waiting: Partial<Record<'ready' | 'bench' | 'exported', Pending[]>> = {};
  private listeners = new Map<keyof EngineEvents, Set<(v: never) => void>>();

  constructor(worker: WorkerLike) {
    this.worker = worker;
    worker.onmessage = (ev) => this.receive(ev.data);
    if ('onerror' in worker) worker.onerror = (ev) => this.emit('error', ev.message || 'Worker crashed');
  }

  on<K extends keyof EngineEvents>(event: K, fn: (v: EngineEvents[K]) => void): () => void {
    let set = this.listeners.get(event);
    if (!set) { set = new Set(); this.listeners.set(event, set); }
    set.add(fn as (v: never) => void);
    return () => { set.delete(fn as (v: never) => void); };
  }

  private emit<K extends keyof EngineEvents>(event: K, v: EngineEvents[K]): void {
    this.listeners.get(event)?.forEach((fn) => (fn as (x: EngineEvents[K]) => void)(v));
  }

  private post(msg: ToWorker, transfer?: Transferable[]): void { this.worker.postMessage(msg, transfer); }

  private request<T>(kind: string, build: (id: number) => ToWorker): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject, kind });
      this.post(build(id));
    });
  }

  private waitFor<T>(kind: 'ready' | 'bench' | 'exported'): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      (this.waiting[kind] ??= []).push({ resolve: resolve as (v: unknown) => void, reject, kind });
    });
  }

  private settle(kind: 'ready' | 'bench' | 'exported', value: unknown): void {
    const list = this.waiting[kind];
    if (!list) return;
    this.waiting[kind] = [];
    for (const p of list) p.resolve(value);
  }

  private receive(msg: FromWorker): void {
    switch (msg.type) {
      case 'ready': this.settle('ready', msg); this.emit('ready', msg); return;
      case 'step': this.emit('step', msg.stats); return;
      case 'snapshot': this.emit('snapshot', { step: msg.step, loss: msg.loss, text: msg.text }); return;
      case 'bench': this.settle('bench', { stepsPerSec: msg.stepsPerSec, recommended: msg.recommended }); return;
      case 'exported': this.settle('exported', msg.data); return;
      case 'error': {
        this.emit('error', msg.message);
        const err = new Error(msg.message);
        for (const p of this.pending.values()) p.reject(err);
        this.pending.clear();
        for (const k of ['ready', 'bench', 'exported'] as const) { this.waiting[k]?.forEach((p) => p.reject(err)); this.waiting[k] = []; }
        return;
      }
      default: {
        // every other reply carries the request id (sample, probs, attention, embeddings, evaluate, trace, learnTrace…)
        const any = msg as { type: string; id?: number } & Record<string, unknown>;
        if (typeof any.id !== 'number') return;
        const p = this.pending.get(any.id);
        if (!p) return; // stale (superseded) request
        this.pending.delete(any.id);
        if (any.type === 'sample') { p.resolve(any.text); return; }
        const rest: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(any)) if (k !== 'type' && k !== 'id') rest[k] = v;
        p.resolve(rest);
        return;
      }
    }
  }

  // ------------------------------------------------------------ commands

  init(text: string, preset: SizePreset, knobs?: Partial<LiveKnobs>, seed?: number): Promise<ReadyMsg> {
    const p = this.waitFor<ReadyMsg>('ready');
    this.post({ type: 'init', text, preset, seed, knobs });
    return p;
  }
  train(running: boolean): void { this.post({ type: 'train', running }); }
  knobs(knobs: Partial<LiveKnobs>): void { this.post({ type: 'knobs', knobs }); }
  sample(prompt: string, settings: SampleSettings): Promise<string> {
    return this.request('sample', (id) => ({ type: 'sample', id, prompt, settings }));
  }
  probs(prompt: string, temperature: number): Promise<ProbsResult> {
    return this.request('probs', (id) => ({ type: 'probs', id, prompt, temperature }));
  }
  attention(text: string): Promise<AttentionResult> {
    return this.request('attention', (id) => ({ type: 'attention', id, text }));
  }
  embeddings(): Promise<EmbeddingResult> {
    return this.request('embeddings', (id) => ({ type: 'embeddings', id }));
  }
  ablate(layer: number, head: number, off: boolean): void { this.post({ type: 'ablate', layer, head, off }); }
  /**
   * Full forward-pass trace of `text` (embeddings, per-layer/head q, k, v, scores, softmax, MLP activations, residuals,
   * final probabilities). The raw shape is the engine's; src/ui/how/adapter.ts turns it into the chapter's view model.
   */
  trace(text: string): Promise<{ trace: ForwardTrace }> {
    return this.request('trace', (id) => ({ type: 'trace', id, text }));
  }
  /**
   * One plain SGD step of size `lr` on a CLONE of the weights (the live model is untouched): per-position loss before and
   * after, gradient norms per group, and readable weight slices before / gradient / after.
   */
  learnTrace(text: string, lr?: number): Promise<{ trace: LearnTrace }> {
    return this.request('learnTrace', (id) => ({ type: 'learnTrace', id, text, lr }));
  }
  evaluate(): Promise<EvaluateResult> {
    return this.request('evaluate', (id) => ({ type: 'evaluate', id }));
  }
  bench(): Promise<BenchResult> {
    const p = this.waitFor<BenchResult>('bench');
    this.post({ type: 'bench' });
    return p;
  }
  exportModel(): Promise<ArrayBuffer> {
    const p = this.waitFor<ArrayBuffer>('exported');
    this.post({ type: 'export' });
    return p;
  }
  importModel(data: ArrayBuffer): Promise<ReadyMsg> {
    const p = this.waitFor<ReadyMsg>('ready');
    this.post({ type: 'import', data }, [data]);
    return p;
  }
  /** Drop every outstanding request of one kind (e.g. probs while typing fast). */
  forget(kind: string): void {
    for (const [id, p] of this.pending) if (p.kind === kind) this.pending.delete(id);
  }
  terminate(): void { this.worker.terminate(); }
}
