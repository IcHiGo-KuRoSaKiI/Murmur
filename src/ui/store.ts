/** App state: one plain object plus a tiny emitter. Sections subscribe to what they draw. */
import { DEFAULT_KNOBS, type LiveKnobs, type SizePreset, type StepStats } from '../engine/types';
import type { BenchResult, EngineClient, ReadyMsg, Snapshot } from './engine-client';
import type { CorpusMeta } from './corpora';

export interface ChosenText { id: string; title: string; text: string; license?: string; source?: string }

/** A change the visitor made to a knob, marked on the loss chart. */
export interface Marker { step: number; label: string }

export interface AppState {
  engine: EngineClient;
  corpora: CorpusMeta[];
  chosen: ChosenText | null;
  bench: BenchResult | null;
  preset: SizePreset;
  presetOverridden: boolean;
  model: ReadyMsg | null;
  running: boolean;
  building: boolean;
  steps: StepStats[];
  latest: StepStats | null;
  snapshots: Snapshot[];
  knobs: LiveKnobs;
  markers: Marker[];
  ablated: Set<string>;
  clipHits: number;
}

export interface Events {
  corpora: CorpusMeta[];
  corpus: ChosenText | null;
  bench: BenchResult;
  preset: SizePreset;
  building: boolean;
  ready: ReadyMsg;
  step: StepStats;
  snapshot: Snapshot;
  running: boolean;
  knobs: LiveKnobs;
  ablation: Set<string>;
  reset: void;
  toast: { text: string; error?: boolean };
}

export class Store {
  readonly state: AppState;
  private listeners = new Map<keyof Events, Set<(v: never) => void>>();

  constructor(engine: EngineClient) {
    this.state = {
      engine, corpora: [], chosen: null, bench: null, preset: 'M', presetOverridden: false, model: null,
      running: false, building: false, steps: [], latest: null, snapshots: [], knobs: { ...DEFAULT_KNOBS }, markers: [],
      ablated: new Set(), clipHits: 0,
    };
    engine.on('ready', (m) => {
      this.state.model = m;
      this.state.knobs = { ...m.knobs };
      this.state.steps = []; this.state.latest = null; this.state.snapshots = []; this.state.markers = []; this.state.ablated = new Set();
      this.state.clipHits = 0; this.state.building = false; this.state.running = false;
      this.emit('reset', undefined);
      this.emit('ready', m);
      this.emit('knobs', this.state.knobs);
      this.emit('running', false);
    });
    engine.on('step', (st) => {
      this.state.steps.push(st);
      this.state.latest = st;
      if (this.state.knobs.gradClip > 0 && st.gradNorm > this.state.knobs.gradClip) this.state.clipHits++;
      this.emit('step', st);
    });
    engine.on('snapshot', (snap) => { this.state.snapshots.push(snap); this.emit('snapshot', snap); });
    engine.on('error', (message) => { this.state.building = false; this.emit('building', false); this.toast(message, true); });
  }

  on<K extends keyof Events>(event: K, fn: (v: Events[K]) => void): () => void {
    let set = this.listeners.get(event);
    if (!set) { set = new Set(); this.listeners.set(event, set); }
    set.add(fn as (v: never) => void);
    return () => { set.delete(fn as (v: never) => void); };
  }
  emit<K extends keyof Events>(event: K, v: Events[K]): void {
    this.listeners.get(event)?.forEach((fn) => (fn as (x: Events[K]) => void)(v));
  }
  toast(text: string, error = false): void { this.emit('toast', { text, error }); }

  // ------------------------------------------------------------- actions

  chooseText(t: ChosenText | null): void { this.state.chosen = t; this.emit('corpus', t); }

  setPreset(p: SizePreset, overridden: boolean): void {
    this.state.preset = p; this.state.presetOverridden = overridden; this.emit('preset', p);
  }

  async build(): Promise<void> {
    const { chosen, engine, preset } = this.state;
    if (!chosen || this.state.building) return;
    if (chosen.text.length < 200) { this.toast('I need at least a few hundred characters to learn anything.', true); return; }
    this.state.building = true; this.emit('building', true);
    if (this.state.running) engine.train(false);
    try {
      await engine.init(chosen.text, preset, { ...DEFAULT_KNOBS });
      this.setRunning(true);
    } catch (e) {
      this.state.building = false; this.emit('building', false);
      this.toast((e as Error).message, true);
    }
  }

  setRunning(running: boolean): void {
    if (!this.state.model) return;
    this.state.running = running;
    this.state.engine.train(running);
    this.emit('running', running);
  }

  setKnobs(patch: Partial<LiveKnobs>, label?: string): void {
    Object.assign(this.state.knobs, patch);
    this.state.engine.knobs(patch);
    if (label && this.state.latest) this.state.markers.push({ step: this.state.latest.step, label });
    this.emit('knobs', this.state.knobs);
  }

  setAblated(layer: number, head: number, off: boolean): void {
    const k = `${layer}:${head}`;
    if (off) this.state.ablated.add(k); else this.state.ablated.delete(k);
    this.state.engine.ablate(layer, head, off);
    this.emit('ablation', this.state.ablated);
  }

  restoreAllHeads(): void {
    for (const k of [...this.state.ablated]) { const [l, hd] = k.split(':').map(Number); this.setAblated(l, hd, false); }
  }

  lnVocab(): number { return this.state.model ? Math.log(this.state.model.config.vocabSize) : Math.log(65); }
}
