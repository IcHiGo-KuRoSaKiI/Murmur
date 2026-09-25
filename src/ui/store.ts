/** App state: one plain object plus a tiny emitter. Sections subscribe to what they draw. */
import { DEFAULT_KNOBS, type LiveKnobs, type SizePreset, type StepStats } from '../engine/types';
import { loadIndex, loadText, type CorpusMeta } from './corpora';
import type { BenchResult, EngineClient, ReadyMsg, Snapshot } from './engine-client';
import {
  capCustomText, clearAllData, deleteSavedSession, downsampleHistory, hasStoredTheme, loadSession,
  rememberModel, saveSession, sessionSize, setRememberPreference, type SessionRecord,
} from './session-store';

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
  sessionChecked: boolean;
  sessionAvailable: boolean;
  rememberModel: boolean;
  savedSession: SessionRecord | null;
  savedBytes: number;
  showResumeBanner: boolean;
  dataCleared: boolean;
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
  storage: void;
  toast: { text: string; error?: boolean };
}

export class Store {
  readonly state: AppState;
  private listeners = new Map<keyof Events, Set<(v: never) => void>>();
  private saveInFlight: Promise<void> | null = null;
  private autosaveTimer: number | null = null;
  private storagePaused = false;

  constructor(engine: EngineClient) {
    this.state = {
      engine, corpora: [], chosen: null, bench: null, preset: 'M', presetOverridden: false, model: null,
      running: false, building: false, steps: [], latest: null, snapshots: [], knobs: { ...DEFAULT_KNOBS }, markers: [],
      ablated: new Set(), clipHits: 0, sessionChecked: false, sessionAvailable: true, rememberModel: rememberModel(),
      savedSession: null, savedBytes: 0, showResumeBanner: false, dataCleared: false,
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
    const wasRunning = this.state.running;
    this.state.running = running;
    this.state.engine.train(running);
    this.emit('running', running);
    if (wasRunning && !running) void this.saveSessionNow();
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

  // ------------------------------------------------------- local sessions

  async initializeSessionStorage(): Promise<void> {
    const loaded = await loadSession();
    this.state.sessionChecked = true;
    this.state.sessionAvailable = loaded !== undefined;
    this.state.rememberModel = rememberModel();
    if (!this.state.rememberModel) {
      if (loaded) await deleteSavedSession();
      this.state.savedSession = null;
      this.state.savedBytes = 0;
    } else {
      this.state.savedSession = loaded ?? null;
      this.state.savedBytes = loaded ? sessionSize(loaded) : 0;
      this.state.showResumeBanner = !!loaded;
    }
    this.emit('storage', undefined);
    this.startAutosave();
  }

  private startAutosave(): void {
    if (this.autosaveTimer || typeof window === 'undefined') return;
    this.autosaveTimer = window.setInterval(() => {
      if (this.state.running) void this.saveSessionNow();
    }, 30_000);
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') void this.saveSessionNow();
    });
    window.addEventListener('pagehide', () => { void this.saveSessionNow(); });
  }

  saveSessionNow(): Promise<void> {
    if (this.storagePaused || !this.state.sessionChecked || !this.state.sessionAvailable || !this.state.rememberModel || !this.state.model) return Promise.resolve();
    if (this.saveInFlight) return this.saveInFlight;
    this.saveInFlight = this.performSave().finally(() => { this.saveInFlight = null; });
    return this.saveInFlight;
  }

  private async performSave(): Promise<void> {
    try {
      const model = await this.state.engine.exportModel();
      if (this.storagePaused) return;
      const chosen = this.state.chosen;
      const ownText = chosen?.id === 'own' ? capCustomText(chosen.text) : null;
      const corpusId = chosen && chosen.id !== 'own' && chosen.id !== 'loaded' ? chosen.id : null;
      const record: SessionRecord = {
        version: 1,
        savedAt: Date.now(),
        corpusId,
        customText: ownText,
        preset: this.state.preset,
        knobs: { ...this.state.knobs },
        step: this.state.latest?.step ?? 0,
        model,
        tape: this.state.snapshots.map((snapshot) => ({ ...snapshot })),
        lossHistory: downsampleHistory(this.state.steps),
      };
      if (!await saveSession(record)) {
        this.state.sessionAvailable = false;
        this.state.savedSession = null;
        this.state.savedBytes = 0;
      } else {
        this.state.savedSession = record;
        this.state.savedBytes = sessionSize(record);
        this.state.dataCleared = false;
      }
      this.emit('storage', undefined);
    } catch {
      // Export can race page shutdown. Saving is deliberately best effort.
    }
  }

  async setRememberModel(remember: boolean): Promise<void> {
    this.state.rememberModel = remember;
    setRememberPreference(remember);
    this.storagePaused = !remember;
    if (!remember) {
      await this.saveInFlight;
      if (await deleteSavedSession()) {
        this.state.savedSession = null;
        this.state.savedBytes = 0;
        this.state.showResumeBanner = false;
      } else {
        this.toast('I stopped saving, but the browser would not delete the saved model. Try Clear all data.', true);
      }
    }
    this.state.dataCleared = false;
    this.emit('storage', undefined);
  }

  async startFresh(): Promise<void> {
    this.storagePaused = true;
    await this.saveInFlight;
    if (await deleteSavedSession()) {
      this.state.savedSession = null;
      this.state.savedBytes = 0;
      this.state.showResumeBanner = false;
    } else {
      this.toast('The browser would not delete the saved model. Try Clear all data.', true);
    }
    this.storagePaused = !this.state.rememberModel;
    this.emit('storage', undefined);
  }

  async clearAllDeviceData(): Promise<void> {
    this.storagePaused = true;
    await this.saveInFlight;
    const previous = this.state.savedSession;
    const cleared = await clearAllData();
    this.state.rememberModel = rememberModel();
    if (cleared) {
      this.state.savedSession = null;
      this.state.savedBytes = 0;
      this.state.showResumeBanner = false;
      this.state.dataCleared = true;
    } else {
      const remaining = await loadSession();
      this.state.savedSession = remaining === undefined ? previous : remaining;
      this.state.savedBytes = this.state.savedSession ? sessionSize(this.state.savedSession) : 0;
      this.state.dataCleared = false;
      this.toast('I could not clear everything. Close other Murmur tabs, check this browser’s storage permissions, and try again.', true);
    }
    this.storagePaused = !this.state.rememberModel;
    this.emit('storage', undefined);
  }

  hasThemeChoice(): boolean { return hasStoredTheme(); }
  storageChanged(): void { this.emit('storage', undefined); }

  async resumeSavedSession(): Promise<boolean> {
    const record = this.state.savedSession;
    if (!record || this.state.building) return false;
    let chosen: ChosenText | null = null;
    try {
      if (record.corpusId) {
        let meta = this.state.corpora.find((item) => item.id === record.corpusId);
        if (!meta) meta = (await loadIndex()).find((item) => item.id === record.corpusId);
        if (!meta) throw new Error('I could not find the saved training text. Pick it again to continue.');
        chosen = { id: meta.id, title: meta.title, text: await loadText(meta), license: meta.license, source: meta.source };
      } else if (record.customText != null) {
        chosen = { id: 'own', title: 'your text', text: record.customText, license: 'yours' };
      } else if (this.state.chosen?.id === 'own' && this.state.chosen.text.length >= 2) {
        chosen = this.state.chosen;
      } else {
        this.toast('This pasted text was too large to keep. Paste the same text again, then press Resume.', true);
        return false;
      }

      this.chooseText(chosen);
      this.setPreset(record.preset, true);
      this.state.building = true; this.emit('building', true);
      await this.state.engine.init(chosen.text, record.preset, { ...record.knobs });
      this.state.building = true; this.emit('building', true);
      await this.state.engine.importModel(record.model.slice(0));

      this.state.steps = record.lossHistory.map((step) => ({ ...step }));
      this.state.latest = this.state.steps.length ? this.state.steps[this.state.steps.length - 1] : null;
      this.state.snapshots = [];
      this.emit('reset', undefined);
      for (const step of this.state.steps) this.emit('step', step);
      for (const snapshot of record.tape) {
        const restored = { ...snapshot };
        this.state.snapshots.push(restored);
        this.emit('snapshot', restored);
      }
      this.state.running = false;
      this.state.building = false;
      this.state.showResumeBanner = false;
      this.emit('building', false);
      this.emit('running', false);
      this.emit('storage', undefined);
      this.toast(`Welcome back. I restored step ${record.step.toLocaleString('en-US')} and left it paused.`);
      return true;
    } catch (error) {
      this.state.building = false; this.emit('building', false);
      this.toast((error as Error).message, true);
      return false;
    }
  }
}
