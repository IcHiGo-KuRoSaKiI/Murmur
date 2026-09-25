import type { LiveKnobs, SizePreset, StepStats } from '../engine/types';
import type { Snapshot } from './engine-client';

export const SESSION_TTL_MS = 24 * 60 * 60 * 1000;
export const MAX_CUSTOM_TEXT_BYTES = 1024 * 1024;
export const MAX_LOSS_POINTS = 400;
export const REMEMBER_KEY = 'murmur-remember';

const DB_NAME = 'murmur';
const DB_VERSION = 1;
const STORE_NAME = 'session';
const RECORD_KEY = 'current';
const encoder = new TextEncoder();

export interface SessionRecord {
  version: 1;
  savedAt: number;
  corpusId: string | null;
  customText: string | null;
  preset: SizePreset;
  knobs: LiveKnobs;
  step: number;
  model: ArrayBuffer;
  tape: Snapshot[];
  lossHistory: StepStats[];
}

export function isExpired(savedAt: number, now: number): boolean {
  return !Number.isFinite(savedAt) || now - savedAt > SESSION_TTL_MS;
}

export function textBytes(text: string): number { return encoder.encode(text).byteLength; }

export function capCustomText(text: string): string | null {
  return textBytes(text) <= MAX_CUSTOM_TEXT_BYTES ? text : null;
}

function metadata(record: SessionRecord): Omit<SessionRecord, 'model'> {
  const { model: _model, ...rest } = record;
  return rest;
}

/** A compact binary representation used for deterministic size accounting. */
export function serialiseSession(record: SessionRecord): Uint8Array {
  const json = encoder.encode(JSON.stringify(metadata(record)));
  const out = new Uint8Array(4 + json.byteLength + record.model.byteLength);
  new DataView(out.buffer).setUint32(0, json.byteLength, true);
  out.set(json, 4);
  out.set(new Uint8Array(record.model), 4 + json.byteLength);
  return out;
}

export function sessionSize(record: SessionRecord): number {
  const jsonBytes = encoder.encode(JSON.stringify(metadata(record))).byteLength;
  return 4 + jsonBytes + record.model.byteLength;
}

function evenly(indices: number[], count: number): number[] {
  if (count <= 0) return [];
  if (indices.length <= count) return indices;
  if (count === 1) return [indices[indices.length - 1]];
  const picked: number[] = [];
  for (let i = 0; i < count; i++) picked.push(indices[Math.round((i * (indices.length - 1)) / (count - 1))]);
  return picked;
}

/** Keeps validation readings, endpoints, and an even view of the train curve. */
export function downsampleHistory(steps: StepStats[], limit = MAX_LOSS_POINTS): StepStats[] {
  if (limit <= 0 || !steps.length) return [];
  if (steps.length <= limit) return steps.map((step) => ({ ...step }));

  const validation: number[] = [];
  const trainOnly: number[] = [];
  steps.forEach((step, index) => (step.valLoss == null ? trainOnly : validation).push(index));

  const selected = new Set<number>();
  selected.add(0);
  selected.add(steps.length - 1);
  const validationCandidates = validation.filter((index) => !selected.has(index));
  const validationBudget = Math.min(validationCandidates.length, Math.max(0, limit - selected.size));
  for (const index of evenly(validationCandidates, validationBudget)) selected.add(index);
  const trainCandidates = trainOnly.filter((index) => !selected.has(index));
  const trainBudget = Math.min(trainCandidates.length, Math.max(0, limit - selected.size));
  for (const index of evenly(trainCandidates, trainBudget)) selected.add(index);

  if (selected.size > limit) {
    const trimmed = evenly([...selected].sort((a, b) => a - b), limit);
    return trimmed.map((index) => ({ ...steps[index] }));
  }
  return [...selected].sort((a, b) => a - b).map((index) => ({ ...steps[index] }));
}

function validRecord(value: unknown): value is SessionRecord {
  if (!value || typeof value !== 'object') return false;
  const r = value as Partial<SessionRecord>;
  return r.version === 1 && Number.isFinite(r.savedAt) && typeof r.step === 'number' && r.model instanceof ArrayBuffer
    && (r.corpusId === null || typeof r.corpusId === 'string')
    && (r.customText === null || typeof r.customText === 'string')
    && (r.preset === 'S' || r.preset === 'M' || r.preset === 'L')
    && !!r.knobs && Array.isArray(r.tape) && Array.isArray(r.lossHistory);
}

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') { reject(new Error('IndexedDB unavailable')); return; }
    let request: IDBOpenDBRequest;
    try { request = indexedDB.open(DB_NAME, DB_VERSION); } catch (error) { reject(error); return; }
    request.onupgradeneeded = () => {
      try {
        if (!request.result.objectStoreNames.contains(STORE_NAME)) request.result.createObjectStore(STORE_NAME);
      } catch (error) { reject(error); }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('Could not open local storage'));
    request.onblocked = () => reject(new Error('Local storage is blocked'));
  });
}

function transaction<T>(db: IDBDatabase, mode: IDBTransactionMode, run: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    let tx: IDBTransaction;
    let request: IDBRequest<T>;
    let result: T;
    try {
      tx = db.transaction(STORE_NAME, mode);
      request = run(tx.objectStore(STORE_NAME));
    } catch (error) { reject(error); return; }
    request.onsuccess = () => { result = request.result; };
    request.onerror = () => reject(request.error ?? new Error('Local storage request failed'));
    tx.oncomplete = () => resolve(result);
    tx.onabort = () => reject(tx.error ?? new Error('Local storage transaction stopped'));
    tx.onerror = () => reject(tx.error ?? new Error('Local storage transaction failed'));
  });
}

export async function saveSession(record: SessionRecord): Promise<boolean> {
  let db: IDBDatabase | null = null;
  try {
    db = await openDatabase();
    await transaction(db, 'readwrite', (store) => store.put(record, RECORD_KEY));
    return true;
  } catch { return false; }
  finally { try { db?.close(); } catch { /* blocked storage */ } }
}

/** undefined means storage is unavailable; null means it is available and empty. */
export async function loadSession(now = Date.now()): Promise<SessionRecord | null | undefined> {
  let db: IDBDatabase | null = null;
  try {
    db = await openDatabase();
    const value = await transaction(db, 'readonly', (store) => store.get(RECORD_KEY));
    if (value == null) return null;
    if (!validRecord(value) || isExpired(value.savedAt, now)) {
      try { await transaction(db, 'readwrite', (store) => store.delete(RECORD_KEY)); } catch { /* best effort */ }
      return null;
    }
    return value;
  } catch { return undefined; }
  finally { try { db?.close(); } catch { /* blocked storage */ } }
}

export async function deleteSavedSession(): Promise<boolean> {
  let db: IDBDatabase | null = null;
  try {
    db = await openDatabase();
    await transaction(db, 'readwrite', (store) => store.delete(RECORD_KEY));
    return true;
  } catch { return false; }
  finally { try { db?.close(); } catch { /* blocked storage */ } }
}

export async function clearAllData(): Promise<boolean> {
  let databaseCleared = false;
  let localCleared = false;
  try {
    databaseCleared = await new Promise<boolean>((resolve) => {
      if (typeof indexedDB === 'undefined') { resolve(true); return; }
      let request: IDBOpenDBRequest;
      try { request = indexedDB.deleteDatabase(DB_NAME); } catch { resolve(false); return; }
      request.onsuccess = () => resolve(true);
      request.onerror = () => resolve(false);
      request.onblocked = () => resolve(false);
    });
  } catch { databaseCleared = false; }
  try {
    if (typeof localStorage === 'undefined') throw new Error('localStorage unavailable');
    const keys: string[] = [];
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (key?.startsWith('murmur-')) keys.push(key);
    }
    for (const key of keys) localStorage.removeItem(key);
    localCleared = true;
  } catch { localCleared = false; }
  return databaseCleared && localCleared;
}

export async function storedBytes(): Promise<number> {
  try {
    const record = await loadSession();
    if (record) return sessionSize(record);
    if (record === null) return 0;
  } catch { /* estimate below */ }
  try {
    if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
      return (await navigator.storage.estimate()).usage ?? 0;
    }
  } catch { /* no estimate */ }
  return 0;
}

export function rememberModel(): boolean {
  try { return localStorage.getItem(REMEMBER_KEY) !== 'false'; } catch { return true; }
}

export function setRememberPreference(value: boolean): boolean {
  try { localStorage.setItem(REMEMBER_KEY, String(value)); return true; } catch { return false; }
}

export function hasStoredTheme(): boolean {
  try { return localStorage.getItem('murmur-theme') !== null; } catch { return false; }
}
