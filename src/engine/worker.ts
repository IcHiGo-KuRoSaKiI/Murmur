/**
 * Web Worker entry: `new Worker(new URL('./engine/worker.ts', import.meta.url), { type: 'module' })`.
 * All logic lives in host.ts (testable in Node); this file only wires `self`.
 */
import type { FromWorker, ToWorker } from './types';
import { EngineHost } from './host';

interface WorkerScope {
  postMessage(msg: FromWorker, transfer?: Transferable[]): void;
  onmessage: ((ev: MessageEvent<ToWorker>) => void) | null;
}

const scope = self as unknown as WorkerScope;
const host = new EngineHost((msg, transfer) => scope.postMessage(msg, transfer ?? []));
scope.onmessage = (ev) => host.handle(ev.data);
