// UI entry.
import './ui/styles/fonts.css';
import './ui/styles/app.css';
import { mountApp } from './ui/app';
import { EngineClient } from './ui/engine-client';
import { Store } from './ui/store';

const worker = new Worker(new URL('./engine/worker.ts', import.meta.url), { type: 'module' });
const engine = new EngineClient(worker);
const store = new Store(engine);
mountApp(document.querySelector('#app')!, store);
