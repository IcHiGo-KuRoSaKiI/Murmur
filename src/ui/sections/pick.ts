/** 1. Pick a text, measure the device, choose a size, build. */
import { SIZE_PRESETS, type SizePreset } from '../../engine/types';
import { COPY } from '../copy';
import { BLURB, loadText, type CorpusMeta } from '../corpora';
import { clear, h } from '../dom';
import { fmtCount, fmtInt, fmtRate } from '../format';
import { explainPick, watchablePreset } from '../preset-policy';
import type { Store } from '../store';

const PRESETS: SizePreset[] = ['S', 'M', 'L'];

export function estimateParams(preset: SizePreset, vocab: number): number {
  const p = SIZE_PRESETS[preset]; const d = p.dModel;
  return vocab * d + p.ctx * d + p.nLayer * (12 * d * d + 13 * d) + 2 * d;
}

export function pickSection(store: Store): HTMLElement {
  const grid = h('div', { class: 'corpus-grid', role: 'group', 'aria-label': 'Texts to train on' });
  const ownArea = h('textarea', { id: 'own-text', placeholder: 'Paste your text here…', spellcheck: 'false' });
  const ownCount = h('output', null, '0 characters');
  const ownField = h('div', { class: 'field corpus-own', hidden: true },
    h('label', { for: 'own-text' }, 'Your own text', ownCount),
    ownArea,
    h('div', { class: 'hint' }, COPY.pick.own));
  const preview = h('div', { class: 'corpus-preview', hidden: true });
  const benchBars = h('div', { class: 'bench-bars' });
  const benchText = h('p', { class: 'hint' }, 'Measuring your device…');
  const seg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Model size' });
  const sizeText = h('div', { class: 'hint' });
  const buildBtn = h('button', { class: 'btn btn--primary', type: 'button', disabled: true }, 'Build and start training');
  const buildHint = h('span', { class: 'hint' }, 'Pick a text first.');
  const status = h('span', { class: 'status-pill' }, h('i'), 'no model yet');

  const tiles = new Map<string, HTMLButtonElement>();
  let ownTile: HTMLButtonElement;

  function renderTiles(): void {
    clear(grid);
    for (const m of store.state.corpora) {
      const t = h('button', { class: 'corpus', type: 'button', 'aria-pressed': 'false' },
        h('span', { class: 'corpus__title' }, m.title),
        h('span', { class: 'corpus__meta' }, h('b', null, fmtCount(m.chars) + ' chars'), h('span', null, m.vocab + ' distinct')),
      );
      t.title = BLURB[m.id] ?? '';
      t.addEventListener('click', () => choosePreset(m));
      tiles.set(m.id, t); grid.appendChild(t);
    }
    ownTile = h('button', { class: 'corpus corpus--own', type: 'button', 'aria-pressed': 'false' },
      h('span', { class: 'corpus__title' }, 'Your own'),
      h('span', { class: 'corpus__meta' }, h('span', null, 'paste anything')));
    ownTile.addEventListener('click', chooseOwn);
    grid.appendChild(ownTile);
  }

  function press(id: string | null): void {
    for (const [k, t] of tiles) t.setAttribute('aria-pressed', String(k === id));
    ownTile.setAttribute('aria-pressed', String(id === 'own'));
  }

  async function choosePreset(m: CorpusMeta): Promise<void> {
    press(m.id); ownField.hidden = true;
    preview.hidden = false; preview.textContent = 'Loading…';
    try {
      const text = await loadText(m);
      if (tiles.get(m.id)?.getAttribute('aria-pressed') !== 'true') return; // changed mind meanwhile
      store.chooseText({ id: m.id, title: m.title, text, license: m.license, source: m.source });
      preview.textContent = text.slice(0, 420);
    } catch (e) { store.toast((e as Error).message, true); }
  }

  function chooseOwn(): void {
    press('own'); ownField.hidden = false; preview.hidden = true; ownArea.focus();
    applyOwn();
  }
  function applyOwn(): void {
    const text = ownArea.value;
    ownCount.textContent = `${fmtInt(text.length)} characters · ${new Set(text).size} distinct`;
    store.chooseText(text.trim().length ? { id: 'own', title: 'your text', text, license: 'yours' } : null);
  }
  ownArea.addEventListener('input', applyOwn);

  function renderSeg(): void {
    clear(seg);
    for (const p of PRESETS) {
      const b = h('button', { type: 'button', 'aria-pressed': String(store.state.preset === p) }, p, ' ', h('span', { class: 'hint' }, `· ${p === 'S' ? '50k' : p === 'M' ? '105k' : '450k'}`));
      b.addEventListener('click', () => store.setPreset(p, true));
      seg.appendChild(b);
    }
    const b = store.state.bench;
    const mine = b ? watchablePreset(b) : null;
    sizeText.textContent = COPY.pick.sizes[store.state.preset] + (mine && store.state.presetOverridden && mine !== store.state.preset ? ` (I would have picked ${mine}.)` : '');
  }

  function renderBench(): void {
    const b = store.state.bench; clear(benchBars);
    if (!b) { benchText.textContent = 'Measuring your device…'; return; }
    const max = Math.max(...PRESETS.map((p) => b.stepsPerSec[p]), 1);
    for (const p of PRESETS) {
      const v = b.stepsPerSec[p];
      benchBars.appendChild(h('div', { class: 'bench-bar' + (p === b.recommended ? ' is-pick' : '') },
        h('span', null, `${p} · `, h('b', { class: 'v' }, fmtRate(v)), ' steps/s'),
        h('i', null, h('b', { style: { '--w': ((v / max) * 100).toFixed(0) + '%' } }))));
    }
    benchText.textContent = explainPick(b, store.state.presetOverridden ? watchablePreset(b) : store.state.preset);
  }

  function renderBuild(): void {
    const c = store.state.chosen;
    buildBtn.disabled = !c || store.state.building;
    buildBtn.textContent = store.state.building ? 'Building…' : store.state.model ? 'Rebuild from scratch' : 'Build and start training';
    if (!c) { buildHint.textContent = 'Pick a text first.'; return; }
    const vocab = new Set(c.text).size;
    buildHint.textContent = `${store.state.preset}: about ${fmtCount(estimateParams(store.state.preset, vocab))} weights · ${vocab} distinct characters in “${c.title}”`;
  }

  buildBtn.addEventListener('click', () => { void store.build(); });

  store.on('corpora', renderTiles);
  store.on('corpus', renderBuild);
  store.on('preset', () => { renderSeg(); renderBuild(); });
  store.on('bench', () => { renderBench(); renderSeg(); });
  store.on('building', renderBuild);
  store.on('ready', (m) => {
    renderBuild();
    status.className = 'status-pill is-ok';
    status.replaceChildren(h('i'), `${fmtCount(m.params)} weights · ${m.config.nLayer}×${m.config.nHead} heads · ${m.config.vocabSize} chars`);
  });
  store.on('running', (r) => { status.classList.toggle('is-live', r); });

  renderTiles(); renderSeg(); renderBench(); renderBuild();

  return h('section', { class: 'section', id: 'pick' },
    h('div', { class: 'section__label' }, '01 · Pick a text'),
    h('h2', null, 'What should it learn from?'),
    h('p', { class: 'lede' }, COPY.pick.lede),
    h('div', { class: 'split split--wide' },
      h('div', { class: 'prose' },
        h('h3', null, 'Your device decides the size'),
        h('p', null, COPY.pick.device),
        h('p', null, 'All three are the same architecture. Bigger means more layers, wider vectors and a longer memory of what came before — and more arithmetic per step.'),
      ),
      h('div', null,
        h('div', { class: 'instrument' },
          h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Training text'), status),
          grid, ownField, preview),
        h('div', { class: 'instrument' },
          h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Model size for this device')),
          h('div', { class: 'device' }, benchBars, benchText, h('div', { class: 'device__row' }, seg), sizeText),
          h('div', { class: 'build-row' }, buildBtn, buildHint)),
      ),
    ),
  );
}
