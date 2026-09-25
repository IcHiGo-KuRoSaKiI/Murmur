/** 5. Look inside: attention, the embedding map, brain surgery. */
import { COPY } from '../copy';
import { clear, debounce, h, watchVisible } from '../dom';
import { fmtLoss } from '../format';
import type { Store } from '../store';
import { attentionView } from '../widgets/attention-view';
import { embeddingMap } from '../widgets/embedding-map';
import type { AttentionResult } from '../engine-client';

export function insideSection(store: Store): HTMLElement {
  // ---------------------------------------------------------------- attention
  const attnInput = h('input', { type: 'text', id: 'attn-text', maxlength: 32, autocomplete: 'off', autocapitalize: 'off', spellcheck: 'false' });
  const layerSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Layer' });
  const headSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Head' });
  const view = attentionView();
  let layer = 0, head = 0;
  let attn: AttentionResult | null = null;
  let attnVisible = false;

  function segs(): void {
    const m = store.state.model; if (!m) return;
    clear(layerSeg); clear(headSeg);
    for (let l = 0; l < m.config.nLayer; l++) {
      const b = h('button', { type: 'button', 'aria-pressed': String(l === layer) }, `L${l + 1}`);
      b.addEventListener('click', () => { layer = l; segs(); showHead(); });
      layerSeg.appendChild(b);
    }
    for (let hd = 0; hd < m.config.nHead; hd++) {
      const b = h('button', { type: 'button', 'aria-pressed': String(hd === head) }, `H${hd + 1}`);
      b.addEventListener('click', () => { head = hd; segs(); showHead(); });
      headSeg.appendChild(b);
    }
  }
  function showHead(): void {
    if (!attn) return;
    const m = attn.attention[layer]?.[head];
    if (m) view.update(attn.tokens, m);
  }
  const fetchAttention = debounce(async () => {
    if (!store.state.model || !attnVisible) return;
    const text = attnInput.value;
    if (text.length < 2) return;
    store.state.engine.forget('attention');
    try { attn = await store.state.engine.attention(text); showHead(); } catch { /* superseded */ }
  }, 150);
  attnInput.addEventListener('input', fetchAttention);

  // --------------------------------------------------------------- embeddings
  const map = embeddingMap();
  const mapBtn = h('button', { class: 'btn btn--sm', type: 'button' }, 'Refresh');
  let mapVisible = false;
  let mapBusy = false;
  async function fetchMap(): Promise<void> {
    if (!store.state.model || mapBusy) return;
    mapBusy = true;
    try { map.update(await store.state.engine.embeddings()); } catch { /* ignore */ } finally { mapBusy = false; }
  }
  mapBtn.addEventListener('click', () => { void fetchMap(); });

  // ------------------------------------------------------------------ surgery
  const grid = h('div', { class: 'head-grid' });
  const dBase = h('b', null, '—'), dNow = h('b', null, '—'), dDelta = h('b', null, '—');
  const deltaBox = h('div', { class: 'delta' },
    h('div', null, dBase, h('span', null, 'val loss, all heads')),
    h('div', null, dNow, h('span', null, 'val loss, now')),
    h('div', null, dDelta, h('span', null, 'cost of the cut')));
  const evalBtn = h('button', { class: 'btn btn--sm', type: 'button' }, 'Measure again');
  const restoreBtn = h('button', { class: 'btn btn--sm', type: 'button' }, 'All heads back on');
  const cmpBtn = h('button', { class: 'btn', type: 'button' }, 'Write with and without');
  const cmpA = h('pre'), cmpB = h('pre');
  const compare = h('div', { class: 'compare', hidden: true },
    h('div', null, h('div', { class: 'lbl' }, 'all heads on'), h('div', { class: 'sample-out' }, cmpA)),
    h('div', null, h('div', { class: 'lbl' }, 'with your cuts'), h('div', { class: 'sample-out' }, cmpB)));
  const surgeryHint = h('div', { class: 'hint' });
  let evalBusy = false;

  function renderGrid(): void {
    const m = store.state.model; if (!m) return;
    clear(grid);
    grid.style.setProperty('--heads', String(m.config.nHead));
    grid.appendChild(h('div', { class: 'head-grid__row' }, h('span'), ...Array.from({ length: m.config.nHead }, (_, i) => h('span', null, `head ${i + 1}`))));
    for (let l = 0; l < m.config.nLayer; l++) {
      const row = h('div', { class: 'head-grid__row' }, h('span', null, `layer ${l + 1}`));
      for (let hd = 0; hd < m.config.nHead; hd++) {
        const off = store.state.ablated.has(`${l}:${hd}`);
        const b = h('button', { class: 'head', type: 'button', 'aria-pressed': String(off), 'aria-label': `Layer ${l + 1} head ${hd + 1}${off ? ', off' : ', on'}` }, off ? 'off' : 'on');
        b.addEventListener('click', () => { store.setAblated(l, hd, !off); });
        row.appendChild(b);
      }
      grid.appendChild(row);
    }
    const n = store.state.ablated.size;
    surgeryHint.textContent = n ? `${n} head${n > 1 ? 's' : ''} off. Training continues without ${n > 1 ? 'them' : 'it'}.` : 'Tap a head to switch it off.';
  }

  /**
   * A fair comparison: measure with every head on, then with the cuts, back to
   * back on the same weights (the worker handles messages in order, so the two
   * evaluations are at most a few training steps apart).
   */
  async function evaluate(): Promise<void> {
    const eng = store.state.engine;
    if (!store.state.model || evalBusy) return;
    evalBusy = true; evalBtn.disabled = true;
    const cuts = [...store.state.ablated].map((k) => k.split(':').map(Number) as [number, number]);
    try {
      for (const [l, hd] of cuts) eng.ablate(l, hd, false);
      const base = eng.evaluate();
      for (const [l, hd] of cuts) eng.ablate(l, hd, true);
      const now = cuts.length ? eng.evaluate() : base;
      const [b, n] = await Promise.all([base, now]);
      dBase.textContent = fmtLoss(b.valLoss);
      dNow.textContent = fmtLoss(n.valLoss);
      const d = n.valLoss - b.valLoss;
      dDelta.textContent = cuts.length ? (d >= 0 ? '+' : '') + d.toFixed(3) : '—';
      dDelta.className = d > 0.01 ? 'worse' : d < -0.01 ? 'better' : '';
    } catch (e) { store.toast((e as Error).message, true); }
    finally { evalBusy = false; evalBtn.disabled = false; }
  }
  const evaluateSoon = debounce(() => { void evaluate(); }, 350);

  async function compareSamples(): Promise<void> {
    const m = store.state.model; if (!m) return;
    cmpBtn.disabled = true; compare.hidden = false; cmpA.textContent = '…'; cmpB.textContent = '…';
    const cuts = [...store.state.ablated].map((k) => k.split(':').map(Number) as [number, number]);
    const c = store.state.chosen;
    const line = c?.text.split('\n').map((l) => l.trim()).find((l) => l.length > 20) ?? '';
    const p = line.split(' ').slice(0, 3).join(' ') + ' ';
    const settings = { temperature: 0.7, topK: 0, length: 160 };
    try {
      // messages are handled in order: heads on → sample → heads back off → sample
      for (const [l, hd] of cuts) store.state.engine.ablate(l, hd, false);
      const a = store.state.engine.sample(p, settings);
      for (const [l, hd] of cuts) store.state.engine.ablate(l, hd, true);
      const b = store.state.engine.sample(p, settings);
      // the engine returns only the new text; show the prompt in front of it
      const show = (pre: HTMLElement, text: string) => pre.replaceChildren(h('span', { class: 'prompt' }, p), text.startsWith(p) ? text.slice(p.length) : text);
      show(cmpA, await a); show(cmpB, await b);
    } catch (e) { store.toast((e as Error).message, true); }
    finally { cmpBtn.disabled = false; }
  }

  evalBtn.addEventListener('click', () => { void evaluate(); });
  restoreBtn.addEventListener('click', () => store.restoreAllHeads());
  cmpBtn.addEventListener('click', () => { void compareSamples(); });

  // --------------------------------------------------------------- wiring
  let attnPoll: ReturnType<typeof setInterval> | null = null;
  let mapPoll: ReturnType<typeof setInterval> | null = null;
  const schedule = () => {
    if (attnPoll) clearInterval(attnPoll); attnPoll = null;
    if (mapPoll) clearInterval(mapPoll); mapPoll = null;
    if (store.state.running && attnVisible) attnPoll = setInterval(fetchAttention, 3000);
    if (store.state.running && mapVisible) mapPoll = setInterval(() => { void fetchMap(); }, 2500);
  };

  const body = h('div', { class: 'locked', 'data-lock': 'Build a model first.' },
    h('div', { class: 'instrument' },
      h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Attention · one head at a time')),
      h('div', { class: 'attn' },
        h('div', { class: 'field' }, h('label', { for: 'attn-text' }, 'A short sentence (up to 32 characters)'), attnInput),
        h('div', { class: 'picker-row' }, h('span', { class: 'lbl' }, 'layer'), layerSeg, h('span', { class: 'lbl' }, 'head'), headSeg),
        view.el)),
    h('div', { class: 'instrument' },
      h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Embedding map · PCA of the character table'), mapBtn),
      map.el),
    h('div', { class: 'instrument' },
      h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Brain surgery · switch heads off'), h('div', { class: 'controls' }, evalBtn, restoreBtn)),
      h('div', { class: 'surgery' }, grid, surgeryHint, deltaBox, h('div', null, cmpBtn), compare)),
  );

  store.on('ready', () => {
    body.classList.remove('locked');
    layer = 0; head = 0; attn = null;
    dBase.textContent = '—'; dNow.textContent = '—'; dDelta.textContent = '—'; dDelta.className = '';
    compare.hidden = true;
    const c = store.state.chosen;
    const line = c?.text.split('\n').map((l) => l.trim()).find((l) => l.length >= 24) ?? 'the quick brown fox';
    attnInput.value = line.slice(0, Math.min(28, store.state.model?.config.ctx ?? 28));
    segs(); renderGrid(); map.reset();
    fetchAttention(); void fetchMap(); evaluateSoon(); schedule();
  });
  store.on('ablation', () => { renderGrid(); evaluateSoon(); fetchAttention(); });
  store.on('running', schedule);
  watchVisible(view.el, (v) => { attnVisible = v; if (v) fetchAttention(); schedule(); });
  watchVisible(map.el, (v) => { mapVisible = v; if (v) void fetchMap(); schedule(); });

  return h('section', { class: 'section', id: 'inside' },
    h('div', { class: 'section__label' }, '05 · Look inside'),
    h('h2', null, 'Where it looks, what it thinks a letter is, and what each part is for.'),
    h('div', { class: 'split' },
      h('div', { class: 'prose' },
        h('h3', null, 'Attention'), ...COPY.inside.attention.map((t) => h('p', null, t)),
        h('h3', null, 'Embeddings'), ...COPY.inside.embeddings.map((t) => h('p', null, t)),
        h('h3', null, 'Brain surgery'), ...COPY.inside.surgery.map((t) => h('p', null, t))),
      body),
  );
}
