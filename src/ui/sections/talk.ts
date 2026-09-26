/** 4. Talk to it: prompt, temperature, top-k, generation, live next-character odds. */
import { DEFAULT_SAMPLING } from '../../engine/types';
import { COPY } from '../copy';
import { debounce, h, watchVisible } from '../dom';
import { reducedMotion } from '../theme';
import type { Store } from '../store';
import { probBars } from '../widgets/prob-bars';
import { slider } from '../widgets/slider';

export function talkSection(store: Store): HTMLElement {
  const settings = { ...DEFAULT_SAMPLING };
  const prompt = h('input', { type: 'text', id: 'prompt', placeholder: 'Type a few words…', autocomplete: 'off', autocapitalize: 'off', maxlength: 200 });
  const genBtn = h('button', { class: 'btn btn--primary', type: 'button' }, 'Write');
  const out = h('pre');
  const outBox = h('div', { class: 'sample-out', 'aria-live': 'polite' }, out);
  const bars = probBars();
  const probsTitle = h('span', { class: 'hint' }, 'after nothing');

  const temp = slider({ id: 'temp', label: 'Temperature', min: 0.1, max: 2, step: 0.05, value: settings.temperature, format: (v) => v.toFixed(2), scale: ['0.1 · safe', '0.8', '2.0 · wild'], onInput: (v) => { settings.temperature = v; askProbs(); } });
  const topk = slider({ id: 'topk', label: 'Top-k', min: 0, max: 40, step: 1, value: settings.topK, format: (v) => (v === 0 ? 'all' : String(v)), scale: ['all', '20', '40'], onInput: (v) => { settings.topK = v; } });
  const len = slider({ id: 'len', label: 'Length', min: 40, max: 400, step: 20, value: settings.length, format: (v) => `${v} chars`, scale: ['40', '200', '400'], onInput: (v) => { settings.length = v; } });

  let typing: number | null = null;
  let visible = false;
  let busy = false;

  function reveal(promptText: string, full: string): void {
    if (typing) cancelAnimationFrame(typing);
    const body = full.startsWith(promptText) ? full.slice(promptText.length) : full;
    out.replaceChildren(h('span', { class: 'prompt' }, promptText));
    const span = h('span'); out.appendChild(span);
    if (reducedMotion()) { span.textContent = body; return; }
    const caret = h('span', { class: 'caret', 'aria-hidden': 'true' }); out.appendChild(caret);
    let n = 0; let last = performance.now();
    const tick = (now: number) => {
      n = Math.min(body.length, n + (now - last) * 0.09); last = now;
      span.textContent = body.slice(0, Math.floor(n));
      if (n < body.length) typing = requestAnimationFrame(tick); else { caret.remove(); typing = null; }
    };
    typing = requestAnimationFrame(tick);
  }

  async function generate(): Promise<void> {
    if (!store.state.model || busy) return;
    busy = true; genBtn.disabled = true; genBtn.textContent = 'Writing…';
    try {
      const p = prompt.value;
      const text = await store.state.engine.sample(p, { ...settings });
      reveal(p, text);
    } catch (e) { store.toast((e as Error).message, true); }
    finally { busy = false; genBtn.disabled = false; genBtn.textContent = 'Write'; }
  }

  const askProbs = debounce(async () => {
    if (!store.state.model || !visible) return;
    store.state.engine.forget('probs');
    try {
      const r = await store.state.engine.probs(prompt.value, settings.temperature);
      bars.update(r);
      const tail = prompt.value.slice(-12);
      probsTitle.textContent = tail ? `after “${tail}”` : 'after nothing (start of text)';
    } catch { /* superseded */ }
  }, 120);

  prompt.addEventListener('input', askProbs);
  prompt.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); void generate(); } });
  genBtn.addEventListener('click', () => { void generate(); });

  // keep the bars honest while it trains
  let poll: ReturnType<typeof setInterval> | null = null;
  const schedule = () => {
    if (poll) clearInterval(poll); poll = null;
    if (visible && store.state.running) poll = setInterval(askProbs, 2000);
  };
  store.on('running', schedule);
  store.on('ready', () => {
    const c = store.state.chosen;
    if (c && !prompt.value) {
      const line = c.text.split('\n').map((l) => l.trim()).find((l) => l.length > 20) ?? '';
      prompt.value = line.split(' ').slice(0, 3).join(' ') + ' ';
    }
    out.replaceChildren(h('span', { class: 'viewer__empty' }, 'Press Write. Early on it babbles; give it a minute and try again.'));
    bars.reset(); askProbs(); schedule();
  });

  const box = h('div', { class: 'locked', 'data-lock': 'Build a model first.' },
    h('div', { class: 'instrument' },
      h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Prompt')),
      h('div', { class: 'talk' },
        h('div', { class: 'field' }, h('label', { for: 'prompt' }, 'Start it off'), h('div', { style: { display: 'flex', gap: '8px' } }, prompt, genBtn)),
        h('div', { class: 'knobs' }, temp.el, topk.el, len.el),
        outBox)),
    h('div', { class: 'instrument' },
      h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'What comes next?'), probsTitle),
      bars.el),
  );
  store.on('ready', () => box.classList.remove('locked'));
  watchVisible(box, (v) => { visible = v; schedule(); if (v) askProbs(); });

  return h('section', { class: 'section', id: 'talk' },
    h('div', { class: 'section__label' }, '05 · Talk to it'),
    h('h2', null, 'One character at a time.'),
    h('p', { class: 'lede' }, COPY.talk.lede),
    h('div', { class: 'split' },
      h('div', { class: 'prose' },
        h('h3', null, 'Temperature'), h('p', null, COPY.talk.temperature),
        h('h3', null, 'Top-k'), h('p', null, COPY.talk.topk),
        h('h3', null, 'The bars'), h('p', null, COPY.talk.probs)),
      box),
  );
}
