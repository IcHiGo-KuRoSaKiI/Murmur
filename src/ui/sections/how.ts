/** 4. How it actually works: a guided, scrubbable walk through one forward pass and one learning step, on the real model's numbers. */
import { COPY } from '../copy';
import { clear, debounce, h, watchVisible } from '../dom';
import { fmtInt, glyph } from '../format';
import { toForwardView, toLearnView } from '../how/adapter';
import { miniForward, miniLearn } from '../how/mini-model';
import { stepPlayer, type StepData } from '../how/player';
import { interestingNeuron } from '../how/select';
import { FORWARD_STEPS } from '../how/steps-forward';
import { LEARN_STEPS } from '../how/steps-learn';
import type { ForwardView, LearnView } from '../how/types';
import type { Store } from '../store';

const MAX_CHARS = 16;
/** The "helps" demo tries these in turn and keeps the first step that lowers the loss; "too big" always uses the last one. */
const HELP_LRS = [0.1, 0.03, 0.01, 0.003];
const OVERSHOOT_LR = 0.5;
type Demo = 'help' | 'overshoot';

/** A few ordinary words from the training text (past the title page), cut at a word boundary, so every character is in the vocabulary. */
export function pickSentence(text: string): string {
  const lines = text.split('\n').map((l) => l.trim());
  const from = Math.floor(lines.length * 0.05);
  const words = (l: string) => (l.match(/ /g)?.length ?? 0) >= 2;
  const plain = (l: string) => l.length >= MAX_CHARS && words(l) && /^[A-Za-z][a-z' ]+$/.test(l);
  const loose = (l: string) => l.length >= MAX_CHARS && words(l) && /^[a-z][a-z ,.'’;:-]+$/i.test(l);
  const line = lines.slice(from).find(plain) ?? lines.slice(from).find(loose) ?? lines.find(loose) ?? 'the cat sat on';
  const cut = line.slice(0, MAX_CHARS + 1);
  const atSpace = cut.lastIndexOf(' ');
  return (atSpace > 8 ? cut.slice(0, atSpace) : cut.slice(0, MAX_CHARS)).trim();
}

export function howSection(store: Store): HTMLElement {
  const input = h('input', { type: 'text', id: 'how-text', maxlength: MAX_CHARS, autocomplete: 'off', autocapitalize: 'off', spellcheck: 'false', value: 'the cat sat on' });
  const posChips = h('div', { class: 'chips pos-chips', role: 'group', 'aria-label': 'Character to follow' });
  const layerSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Layer' });
  const headSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Head' });
  const lrSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Demonstration step size' });
  const sourcePill = h('span', { class: 'status-pill' }, h('i'), 'illustrative numbers');
  const refreshBtn = h('button', { class: 'btn btn--sm', type: 'button' }, 'Re-read the weights');
  const hint = h('div', { class: 'hint' });

  let fwd: ForwardView | null = null;
  let learn: LearnView | null = null;
  let pos = 0, layer = 0, head = 0;
  let demo: Demo = 'help';
  let usedLr: number | null = null; // the step size the last learning trace actually used
  let traceSeq = 0, learnSeq = 0;

  const data = (): StepData | null => {
    if (!fwd) return null;
    const k = store.state.knobs;
    return {
      fwd, learn, pos: Math.min(pos, fwd.tokens.length - 1), layer: Math.min(layer, fwd.nLayer - 1), head: Math.min(head, fwd.nHead - 1),
      neuron: interestingNeuron(fwd), stepsPerSec: store.state.latest?.stepsPerSec ?? 0, modelStep: store.state.latest?.step ?? 0,
      knobs: { learningRate: k.learningRate, batchSize: k.batchSize, gradClip: k.gradClip },
    };
  };
  let player: ReturnType<typeof stepPlayer> | null = null;
  player = stepPlayer([...FORWARD_STEPS, ...LEARN_STEPS], data, (i) => {
    // fresh numbers when the visitor comes back to the start or reaches the learning part
    if (player && (i === 0 || i === FORWARD_STEPS.length)) void refresh();
  });
  const redraw = () => player?.redraw();

  function renderPickers(): void {
    clear(posChips); clear(layerSeg); clear(headSeg); clear(lrSeg);
    if (!fwd) return;
    fwd.tokens.forEach((ch, i) => {
      const b = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(i === pos), 'aria-label': `Follow “${glyph(ch)}” at position ${i + 1}` }, glyph(ch));
      b.addEventListener('click', () => { pos = i; renderPickers(); redraw(); });
      posChips.appendChild(b);
    });
    for (let l = 0; l < fwd.nLayer; l++) {
      const b = h('button', { type: 'button', 'aria-pressed': String(l === layer) }, `L${l + 1}`);
      b.addEventListener('click', () => { layer = l; renderPickers(); redraw(); });
      layerSeg.appendChild(b);
    }
    for (let hd = 0; hd < fwd.nHead; hd++) {
      const b = h('button', { type: 'button', 'aria-pressed': String(hd === head) }, `H${hd + 1}`);
      b.addEventListener('click', () => { head = hd; renderPickers(); redraw(); });
      headSeg.appendChild(b);
    }
    (['help', 'overshoot'] as Demo[]).forEach((mode) => {
      const size = mode === 'overshoot' ? OVERSHOOT_LR : demo === 'help' && usedLr != null ? usedLr : HELP_LRS[0];
      const b = h('button', { type: 'button', 'aria-pressed': String(mode === demo) }, mode === 'help' ? `a nudge that helps · ${size}` : `too big · ${size}`);
      b.addEventListener('click', () => { demo = mode; renderPickers(); void refreshLearn(); });
      lrSeg.appendChild(b);
    });
  }

  function setSource(): void {
    const real = fwd?.source === 'model';
    sourcePill.className = 'status-pill' + (real ? ' is-ok' : '');
    sourcePill.replaceChildren(h('i'), real ? `real model · step ${fmtInt(store.state.latest?.step ?? 0)}` : 'illustrative numbers — build a model above to see the real ones');
    hint.textContent = real
      ? `Every number here is read from the model training above (${fwd!.C}-wide vectors, ${fwd!.nHead} heads, ${fwd!.nLayer} layers). The learning step runs on a copy of the weights with a much bigger nudge than the training loop's own, so the change is visible.`
      : `No model yet, so these screens use a tiny stand-in (${fwd?.C ?? 8}-wide vectors, ${fwd?.nHead ?? 2} heads) with made-up weights. The arithmetic is the same; the numbers mean nothing until you build a model.`;
  }

  async function refresh(): Promise<void> {
    const text = input.value;
    const seq = ++traceSeq;
    if (store.state.model) {
      try {
        const r = await store.state.engine.trace(text);
        if (seq !== traceSeq) return;
        const view = toForwardView(r.trace, store.state.model.vocab);
        if (view.tokens.length < 2) { hint.textContent = 'I need at least two characters the model knows. Try letters from the training text.'; return; }
        fwd = view;
      } catch (e) { store.toast((e as Error).message, true); return; }
    } else {
      if (text.length < 2) return;
      fwd = miniForward(text);
    }
    pos = Math.min(pos, fwd.tokens.length - 1); if (pos <= 0) pos = fwd.tokens.length - 1;
    renderPickers(); setSource(); redraw();
    void refreshLearn();
  }

  /**
   * One learning step on a copy of the weights. "Too big" always uses 0.5. "Helps" starts at 0.1 and, if that overshoots
   * (a trained model is closer to its minimum, so the same step goes too far), tries smaller steps until the loss falls.
   */
  async function refreshLearn(): Promise<void> {
    if (!fwd) return;
    const seq = ++learnSeq;
    const candidates = demo === 'overshoot' ? [OVERSHOOT_LR] : HELP_LRS;
    if (store.state.model && fwd.source === 'model') {
      try {
        let view: LearnView | null = null;
        for (const lr of candidates) {
          const r = await store.state.engine.learnTrace(input.value, lr);
          if (seq !== learnSeq) return;
          view = toLearnView(r.trace);
          if (demo === 'overshoot' || view.meanAfter < view.meanBefore) break;
        }
        learn = view;
      } catch (e) { store.toast((e as Error).message, true); return; }
    } else {
      learn = miniLearn(fwd, candidates[0]);
    }
    usedLr = learn?.lr ?? null;
    renderPickers();
    redraw();
  }

  const refreshSoon = debounce(() => { void refresh(); }, 250);
  input.addEventListener('input', () => { pos = 0; refreshSoon(); });
  refreshBtn.addEventListener('click', () => { void refresh(); });
  store.on('ready', () => {
    const c = store.state.chosen;
    if (c) input.value = pickSentence(c.text);
    pos = 0; void refresh();
  });
  store.on('ablation', () => { void refresh(); });

  const box = h('div', null,
    h('div', { class: 'instrument' },
      h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'The sentence under the microscope'), sourcePill),
      h('div', { class: 'how-controls' },
        h('div', { class: 'field' }, h('label', { for: 'how-text' }, `A short sentence (up to ${MAX_CHARS} characters)`), h('div', { style: { display: 'flex', gap: '8px' } }, input, refreshBtn)),
        h('div', { class: 'picker-row' }, h('span', { class: 'lbl' }, 'follow'), posChips),
        h('div', { class: 'picker-row' }, h('span', { class: 'lbl' }, 'layer'), layerSeg, h('span', { class: 'lbl' }, 'head'), headSeg, h('span', { class: 'lbl' }, 'demo step'), lrSeg),
        hint)),
    h('div', { class: 'instrument' }, player.el),
  );

  watchVisible(box, (v) => { if (v && !fwd) void refresh(); });
  void refresh();

  return h('section', { class: 'section', id: 'how' },
    h('div', { class: 'section__label' }, '04 · How it actually works'),
    h('h2', null, 'Eleven screens, one forward pass, one nudge.'),
    h('p', { class: 'lede' }, COPY.how.lede),
    h('div', { class: 'split' },
      h('div', { class: 'prose' }, ...COPY.how.body.map((t) => h('p', null, t)),
        h('div', { class: 'note note--quiet' }, COPY.how.honest)),
      box),
  );
}
