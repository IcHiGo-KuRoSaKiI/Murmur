/** 2. Letters become numbers: the vocabulary, and a sentence flipping into ids. */
import { COPY } from '../copy';
import { clear, h, watchVisible } from '../dom';
import { charKind, glyph } from '../format';
import { reducedMotion } from '../theme';
import type { Store } from '../store';

export function tokensSection(store: Store): HTMLElement {
  const vocab = h('div', { class: 'vocab', 'aria-label': 'Vocabulary' });
  const cells = h('div', { class: 'cells', 'aria-hidden': 'true' });
  const ids = h('div', { class: 'token-ids' });
  const sentence = h('div', { class: 'hint' });
  const flipBtn = h('button', { class: 'btn btn--sm', type: 'button' }, 'Flip to numbers');
  const body = h('div', { class: 'locked', 'data-lock': 'Build a model first — the vocabulary comes from your text.' },
    h('div', { class: 'instrument' },
      h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Vocabulary'), h('span', { class: 'hint', id: 'vocab-count' })),
      vocab),
    h('div', { class: 'instrument' },
      h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'A line from your text'), flipBtn),
      sentence,
      h('div', { class: 'cells-wrap' }, cells),
      h('div', { class: 'token-line' }, h('span', { class: 'hint' }, 'what the model receives:'), ids)),
  );

  let flipped = false;
  let autoplayed = false;
  let onScreen = false;

  function autoplay(): void {
    if (autoplayed || !onScreen || !store.state.model) return;
    autoplayed = true;
    if (reducedMotion()) setFlipped(true); else setTimeout(() => setFlipped(true), 900);
  }

  function pickLine(text: string): string {
    const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length >= 24 && l.length <= 80);
    const line = lines[Math.min(lines.length - 1, 3)] ?? text.slice(0, 40);
    return line.slice(0, 36);
  }

  function render(): void {
    const m = store.state.model; const c = store.state.chosen;
    if (!m || !c) return;
    body.classList.remove('locked');
    clear(vocab);
    m.vocab.forEach((ch, i) => vocab.appendChild(h('span', { class: 'v k-' + charKind(ch), style: { '--i': String(i) } }, h('b', null, glyph(ch)), h('span', null, String(i)))));
    body.querySelector('#vocab-count')!.textContent = `${m.vocab.length} characters → ids 0…${m.vocab.length - 1}`;
    const line = pickLine(c.text);
    const index = new Map(m.vocab.map((ch, i) => [ch, i]));
    sentence.textContent = `“${line}”`;
    clear(cells);
    [...line].forEach((ch, i) => cells.appendChild(h('span', { class: 'cell', style: { '--i': String(i) } },
      h('i', { class: 'f' }, glyph(ch)), h('i', { class: 'b' }, String(index.get(ch) ?? '?')))));
    ids.textContent = [...line].map((ch) => index.get(ch) ?? '?').join(' ');
    setFlipped(false);
    autoplayed = false;
    autoplay();
  }

  function setFlipped(v: boolean): void {
    flipped = v; cells.classList.toggle('is-num', v);
    flipBtn.textContent = v ? 'Flip back to letters' : 'Flip to numbers';
  }
  flipBtn.addEventListener('click', () => setFlipped(!flipped));

  store.on('ready', render);
  watchVisible(cells, (v) => { onScreen = v; autoplay(); });

  return h('section', { class: 'section', id: 'tokens' },
    h('div', { class: 'section__label' }, '02 · Letters become numbers'),
    h('h2', null, 'The model never sees a letter.'),
    h('p', { class: 'lede' }, COPY.tokens.lede),
    h('div', { class: 'split' },
      h('div', { class: 'prose' }, ...COPY.tokens.body.map((t) => h('p', null, t)),
        h('p', null, 'Colours here are mine, not the model’s: ', h('span', { class: 'tag', style: { color: 'var(--red)' } }, 'vowels'), ' ', h('span', { class: 'tag', style: { color: 'var(--gold)' } }, 'capitals'), ' ', h('span', { class: 'tag', style: { color: 'var(--blue)' } }, 'digits'), '. Whether it discovers those groups itself is what the embedding map further down is for.')),
      body,
    ),
  );
}
