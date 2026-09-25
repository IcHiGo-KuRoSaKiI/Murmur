/** Assembles the page: masthead, hero, six sections, the dock and toasts. */
import { COPY } from './copy';
import { loadIndex } from './corpora';
import { h, rafThrottle } from './dom';
import { fmtInt, fmtLoss, fmtRate } from './format';
import { aboutSection } from './sections/about';
import { insideSection } from './sections/inside';
import { learnSection } from './sections/learn';
import { pickSection } from './sections/pick';
import { watchablePreset } from './preset-policy';
import { talkSection } from './sections/talk';
import { tokensSection } from './sections/tokens';
import type { Store } from './store';
import { isDark, toggleTheme } from './theme';

export function mountApp(root: HTMLElement, store: Store): void {
  const themeBtn = h('button', { class: 'btn btn--ghost btn--sm', type: 'button', 'aria-label': 'Toggle dark mode' }, isDark() ? 'Light' : 'Dark');
  themeBtn.addEventListener('click', () => { toggleTheme(); themeBtn.textContent = isDark() ? 'Light' : 'Dark'; });

  const masthead = h('header', { class: 'masthead' },
    h('div', null, h('a', { class: 'wordmark', href: '#', style: { textDecoration: 'none' } }, 'murmur', h('i')), h('div', { class: 'byline' }, 'a GPT the size of a paragraph')),
    h('div', { class: 'masthead__tools' }, themeBtn));

  const hero = h('div', { class: 'hero' },
    h('h1', null, 'A tiny GPT that ', h('em', null, 'learns to write'), ', right here, while you watch.'),
    h('p', null, COPY.hero.lede),
    h('div', { class: 'honest' }, ...COPY.hero.honest.map((t) => h('span', null, t))));

  // dock: sticky training control while you scroll
  const dPlay = h('button', { class: 'btn btn--primary btn--sm', type: 'button' }, 'Train');
  const dStep = h('b', null, '—'), dLoss = h('b', null, '—'), dRate = h('b', null, '—');
  const dock = h('div', { class: 'dock is-away', role: 'region', 'aria-label': 'Training status' },
    dPlay,
    h('div', { class: 'd-stat' }, dStep, h('span', null, 'step')),
    h('div', { class: 'd-stat is-red' }, dLoss, h('span', null, 'loss')),
    h('div', { class: 'd-stat d-stat--wide' }, dRate, h('span', null, 'steps/s')),
    h('a', { class: 'btn btn--ghost btn--sm', href: '#learn' }, 'chart'));
  dPlay.addEventListener('click', () => store.setRunning(!store.state.running));
  const updateDock = rafThrottle(() => {
    const st = store.state.latest; if (!st) return;
    dStep.textContent = fmtInt(st.step); dLoss.textContent = fmtLoss(st.loss); dRate.textContent = fmtRate(st.stepsPerSec);
  });
  store.on('step', updateDock);
  store.on('ready', () => { dock.classList.remove('is-away'); dStep.textContent = '0'; dLoss.textContent = '—'; });
  store.on('running', (r) => { dPlay.textContent = r ? 'Pause' : 'Train'; });

  const toast = h('div', { class: 'toast', role: 'status', hidden: true });
  let toastTimer: ReturnType<typeof setTimeout> | undefined;
  store.on('toast', ({ text, error }) => {
    toast.textContent = text; toast.classList.toggle('is-error', !!error); toast.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { toast.hidden = true; }, error ? 9000 : 5000);
  });

  root.appendChild(h('div', { class: 'site' },
    masthead, hero,
    pickSection(store), tokensSection(store), learnSection(store), talkSection(store), insideSection(store), aboutSection(store),
    h('footer', { class: 'site-foot' }, h('span', null, 'Murmur · Vedansh Kumar'), h('span', null, 'engine: llm.c port, MIT'), h('span', null, 'runs entirely on your device')),
  ));
  root.appendChild(dock);
  root.appendChild(toast);

  // texts, then the device benchmark
  loadIndex().then((list) => {
    store.state.corpora = list;
    store.emit('corpora', list);
  }).catch((e: Error) => store.toast(e.message, true));

  store.state.engine.bench().then((b) => {
    store.state.bench = b;
    if (!store.state.presetOverridden) store.setPreset(watchablePreset(b), false);
    store.emit('bench', b);
  }).catch((e: Error) => store.toast('Could not benchmark the device: ' + e.message, true));
}
