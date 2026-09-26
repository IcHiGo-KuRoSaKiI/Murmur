/** Assembles the page: masthead, hero, six sections, the dock and toasts. */
import { COPY } from './copy';
import { loadIndex } from './corpora';
import { h, rafThrottle } from './dom';
import { fmtInt, fmtLoss, fmtRate } from './format';
import { aboutSection } from './sections/about';
import { howSection } from './sections/how';
import { insideSection } from './sections/inside';
import { learnSection } from './sections/learn';
import { pickSection } from './sections/pick';
import { watchablePreset } from './preset-policy';
import { talkSection } from './sections/talk';
import { tokensSection } from './sections/tokens';
import type { Store } from './store';
import { isDark, toggleTheme } from './theme';

function age(savedAt: number): string {
  const minutes = Math.max(0, Math.floor((Date.now() - savedAt) / 60_000));
  if (minutes < 1) return 'less than a minute';
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return `${hours} ${hours === 1 ? 'hour' : 'hours'}`;
}

function kilobytes(bytes: number): string { return `${fmtInt(bytes / 1024)} KB`; }

export function mountApp(root: HTMLElement, store: Store): void {
  const themeBtn = h('button', { class: 'btn btn--ghost btn--sm', type: 'button', 'aria-label': 'Toggle dark mode' }, isDark() ? 'Light' : 'Dark');
  themeBtn.addEventListener('click', () => { toggleTheme(); themeBtn.textContent = isDark() ? 'Light' : 'Dark'; store.storageChanged(); });

  const masthead = h('header', { class: 'masthead' },
    h('div', null, h('a', { class: 'wordmark', href: '#', style: { textDecoration: 'none' } }, 'murmur', h('i')), h('div', { class: 'byline' }, 'a GPT the size of a paragraph')),
    h('div', { class: 'masthead__tools' }, themeBtn));

  const resumeText = h('p');
  const resumeBtn = h('button', { class: 'btn btn--primary btn--sm', type: 'button' }, 'Resume');
  const freshBtn = h('button', { class: 'btn btn--sm', type: 'button' }, 'Start fresh');
  const bannerClearBtn = h('button', { class: 'btn btn--ghost btn--danger btn--sm', type: 'button' }, 'Clear all data');
  const sessionBanner = h('aside', { class: 'session-banner', role: 'status', hidden: true },
    resumeText,
    h('div', { class: 'session-banner__actions' }, resumeBtn, freshBtn, bannerClearBtn));
  let bannerClearArmed = false;
  let bannerClearTimer: ReturnType<typeof setTimeout> | undefined;

  const renderSessionBanner = () => {
    const saved = store.state.savedSession;
    sessionBanner.hidden = !store.state.showResumeBanner || !saved;
    if (!saved) return;
    resumeText.textContent = `Welcome back. Your model from ${age(saved.savedAt)} ago is still here: step ${fmtInt(saved.step)}, ${kilobytes(store.state.savedBytes)}, saved only on this device.`;
  };
  store.on('storage', renderSessionBanner);
  resumeBtn.addEventListener('click', async () => {
    resumeBtn.disabled = true; freshBtn.disabled = true;
    const resumed = await store.resumeSavedSession();
    resumeBtn.disabled = false; freshBtn.disabled = false;
    if (!resumed) document.querySelector('#pick')?.scrollIntoView({ behavior: 'smooth' });
  });
  freshBtn.addEventListener('click', async () => {
    freshBtn.disabled = true;
    await store.startFresh();
    freshBtn.disabled = false;
  });
  bannerClearBtn.addEventListener('click', async () => {
    if (!bannerClearArmed) {
      bannerClearArmed = true; bannerClearBtn.textContent = 'Clear everything?';
      clearTimeout(bannerClearTimer);
      bannerClearTimer = setTimeout(() => { bannerClearArmed = false; bannerClearBtn.textContent = 'Clear all data'; }, 5000);
      return;
    }
    bannerClearBtn.disabled = true;
    await store.clearAllDeviceData();
  });

  const hero = h('div', { class: 'hero' },
    h('h1', null, 'A tiny GPT that ', h('em', null, 'learns to write'), ', right here, while you watch.'),
    h('p', null, COPY.hero.lede),
    h('div', { class: 'honest' }, ...COPY.hero.honest.map((t) => h('span', null, t))),
    h('nav', { class: 'chapters', 'aria-label': 'Chapters' },
      ...([['pick', '01', 'Pick a text'], ['tokens', '02', 'Letters become numbers'], ['learn', '03', 'Watch it learn'], ['how', '04', 'How it actually works'],
        ['talk', '05', 'Talk to it'], ['inside', '06', 'Look inside'], ['about', '07', 'What’s real']] as const)
        .map(([id, n, t]) => h('a', { href: '#' + id }, h('b', null, n), t))));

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
    masthead, sessionBanner, hero,
    pickSection(store), tokensSection(store), learnSection(store), howSection(store), talkSection(store), insideSection(store), aboutSection(store),
    h('footer', { class: 'site-foot' }, h('span', null, 'Murmur · Vedansh Kumar'), h('span', null, 'engine: llm.c port, MIT'), h('span', null, 'runs entirely on your device'), h('a', { href: '#your-data' }, 'your data')),
  ));
  root.appendChild(dock);
  root.appendChild(toast);

  // Keep the floating dock clear of whichever controls are currently beneath it.
  // Use the dock's resting footprint rather than its transformed rectangle so the
  // check remains stable while the dock moves out of the way.
  const interactive = 'section button, section input:not([type="hidden"]), section textarea, section select, section a[href], section [role="button"]';
  const syncDockClearance = rafThrottle(() => {
    const dockStyle = getComputedStyle(dock);
    const dockWidth = dock.offsetWidth;
    const dockHeight = dock.offsetHeight;
    const dockBottom = Number.parseFloat(dockStyle.bottom) || 12;
    const gap = 8;
    const left = (window.innerWidth - dockWidth) / 2 - gap;
    const right = left + dockWidth + gap * 2;
    const top = window.innerHeight - dockBottom - dockHeight - gap;
    const bottom = window.innerHeight - dockBottom + gap;
    const obscuresControl = [...root.querySelectorAll<HTMLElement>(interactive)].some((control) => {
      if (control.matches(':disabled') || control.hidden) return false;
      const rect = control.getBoundingClientRect();
      return rect.width > 0 && rect.height > 0 && rect.right > left && rect.left < right && rect.bottom > top && rect.top < bottom;
    });
    dock.classList.toggle('is-clear', obscuresControl);
  });
  window.addEventListener('scroll', syncDockClearance, { passive: true });
  window.addEventListener('resize', syncDockClearance);
  new ResizeObserver(syncDockClearance).observe(root);
  new ResizeObserver(syncDockClearance).observe(dock);
  store.on('ready', syncDockClearance);
  syncDockClearance();

  void store.initializeSessionStorage();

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
