/**
 * The tape: every snapshot the model wrote while training, side by side, from
 * gibberish to words. Scrub it, play it like a flipbook, or let it follow live.
 */
import { clear, h } from '../dom';
import { fmtInt, fmtLoss } from '../format';
import { reducedMotion } from '../theme';
import type { Snapshot } from '../engine-client';
import type { Store } from '../store';

const MAX_FRAMES = 200;

export function tape(store: Store): { el: HTMLElement } {
  const pre = h('pre');
  const metaStep = h('b', null, '—');
  const metaLoss = h('b', null, '—');
  const metaWhere = h('span', null, '');
  const viewer = h('div', { class: 'viewer', 'aria-live': 'off' },
    h('div', { class: 'viewer__meta' },
      h('span', null, 'snapshot at step ', metaStep, ' · loss ', metaLoss),
      metaWhere),
    pre,
  );
  const empty = h('div', { class: 'tape-empty' }, 'No snapshots yet. Start training and the tape fills up from the left.');
  const scroller = h('div', { class: 'tape__scroller', role: 'list', 'aria-label': 'Snapshots' }, empty);
  const strip = h('div', { class: 'tape' }, scroller);
  const range = h('input', { type: 'range', min: 0, max: 0, value: 0, 'aria-label': 'Scrub through snapshots' });
  const prevBtn = h('button', { class: 'btn btn--sm', type: 'button', 'aria-label': 'Previous snapshot' }, '◀');
  const nextBtn = h('button', { class: 'btn btn--sm', type: 'button', 'aria-label': 'Next snapshot' }, '▶');
  const playBtn = h('button', { class: 'btn btn--sm', type: 'button' }, 'Play the tape');
  const followBtn = h('button', { class: 'btn btn--sm', type: 'button', 'aria-pressed': 'true' }, 'Follow live');
  const controls = h('div', { class: 'tape-controls' }, prevBtn, range, nextBtn, playBtn, followBtn);
  const el = h('div', { class: 'tape-wrap' }, viewer, strip, controls);

  let cur = -1;
  let follow = true;
  let stride = 1;
  let frames = new Map<number, HTMLElement>();
  let playTimer: ReturnType<typeof setInterval> | null = null;
  let typing: number | null = null;

  const snaps = () => store.state.snapshots;

  function frameFor(i: number, snap: Snapshot): HTMLElement {
    const lnV = store.lnVocab();
    const pct = Math.max(4, Math.min(100, (snap.loss / lnV) * 100));
    const f = h('button', { class: 'frame', type: 'button', role: 'listitem', 'aria-label': `Snapshot at step ${snap.step}, loss ${fmtLoss(snap.loss)}` },
      h('div', { class: 'frame__meta' }, h('b', null, `step ${fmtInt(snap.step)}`), h('span', null, fmtLoss(snap.loss))),
      h('pre', null, snap.text.replace(/\s+/g, ' ').slice(0, 96)),
      h('div', { class: 'frame__loss' }, h('b', { style: { '--w': pct.toFixed(0) + '%' } })),
    );
    f.addEventListener('click', () => { setFollow(false); show(i); scrollTo(i, true); });
    return f;
  }

  function rebuildStrip(): void {
    clear(scroller);
    frames = new Map();
    const s = snaps();
    if (!s.length) { scroller.appendChild(empty); return; }
    for (let i = 0; i < s.length; i++) {
      if (i % stride !== 0 && i !== s.length - 1) continue;
      const f = frameFor(i, s[i]); frames.set(i, f); scroller.appendChild(f);
    }
  }

  function appendFrame(i: number): void {
    const s = snaps();
    if (i === 0) { clear(scroller); }
    if (frames.size >= MAX_FRAMES) { stride *= 2; rebuildStrip(); return; }
    if (i % stride !== 0 && i !== s.length - 1) return;
    // the previous "last" frame may not sit on the stride; drop it
    const prevLast = i - 1;
    if (prevLast >= 0 && prevLast % stride !== 0) { frames.get(prevLast)?.remove(); frames.delete(prevLast); }
    const f = frameFor(i, s[i]); frames.set(i, f); scroller.appendChild(f);
  }

  function scrollTo(i: number, smooth: boolean): void {
    const f = frames.get(i) ?? frames.get(i - (i % stride));
    if (!f) return;
    const left = f.offsetLeft - scroller.clientWidth / 2 + f.offsetWidth / 2;
    scroller.scrollTo({ left, behavior: smooth && !reducedMotion() ? 'smooth' : 'auto' });
  }

  function typeOut(text: string): void {
    if (typing) cancelAnimationFrame(typing);
    if (reducedMotion()) { pre.textContent = text; return; }
    const caret = h('span', { class: 'caret', 'aria-hidden': 'true' });
    let n = 0; let last = performance.now();
    const perMs = text.length / 700; // whole snapshot in ~0.7 s
    const tick = (now: number) => {
      n = Math.min(text.length, n + (now - last) * perMs); last = now;
      pre.textContent = text.slice(0, Math.floor(n));
      if (n < text.length) { pre.appendChild(caret); typing = requestAnimationFrame(tick); } else { typing = null; }
    };
    typing = requestAnimationFrame(tick);
  }

  function show(i: number, animate = false): void {
    const s = snaps();
    if (!s.length) return;
    i = Math.max(0, Math.min(s.length - 1, i));
    const changed = i !== cur;
    cur = i;
    const snap = s[i];
    metaStep.textContent = fmtInt(snap.step);
    metaLoss.textContent = fmtLoss(snap.loss);
    metaWhere.textContent = `${i + 1} of ${s.length}`;
    if (changed) { if (animate) typeOut(snap.text); else { if (typing) cancelAnimationFrame(typing); typing = null; pre.textContent = snap.text; } }
    range.max = String(s.length - 1); range.value = String(i);
    range.style.setProperty('--fill', (s.length > 1 ? (i / (s.length - 1)) * 100 : 0).toFixed(1) + '%');
    for (const [k, f] of frames) f.setAttribute('aria-current', k === i ? 'true' : 'false');
    prevBtn.disabled = i <= 0; nextBtn.disabled = i >= s.length - 1;
  }

  function setFollow(on: boolean): void {
    follow = on; followBtn.setAttribute('aria-pressed', String(on));
    if (on) { const s = snaps(); if (s.length) { show(s.length - 1); scrollTo(s.length - 1, true); } }
  }

  function stopPlay(): void { if (playTimer) clearInterval(playTimer); playTimer = null; playBtn.textContent = 'Play the tape'; }

  playBtn.addEventListener('click', () => {
    if (playTimer) { stopPlay(); return; }
    const s = snaps(); if (s.length < 2) return;
    setFollow(false);
    let i = cur >= s.length - 1 ? 0 : cur;
    show(i); scrollTo(i, false);
    playBtn.textContent = 'Stop';
    playTimer = setInterval(() => {
      i++;
      if (i >= snaps().length) { stopPlay(); setFollow(true); return; }
      show(i); scrollTo(i, true);
    }, reducedMotion() ? 600 : 220);
  });
  prevBtn.addEventListener('click', () => { setFollow(false); show(cur - 1); scrollTo(cur, true); });
  nextBtn.addEventListener('click', () => { setFollow(false); show(cur + 1); scrollTo(cur, true); });
  followBtn.addEventListener('click', () => setFollow(!follow));
  range.addEventListener('input', () => { setFollow(false); stopPlay(); show(Number(range.value)); scrollTo(cur, false); });

  store.on('snapshot', () => {
    const s = snaps();
    appendFrame(s.length - 1);
    if (follow && !playTimer) { show(s.length - 1, typing == null); scrollTo(s.length - 1, true); }
    else { metaWhere.textContent = `${cur + 1} of ${s.length}`; range.max = String(s.length - 1); }
  });
  store.on('reset', () => {
    stopPlay(); cur = -1; stride = 1; follow = true; followBtn.setAttribute('aria-pressed', 'true');
    rebuildStrip(); pre.textContent = ''; metaStep.textContent = '—'; metaLoss.textContent = '—'; metaWhere.textContent = '';
    range.max = '0'; range.value = '0'; range.style.setProperty('--fill', '0%');
    pre.appendChild(h('span', { class: 'viewer__empty' }, 'Every few dozen steps the model writes 120 characters from scratch. They land here.'));
  });
  pre.appendChild(h('span', { class: 'viewer__empty' }, 'Every few dozen steps the model writes 120 characters from scratch. They land here.'));
  return { el };
}
