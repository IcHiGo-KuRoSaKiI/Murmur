/**
 * The step player: one canvas stage, a caption in plain words, step chips,
 * Back / Play / Next and a scrubber for the current step's animation.
 * Reduced motion shows every step as a finished diagram with the same numbers.
 */
import { clear, fitCanvas, h, watchVisible } from '../dom';
import { palette, onThemeChange, reducedMotion } from '../theme';
import type { ForwardView, LearnView } from './types';

export interface StepData {
  fwd: ForwardView;
  learn: LearnView | null;
  /** Query position the visitor is looking at. */
  pos: number;
  layer: number;
  head: number;
  neuron: { layer: number; index: number };
  stepsPerSec: number;
  modelStep: number;
  /** The live training loop's knobs, so captions can quote them. */
  knobs: { learningRate: number; batchSize: number; gradClip: number };
}

export interface Step {
  id: string;
  short: string;
  title: string;
  /** Seconds for the animation to run from 0 to 1. */
  duration: number;
  /** True when the step needs the learning trace. */
  learn?: boolean;
  draw(ctx: CanvasRenderingContext2D, w: number, hgt: number, t: number, d: StepData): void;
  caption(t: number, d: StepData): string;
}

const HOLD_MS = 1400;

export function stepPlayer(steps: Step[], getData: () => StepData | null, onStep?: (i: number) => void): { el: HTMLElement; setStep(i: number): void; redraw(): void; index(): number } {
  const canvas = h('canvas', { class: 'stage', role: 'img' });
  const stage = h('div', { class: 'stage-wrap' }, canvas);
  const caption = h('p', { class: 'stage-caption', 'aria-live': 'polite' });
  const title = h('h3', { class: 'stage-title' });
  const chips = h('div', { class: 'chips step-chips', role: 'tablist' });
  const backBtn = h('button', { class: 'btn btn--sm', type: 'button', 'aria-label': 'Previous step' }, '◀ Back');
  const playBtn = h('button', { class: 'btn btn--primary btn--sm', type: 'button' }, 'Play');
  const nextBtn = h('button', { class: 'btn btn--sm', type: 'button', 'aria-label': 'Next step' }, 'Next ▶');
  const scrub = h('input', { type: 'range', min: 0, max: 1000, value: 0, 'aria-label': 'Animation progress' });
  const counter = h('span', { class: 'hint' });
  const controls = h('div', { class: 'stage-controls' }, backBtn, playBtn, nextBtn, scrub, counter);
  const el = h('div', { class: 'player' }, chips, title, stage, caption, controls);

  let i = 0;
  let t = reducedMotion() ? 1 : 0;
  let playing = false;
  let visible = false;
  let raf: number | null = null;
  let last = 0;
  let holdUntil = 0;
  let lastCaption = '';
  let dirty = true;

  function renderChips(): void {
    clear(chips);
    steps.forEach((s, k) => {
      const b = h('button', { class: 'chip', type: 'button', role: 'tab', 'aria-selected': String(k === i), 'aria-pressed': String(k === i) }, `${k + 1} · ${s.short}`);
      b.addEventListener('click', () => setStep(k));
      chips.appendChild(b);
    });
  }

  function draw(): void {
    dirty = false;
    const d = getData();
    const { w, h: hh, dpr } = fitCanvas(canvas);
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hh);
    const s = steps[i];
    if (!d || (s.learn && !d.learn)) {
      const P = palette();
      ctx.fillStyle = P.muted; ctx.font = 'italic 15px Newsreader, Georgia, serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(d ? 'Measuring one learning step…' : 'Loading the numbers…', w / 2, hh / 2);
      return;
    }
    try { s.draw(ctx, w, hh, t, d); } catch (e) { console.error(`step ${s.id} failed to draw`, e); }
    const c = s.caption(t, d);
    if (c !== lastCaption) { lastCaption = c; caption.textContent = c; }
    scrub.value = String(Math.round(t * 1000));
    scrub.style.setProperty('--fill', (t * 100).toFixed(1) + '%');
    canvas.setAttribute('aria-label', `${s.title}. ${c}`);
  }

  function frame(now: number): void {
    raf = null;
    if (!visible) return;
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (playing) {
      if (reducedMotion()) {
        if (now >= holdUntil) { if (i < steps.length - 1) { setStep(i + 1, true); holdUntil = now + 4000; } else stop(); }
      } else if (t < 1) {
        t = Math.min(1, t + dt / steps[i].duration);
        if (t >= 1) holdUntil = now + HOLD_MS;
        dirty = true;
      } else if (now >= holdUntil) {
        if (i < steps.length - 1) setStep(i + 1, true); else stop();
      }
    }
    if (dirty) draw();
    if (playing || dirty) raf = requestAnimationFrame(frame);
  }
  function kick(): void { if (raf == null && visible) { last = performance.now(); raf = requestAnimationFrame(frame); } }

  function setStep(k: number, keepPlaying = false): void {
    i = Math.max(0, Math.min(steps.length - 1, k));
    t = reducedMotion() ? 1 : 0;
    if (!keepPlaying) stop();
    title.textContent = `${i + 1}. ${steps[i].title}`;
    counter.textContent = `${i + 1} / ${steps.length}`;
    backBtn.disabled = i === 0; nextBtn.disabled = i === steps.length - 1;
    renderChips();
    lastCaption = ''; dirty = true; kick();
    if (reducedMotion()) holdUntil = performance.now() + 4000;
    onStep?.(i);
  }
  function play(): void { playing = true; playBtn.textContent = 'Pause'; playBtn.setAttribute('aria-pressed', 'true'); if (t >= 1 && !reducedMotion()) t = 0; last = performance.now(); holdUntil = last + (reducedMotion() ? 4000 : 0); kick(); }
  function stop(): void { playing = false; playBtn.textContent = t >= 1 && i === steps.length - 1 ? 'Replay' : 'Play'; playBtn.setAttribute('aria-pressed', 'false'); }

  playBtn.addEventListener('click', () => { if (playing) stop(); else { if (t >= 1 && i === steps.length - 1) { setStep(0); } play(); } });
  backBtn.addEventListener('click', () => setStep(i - 1));
  nextBtn.addEventListener('click', () => setStep(i + 1));
  scrub.addEventListener('input', () => { stop(); t = Number(scrub.value) / 1000; dirty = true; kick(); });
  new ResizeObserver(() => { dirty = true; kick(); }).observe(stage);
  onThemeChange(() => { dirty = true; kick(); });
  watchVisible(stage, (v) => { visible = v; if (v) { last = performance.now(); dirty = true; kick(); } });

  setStep(0);
  return {
    el,
    setStep,
    redraw() { lastCaption = ''; dirty = true; kick(); },
    index: () => i,
  };
}
