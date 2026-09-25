/** 3. Watch it learn: controls, stats, loss curve, live knobs, the tape. */
import { COPY } from '../copy';
import { h, rafThrottle } from '../dom';
import { fmtCount, fmtInt, fmtLoss, fmtLr, fmtRate } from '../format';
import type { Store } from '../store';
import { lossChart } from '../widgets/loss-chart';
import { slider } from '../widgets/slider';
import { tape } from '../widgets/tape';

export function learnSection(store: Store): HTMLElement {
  const trainBtn = h('button', { class: 'btn btn--primary', type: 'button', disabled: true }, h('span', { class: 'dot' }), 'Train');
  const resetBtn = h('button', { class: 'btn', type: 'button', disabled: true }, 'Start over');
  const stat = (label: string, cls = '') => { const b = h('b', null, '—'); return { el: h('div', { class: 'stat ' + cls }, b, h('span', null, label)), b }; };
  const sStep = stat('step'), sLoss = stat('train loss', 'is-red'), sVal = stat('val loss', 'is-blue'), sRate = stat('steps / s'), sChars = stat('chars seen'), sEpoch = stat('passes over text');

  const chart = lossChart(store);
  const strip = tape(store);

  // knobs
  const lrHint = h('div', { class: 'knob-hint' });
  const lr = slider({
    id: 'knob-lr', label: 'Learning rate', min: 1e-4, max: 3e-2, value: store.state.knobs.learningRate, log: true, hot: true,
    format: fmtLr, scale: ['0.0001 · slow', '0.001 · default', '0.03 · too hot'],
    onInput: (v) => { store.setKnobs({ learningRate: v }); hintLr(v); },
    onChange: (v) => { store.state.markers.push({ step: store.state.latest?.step ?? 0, label: `lr ${fmtLr(v)}` }); },
  });
  const batch = slider({
    id: 'knob-batch', label: 'Batch size', min: 4, max: 64, step: 4, value: store.state.knobs.batchSize,
    format: (v) => `${v} chunks`, scale: ['4', '16', '64'],
    onInput: (v) => store.setKnobs({ batchSize: v }),
    onChange: (v) => { store.state.markers.push({ step: store.state.latest?.step ?? 0, label: `batch ${v}` }); },
  });
  const clipToggle = h('input', { type: 'checkbox', id: 'knob-clip', checked: true });
  const clipSlider = slider({
    id: 'knob-clip-v', label: 'Clip the nudge at', min: 0.25, max: 5, step: 0.25, value: store.state.knobs.gradClip,
    format: (v) => v.toFixed(2), scale: ['0.25 · tight', '1 · default', '5 · loose'],
    onInput: (v) => { if (clipToggle.checked) store.setKnobs({ gradClip: v }); },
  });
  clipToggle.addEventListener('change', () => {
    const on = clipToggle.checked;
    store.setKnobs({ gradClip: on ? clipSlider.get() : 0 }, on ? 'clip on' : 'clip off'); // 0 = no clipping
    clipSlider.input.disabled = !on;
  });
  const gradBar = h('b');
  const gradMeter = h('div', { class: 'gradmeter' }, h('span', null, 'gradient size'), h('i', null, gradBar), h('span', { id: 'grad-val' }, '—'));

  function hintLr(v: number): void {
    lrHint.classList.toggle('is-hot', v > 8e-3);
    lrHint.textContent = v < 4e-4 ? 'Careful steps. It will get there, slowly.' : v <= 3e-3 ? 'A sensible pace.' : v <= 8e-3 ? 'Fast. Watch the band widen.' : 'Too hot: expect spikes. Turn clipping off as well and it may never come back.';
  }
  hintLr(store.state.knobs.learningRate);

  const updateStats = rafThrottle(() => {
    const st = store.state.latest; const m = store.state.model;
    if (!st || !m) return;
    sStep.b.textContent = fmtInt(st.step);
    sLoss.b.textContent = fmtLoss(st.loss);
    const lastVal = [...store.state.steps].reverse().find((x) => x.valLoss != null)?.valLoss;
    sVal.b.textContent = fmtLoss(lastVal);
    sRate.b.textContent = fmtRate(st.stepsPerSec);
    sChars.b.textContent = fmtCount(st.tokensSeen);
    sEpoch.b.textContent = (st.tokensSeen / m.trainChars).toFixed(1);
    const clip = store.state.knobs.gradClip;
    const scale = clip > 0 ? clip * 1.5 : 5;
    const pct = Math.min(100, (st.gradNorm / scale) * 100);
    gradBar.style.setProperty('--w', pct.toFixed(0) + '%');
    const clipped = clip > 0 && st.gradNorm > clip;
    gradMeter.classList.toggle('is-clipped', clipped);
    gradMeter.querySelector('#grad-val')!.textContent = st.gradNorm.toFixed(2) + (clipped ? ' · clipped' : '');
  });

  trainBtn.addEventListener('click', () => store.setRunning(!store.state.running));
  resetBtn.addEventListener('click', () => { void store.build(); });

  store.on('step', updateStats);
  store.on('ready', () => {
    trainBtn.disabled = false; resetBtn.disabled = false;
    for (const s of [sStep, sLoss, sVal, sRate, sChars, sEpoch]) s.b.textContent = '—';
    lr.set(store.state.knobs.learningRate); batch.set(store.state.knobs.batchSize);
    const clip = store.state.knobs.gradClip;
    clipToggle.checked = clip > 0; clipSlider.input.disabled = !clipToggle.checked;
    if (clip > 0) clipSlider.set(Math.min(5, clip));
    hintLr(store.state.knobs.learningRate);
  });
  store.on('running', (r) => {
    trainBtn.replaceChildren(h('span', { class: 'dot' }), r ? 'Pause' : 'Train');
    trainBtn.setAttribute('aria-pressed', String(r));
  });
  store.on('building', (b) => { trainBtn.disabled = b || !store.state.model; resetBtn.disabled = b || !store.state.model; });

  return h('section', { class: 'section', id: 'learn' },
    h('div', { class: 'section__label' }, '03 · Watch it learn'),
    h('h2', null, 'Guess the next character. Measure the miss. Nudge. Repeat.'),
    h('p', { class: 'lede' }, COPY.learn.lede),
    h('div', { class: 'split' },
      h('div', { class: 'prose' },
        h('h3', null, 'What the loss means'),
        ...COPY.learn.loss.map((t) => h('p', null, t)),
        h('h3', null, 'The knobs'),
        ...COPY.learn.knobs.map((t) => h('p', null, t)),
        h('h3', null, 'The tape'),
        h('p', null, COPY.learn.tape),
      ),
      h('div', null,
        h('div', { class: 'instrument' },
          h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Training'), h('div', { class: 'controls' }, trainBtn, resetBtn)),
          h('div', { class: 'stats' }, sStep.el, sLoss.el, sVal.el, sRate.el, sChars.el, sEpoch.el),
        ),
        h('div', { class: 'instrument' },
          h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Loss · nats per character')),
          chart.el),
        h('div', { class: 'instrument' },
          h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'Live knobs · change them while it trains')),
          h('div', { class: 'knobs' },
            h('div', null, lr.el, lrHint),
            h('div', null, batch.el, h('div', { class: 'knob-hint' }, 'More chunks per step: smoother curve, slower steps.')),
            h('div', null,
              h('div', { class: 'field' },
                h('div', { class: 'field__label' }, h('label', { for: 'knob-clip' }, 'Gradient clipping'), h('label', { for: 'knob-clip', style: { gap: '6px', cursor: 'pointer' } }, clipToggle, h('span', null, 'protect'))),
                clipSlider.el),
            ),
            h('div', null, gradMeter, h('div', { class: 'knob-hint' }, 'The size of the nudge before clipping. Red means the clip kicked in.')),
          ),
        ),
        h('div', { class: 'instrument' },
          h('div', { class: 'instrument__head' }, h('span', { class: 'instrument__title' }, 'The tape · from gibberish to words')),
          strip.el),
      ),
    ),
  );
}
