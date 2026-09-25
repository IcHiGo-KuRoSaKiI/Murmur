/** Loss over steps on a canvas: raw train loss as a band, a smoothed line, validation dots, reference lines. */
import { fitCanvas, h, rafThrottle, watchVisible } from '../dom';
import { fmtLoss } from '../format';
import { onThemeChange, palette, withAlpha } from '../theme';
import type { Store } from '../store';

export function lossChart(store: Store): { el: HTMLElement } {
  const canvas = h('canvas', { role: 'img', 'aria-label': 'Loss over training steps' });
  const wrap = h('div', { class: 'chart' }, canvas);
  const legend = h('div', { class: 'legend' },
    h('span', null, h('i', { class: 'red' }), 'train loss (smoothed; band = raw)'),
    h('span', null, h('i', { class: 'blue' }), 'validation loss'),
    h('span', null, h('i', { class: 'dash' }), 'random guessing = ln(vocab)'),
  );
  const el = h('div', null, wrap, legend);

  // Smoothed loss, kept in step with store.state.steps.
  let ema: number[] = [];
  let visible = false;
  let dirty = true;

  const draw = () => {
    if (!visible) { dirty = true; return; }
    dirty = false;
    const { w, h: hh, dpr } = fitCanvas(canvas);
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const P = palette();
    ctx.clearRect(0, 0, w, hh);

    const steps = store.state.steps;
    const lnV = store.lnVocab();
    const L = 36, R = 10, T = 12, B = 24;
    const pw = w - L - R, ph = hh - T - B;
    const n = steps.length;
    const xMax = Math.max(200, n ? steps[n - 1].step : 0);
    let yMax = lnV + 0.5;
    for (let i = 0; i < n; i++) if (steps[i].loss > yMax) yMax = Math.min(lnV + 2.5, Math.max(yMax, steps[i].loss + 0.2));
    const yMin = 0;
    const X = (step: number) => L + (step / xMax) * pw;
    const Y = (loss: number) => T + (1 - (loss - yMin) / (yMax - yMin)) * ph;

    ctx.font = '11px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textBaseline = 'middle';

    // grid + y labels
    ctx.strokeStyle = P.rule; ctx.lineWidth = 1; ctx.fillStyle = P.muted; ctx.textAlign = 'right';
    for (let v = 0; v <= yMax; v += 1) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
      ctx.fillText(String(v), L - 6, y);
    }
    // reference lines
    const ref = (v: number, label: string, color: string, dash: number[]) => {
      if (v > yMax) return;
      const y = Math.round(Y(v)) + 0.5;
      ctx.save(); ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke(); ctx.restore();
      ctx.fillStyle = color; ctx.textAlign = 'right';
      ctx.fillText(label, w - R - 4, y - 8);
    };
    ref(lnV, `random guessing · ln(${store.state.model?.config.vocabSize ?? '·'}) = ${lnV.toFixed(2)}`, P.muted, [5, 4]);
    if (n) {
      ref(2, 'knows common words ≈ 2', withAlpha(P.gold, 0.9), [2, 4]);
      ref(1.5, 'has the style ≈ 1.5', withAlpha(P.green, 0.9), [2, 4]);
    }

    // x labels
    ctx.fillStyle = P.muted; ctx.textAlign = 'center';
    const xt = niceStep(xMax);
    for (let sx = 0; sx <= xMax; sx += xt) ctx.fillText(String(sx), X(sx), hh - B / 2);
    ctx.textAlign = 'left'; ctx.fillText('steps →', L + 2, hh - B / 2);

    if (!n) {
      ctx.fillStyle = P.muted; ctx.textAlign = 'center';
      ctx.font = 'italic 14px Newsreader, Georgia, serif';
      ctx.fillText('The loss curve appears here once training starts.', L + pw / 2, T + ph / 2);
      return;
    }

    // bucket per ~1.5 px
    const buckets = Math.max(1, Math.floor(pw / 1.5));
    const per = Math.max(1, Math.ceil(n / buckets));
    // raw band
    ctx.beginPath();
    const tops: [number, number][] = [];
    const bots: [number, number][] = [];
    for (let i = 0; i < n; i += per) {
      let lo = Infinity, hi = -Infinity;
      const end = Math.min(n, i + per);
      for (let j = i; j < end; j++) { const l = steps[j].loss; if (l < lo) lo = l; if (l > hi) hi = l; }
      const x = X(steps[end - 1].step);
      tops.push([x, Y(Math.min(yMax, hi))]); bots.push([x, Y(Math.max(yMin, lo))]);
    }
    ctx.moveTo(tops[0][0], tops[0][1]);
    for (const [x, y] of tops) ctx.lineTo(x, y);
    for (let i = bots.length - 1; i >= 0; i--) ctx.lineTo(bots[i][0], bots[i][1]);
    ctx.closePath();
    ctx.fillStyle = withAlpha(P.red, 0.16); ctx.fill();
    // smoothed line
    ctx.beginPath(); ctx.strokeStyle = P.red; ctx.lineWidth = 1.8; ctx.lineJoin = 'round';
    for (let i = 0; i < n; i += per) {
      const end = Math.min(n, i + per) - 1;
      const x = X(steps[end].step), y = Y(Math.min(yMax, ema[end]));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    // val
    ctx.beginPath(); ctx.strokeStyle = P.blue; ctx.lineWidth = 1.4;
    let first = true;
    const vals: [number, number][] = [];
    for (let i = 0; i < n; i++) {
      const v = steps[i].valLoss;
      if (v == null) continue;
      const x = X(steps[i].step), y = Y(Math.min(yMax, v));
      vals.push([x, y]);
      if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = P.blue;
    for (const [x, y] of vals) { ctx.beginPath(); ctx.arc(x, y, 2.4, 0, Math.PI * 2); ctx.fill(); }
    // markers (knob changes): flags along the bottom (loss never gets near 0), stacked when they crowd
    ctx.textAlign = 'left'; ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
    let lastX = -Infinity, level = 0;
    for (const m of store.state.markers) {
      const x = Math.round(X(m.step)) + 0.5;
      level = x - lastX < 64 ? (level + 1) % 3 : 0;
      lastX = x;
      const y = T + ph - 8 - level * 12;
      ctx.strokeStyle = withAlpha(P.ink2, 0.5); ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(x, T + 4); ctx.lineTo(x, y - 6); ctx.stroke(); ctx.setLineDash([]);
      const tw = ctx.measureText(m.label).width + 6;
      ctx.fillStyle = P.paper2; ctx.fillRect(x + 2, y - 6, tw, 12);
      ctx.fillStyle = P.ink2; ctx.fillText(m.label, x + 5, y);
    }
    // latest value tag
    const last = steps[n - 1];
    const lx = X(last.step), ly = Y(Math.min(yMax, ema[n - 1]));
    ctx.fillStyle = P.red; ctx.beginPath(); ctx.arc(lx, ly, 3, 0, Math.PI * 2); ctx.fill();
    ctx.font = '11px "IBM Plex Mono", ui-monospace, monospace'; ctx.textAlign = 'right';
    ctx.fillText(fmtLoss(ema[n - 1]), Math.min(w - R - 2, lx - 6), Math.max(T + 8, ly - 10));
  };

  const redraw = rafThrottle(draw);
  store.on('step', (st) => {
    const prev = ema.length ? ema[ema.length - 1] : st.loss;
    ema.push(prev + (st.loss - prev) * 0.08);
    redraw();
  });
  store.on('reset', () => { ema = []; redraw(); });
  store.on('knobs', redraw);
  store.on('ready', redraw);
  onThemeChange(redraw);
  new ResizeObserver(redraw).observe(wrap);
  watchVisible(wrap, (v) => { visible = v; if (v && dirty) redraw(); });
  return { el };
}

function niceStep(max: number): number {
  const raw = max / 5;
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / pow;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * pow;
}
