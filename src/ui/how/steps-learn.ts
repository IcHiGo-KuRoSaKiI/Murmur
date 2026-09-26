/** Steps 8–11: surprise, the backward wave, the nudge, and the same sentence after one step. */
import { glyph } from '../format';
import { withAlpha } from '../theme';
import { arrow, bar, charBox, ease, fmt, grid, label, maxAbs, P, roundRect, seg } from './draw';
import type { Step, StepData } from './player';

function pad(w: number): number { return w < 480 ? 10 : 18; }
function src(d: StepData): string { return d.learn?.source === 'model' ? '' : ' (illustrative numbers — build a model to see the real ones)'; }

// ------------------------------------------------------------- 8. surprise
export const surpriseStep: Step = {
  id: 'surprise', short: 'Surprise', title: 'The loss is surprise: how unlikely was the real next character?', duration: 6, learn: true,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w); const L = d.learn!;
    const T = L.tokens.length; const n = L.lossBefore.length;
    const cw = Math.min(26, Math.floor((w - 2 * m) / T));
    const start = m + ((w - 2 * m) - cw * T) / 2;
    const prog = seg(t, 0.05, 0.9);
    const upto = prog * n;
    const worst = L.lossBefore.indexOf(Math.max(...L.lossBefore));
    const y0 = 10;
    const barTop = y0 + cw + 40, barH = Math.max(60, h - barTop - 64);
    const maxS = Math.max(1e-6, ...L.lossBefore);
    for (let i = 0; i < T; i++) {
      const x = start + i * cw;
      charBox(ctx, Pl, L.tokens[i], x + 1, y0, cw - 2, cw, { size: Math.min(14, cw * 0.55), fill: i - 1 < upto && i > 0 && i - 1 < n ? withAlpha(Pl.gold, 0.15) : undefined });
    }
    label(ctx, Pl, 'bar = surprise (−log p) at the real next character; below: the probability it gave it', m, y0 + cw + 12, { size: 9.5 });
    for (let i = 0; i < n; i++) {
      const r = ease(Math.max(0, Math.min(1, upto - i)));
      if (r <= 0) continue;
      const x = start + i * cw + cw / 2; // between the box and the next one
      const p = Math.exp(-L.lossBefore[i]); const s = L.lossBefore[i];
      const bh = (s / maxS) * barH * r;
      ctx.fillStyle = i === worst ? Pl.red : withAlpha(Pl.ink, 0.55);
      ctx.fillRect(x + 2, barTop + barH - bh, cw - 4, bh);
      label(ctx, Pl, `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`, x + cw / 2, barTop + barH + 10, { size: 8.5, align: 'center', color: Pl.ink2 });
      label(ctx, Pl, fmt(s, 1), x + cw / 2, barTop + barH - bh - 7, { size: 9, align: 'center', color: i === worst ? Pl.red : Pl.ink2 });
    }
    ctx.strokeStyle = Pl.rule; ctx.beginPath(); ctx.moveTo(m, barTop + barH + 0.5); ctx.lineTo(w - m, barTop + barH + 0.5); ctx.stroke();
    if (prog >= 1) label(ctx, Pl, `mean over ${n} positions = the loss: ${fmt(L.meanBefore)} nats`, w - m, barTop + barH + 28, { size: 10.5, align: 'right', color: Pl.ink, weight: '500' });
  },
  caption(t, d) {
    const L = d.learn!; const n = L.lossBefore.length;
    const worst = L.lossBefore.indexOf(Math.max(...L.lossBefore)); const best = L.lossBefore.indexOf(Math.min(...L.lossBefore));
    if (t < 0.3) return `To learn, the model needs a number that says how wrong it was. For every position it predicted the next character; now we look at the probability it gave the character that actually came.${src(d)}`;
    if (t < 0.85) return `Surprise is −log of that probability: 50% → 0.7, 10% → 2.3, 1% → 4.6. Confident and right costs almost nothing; confident and wrong costs a lot. This is the “nats per character” on the chart above.`;
    return `Worst here: after “${glyph(L.tokens[worst])}” it gave “${glyph(L.nextChar[worst])}” ${(100 * Math.exp(-L.lossBefore[worst])).toFixed(1)}% (surprise ${fmt(L.lossBefore[worst], 1)}). Easiest: “${glyph(L.nextChar[best])}” after “${glyph(L.tokens[best])}”, ${(100 * Math.exp(-L.lossBefore[best])).toFixed(0)}%. The mean over ${n} positions is the loss: ${fmt(L.meanBefore)}.`;
  },
};

// ------------------------------------------------------------- 9. backprop
export const backpropStep: Step = {
  id: 'backprop', short: 'Backward wave', title: 'Backpropagation: blame flows backwards through every layer', duration: 6, learn: true,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w); const L = d.learn!; const nL = L.layerNorms.length;
    const boxes: { name: string; norm: number; parts?: { part: string; norm: number }[] }[] = [
      { name: `loss ${fmt(L.meanBefore)} — the surprise, averaged`, norm: NaN },
      { name: 'final LayerNorm + output scores', norm: L.finalNorm },
    ];
    for (let l = nL - 1; l >= 0; l--) boxes.push({ name: `layer ${l + 1}`, norm: L.layerNorms[l], parts: L.groups.filter((g) => g.layer === l).map((g) => ({ part: g.part, norm: g.norm })) });
    boxes.push({ name: 'letter table + position table', norm: L.embeddingNorm });
    const rows = boxes.length;
    const rh = (h - 16) / rows;
    const maxN = Math.max(1e-6, ...boxes.map((b) => (Number.isFinite(b.norm) ? b.norm : 0)));
    const wave = seg(t, 0.05, 0.95) * rows;
    const bx = m, bw = w - 2 * m;
    for (let i = 0; i < rows; i++) {
      const b = boxes[i]; const y = 8 + i * rh;
      const reached = wave >= i + 0.2; const part = Math.min(1, Math.max(0, wave - i));
      ctx.save();
      ctx.globalAlpha = reached ? 1 : 0.3;
      ctx.fillStyle = i === 0 ? withAlpha(Pl.red, 0.1) : Pl.paper; ctx.strokeStyle = reached ? (i === 0 ? Pl.red : Pl.ink2) : Pl.rule;
      roundRect(ctx, bx, y, bw, rh - 6, 5); ctx.fill(); ctx.stroke();
      label(ctx, Pl, b.name, bx + 8, y + 11, { size: 10.5, color: Pl.ink, weight: '500' });
      if (Number.isFinite(b.norm)) {
        const barX = bx + 8, barW = Math.min(bw - 16, w < 480 ? bw * 0.5 : bw * 0.4);
        bar(ctx, Pl, barX, y + 20, barW, 7, (b.norm / maxN) * ease(part), Pl.red, `gradient size ${fmt(b.norm, 3)}`);
        if (b.parts && rh > 48) {
          const px = barX, pw = (bw - 16) / b.parts.length;
          b.parts.forEach((p, k) => {
            const pmax = Math.max(1e-6, ...b.parts!.map((q) => q.norm));
            bar(ctx, Pl, px + k * pw, y + 34, pw - 6, 4, (p.norm / pmax) * ease(part), withAlpha(Pl.ink, 0.6));
            label(ctx, Pl, p.part, px + k * pw, y + 45, { size: 8.5 });
          });
        }
      }
      ctx.restore();
      // the wave: a band travelling down
      if (i > 0 && wave > i - 1 && wave < i + 1) {
        const yy = 8 + (wave - 0.5) * rh;
        ctx.fillStyle = withAlpha(Pl.gold, 0.18); ctx.fillRect(bx, yy - 6, bw, 12);
      }
    }
    arrow(ctx, withAlpha(Pl.ink2, 0.7), w - m - 10, 8 + rh * 0.5, w - m - 10, 8 + Math.min(rows, wave) * rh - 4, { width: 1.2, head: 6, dash: [3, 3] });
  },
  caption(t, d) {
    const L = d.learn!; const nL = L.layerNorms.length;
    const biggest = L.groups.reduce((a, g) => (g.norm > a.norm ? g : a), L.groups[0]);
    if (t < 0.3) return `Now the question for every single weight: if I nudged you a little, would the surprise go up or down, and by how much? That number is the gradient.${src(d)}`;
    if (t < 0.8) return `It is computed from the loss backwards, layer by layer, with the chain rule: the output scores first, then the last block, then the one below it, down to the letter table. Each part hands its blame to the part before it.`;
    const clip = d.knobs.gradClip;
    return `Here the whole gradient has size ${fmt(L.totalNorm, 3)}; the biggest share sits in ${biggest.name} (${fmt(biggest.norm, 3)}). ${clip > 0 ? `The training loop clips this size at ${clip} so a wild batch cannot fling the weights — that was the “protect” knob.` : 'You switched clipping off above, so the training loop takes this size as it comes.'}${nL > 1 ? ' Layer 1 usually gets a smaller signal than layer ' + nL + ': blame fades as it travels.' : ''}`;
  },
};

// ---------------------------------------------------------------- 10. nudge
export const nudgeStep: Step = {
  id: 'nudge', short: 'The nudge', title: 'The update: every weight moves a little against its gradient', duration: 6, learn: true,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w); const L = d.learn!; const S = L.slice;
    if (!S.before.length) { label(ctx, Pl, 'no weight slice in this trace', w / 2, h / 2, { align: 'center' }); return; }
    const size = Math.min(118, (w - 2 * m - 2 * 44) / 3, h * 0.42);
    const gap = (w - 2 * m - 3 * size) / 2;
    const y = 34;
    const scaleW = Math.max(maxAbs(S.before), maxAbs(S.after)); const scaleG = maxAbs(S.grad);
    const rB = seg(t, 0, 0.25), rG = seg(t, 0.28, 0.55), rA = ease(seg(t, 0.6, 0.95));
    label(ctx, Pl, `${S.name} — ${S.rows}×${S.cols} of the matrix`, m, 14, { size: 10.5, color: Pl.ink, weight: '500' });
    const cols = [
      { name: 'before', v: S.before, sc: scaleW, r: rB },
      { name: `gradient`, v: S.grad, sc: scaleG, r: rG },
      { name: 'after', v: null as Float32Array | null, sc: scaleW, r: rA },
    ];
    // interpolated "after"
    const mid = new Float32Array(S.before.length);
    for (let i = 0; i < mid.length; i++) mid[i] = S.before[i] + (S.after[i] - S.before[i]) * rA;
    cols.forEach((c, k) => {
      const x = m + k * (size + gap);
      label(ctx, Pl, c.name, x + size / 2, y - 8, { size: 10, align: 'center', color: c.r > 0 ? Pl.ink2 : withAlpha(Pl.muted, 0.6) });
      const vals = c.v ?? mid;
      grid(ctx, Pl, vals, S.rows, S.cols, x, y, size, c.sc, k === 2 ? (rA > 0 ? 1 : 0) : c.r);
      ctx.strokeStyle = Pl.rule; ctx.strokeRect(x + 0.5, y + 0.5, size - 1, size - 1);
      if (k < 2 && cols[k + 1].r > 0) label(ctx, Pl, k === 0 ? `− ${L.lr} ×` : '=', x + size + gap / 2, y + size / 2, { size: 13, align: 'center', color: Pl.ink, font: 'Newsreader, Georgia, serif' });
    });
    // one concrete cell
    let big = 0; for (let i = 1; i < S.grad.length; i++) if (Math.abs(S.grad[i]) > Math.abs(S.grad[big])) big = i;
    const r0 = Math.floor(big / S.cols), c0 = big % S.cols;
    const cell = size / Math.max(S.rows, S.cols);
    if (rG > 0.5) {
      for (let k = 0; k < 3; k++) { const x = m + k * (size + gap); ctx.strokeStyle = Pl.gold; ctx.lineWidth = 2; ctx.strokeRect(x + c0 * cell + 1, y + r0 * cell + 1, cell - 2, cell - 2); }
      const yy = y + size + 22;
      label(ctx, Pl, `one weight (row ${r0}, col ${c0}):`, m, yy, { size: 10, color: Pl.ink2 });
      const shown = S.before[big] - L.lr * S.grad[big] * rA;
      label(ctx, Pl, `${fmt(S.before[big], 3)}  −  ${L.lr} × ${fmt(S.grad[big], 3)}  =  ${fmt(shown, 3)}`, m, yy + 16, { size: 12, color: Pl.ink, weight: '500' });
      label(ctx, Pl, 'blue = negative, red = positive.', m, yy + 34, { size: 9.5 });
      label(ctx, Pl, 'the gradient points where the loss rises; we step the other way.', m, yy + 46, { size: 9.5 });
    }
  },
  caption(t, d) {
    const L = d.learn!;
    if (t < 0.28) return `Weights are just numbers in matrices. Here is an ${L.slice.rows}×${L.slice.cols} corner of one of them, ${L.slice.name}.${src(d)}`;
    if (t < 0.6) return `Next to it, the gradient for those same ${L.slice.rows * L.slice.cols} weights: positive means “raising this weight raises the surprise”.`;
    return `The update is one line: weight ← weight − learning rate × gradient. With a step of ${L.lr} the cells shift a little against their gradient. Every one of the model’s weights gets this treatment at once (the live loop uses AdamW, which also remembers recent gradients, but the idea is this).`;
  },
};

// ------------------------------------------------------------ 11. after
export const afterStep: Step = {
  id: 'after', short: 'Before → after', title: 'The same sentence, after one nudge', duration: 5, learn: true,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w); const L = d.learn!; const n = L.lossBefore.length;
    const better = L.meanAfter < L.meanBefore;
    const numSeg = ease(seg(t, 0.05, 0.4));
    const big = w < 480 ? 30 : 40;
    label(ctx, Pl, 'loss before', m, 14, { size: 10 });
    label(ctx, Pl, fmt(L.meanBefore), m, 14 + big * 0.75, { size: big, color: Pl.ink, font: 'Newsreader, Georgia, serif', base: 'alphabetic' });
    const ax = m + big * 3.2;
    arrow(ctx, better ? Pl.green : Pl.red, ax, 14 + big * 0.45, ax + 40 * numSeg, 14 + big * 0.45, { width: 2, head: 8, alpha: numSeg });
    if (numSeg > 0.5) {
      label(ctx, Pl, `after one step of ${L.lr}`, ax + 56, 14, { size: 10, color: withAlpha(Pl.muted, (numSeg - 0.5) * 2) });
      const shown = L.meanBefore + (L.meanAfter - L.meanBefore) * (numSeg - 0.5) * 2;
      label(ctx, Pl, fmt(shown), ax + 56, 14 + big * 0.75, { size: big, color: better ? Pl.green : Pl.red, font: 'Newsreader, Georgia, serif', base: 'alphabetic' });
    }
    // per-position pairs
    const y0 = 14 + big + 26;
    const chartH = Math.max(50, h - y0 - 62);
    const cw = (w - 2 * m) / n;
    const maxS = Math.max(1e-6, ...L.lossBefore, ...L.lossAfter);
    const sweep = seg(t, 0.4, 0.95) * n;
    for (let i = 0; i < n; i++) {
      const x = m + i * cw; const r = ease(Math.max(0, Math.min(1, sweep - i)));
      const b = (L.lossBefore[i] / maxS) * chartH, a = (L.lossAfter[i] / maxS) * chartH * r;
      ctx.fillStyle = withAlpha(Pl.ink, 0.22); ctx.fillRect(x + 1, y0 + chartH - b, cw * 0.45, b);
      ctx.fillStyle = L.lossAfter[i] <= L.lossBefore[i] ? Pl.green : Pl.red; ctx.fillRect(x + 1 + cw * 0.45, y0 + chartH - a, cw * 0.45, a);
      if (cw >= 14) charBox(ctx, Pl, L.nextChar[i], x + cw / 2 - Math.min(12, cw * 0.4), y0 + chartH + 4, Math.min(24, cw * 0.8), Math.min(20, cw * 0.8), { size: Math.min(11, cw * 0.5) });
    }
    ctx.strokeStyle = Pl.rule; ctx.beginPath(); ctx.moveTo(m, y0 + chartH + 0.5); ctx.lineTo(w - m, y0 + chartH + 0.5); ctx.stroke();
    label(ctx, Pl, 'per next character: grey = before · coloured = after', m, h - 12, { size: 9.5 });
    if (d.stepsPerSec > 0 && t > 0.95 && w >= 560) label(ctx, Pl, `live loop above: ${d.stepsPerSec.toFixed(0)} steps/s`, w - m, 14, { size: 9.5, align: 'right', color: Pl.ink2 });
  },
  caption(t, d) {
    const L = d.learn!;
    const better = L.meanAfter < L.meanBefore;
    if (t < 0.4) return `Run the same sentence through the nudged copy. Loss ${fmt(L.meanBefore)} → ${fmt(L.meanAfter)}: ${better ? 'lower. The model is a little less surprised by this text than it was a moment ago.' : 'higher. The step was too big and overshot: the weights jumped past the good spot. That is exactly what a too-hot learning rate did to the curve above.'}${src(d)}`;
    if (t < 0.95) return `Most positions ${better ? 'got easier' : 'got harder'}; a few moved the other way — one nudge helps the average, not every character.`;
    return `This is the whole trick. The training loop above does it ${d.stepsPerSec > 0 ? `${d.stepsPerSec.toFixed(0)} times a second` : 'tens of times a second'} with a far smaller step (${d.knobs.learningRate}) on batches of ${d.knobs.batchSize} random chunks, and the curve you watched fall is these two numbers, over and over.${L.lr >= 0.4 ? '' : ' Try the “too big” step size to see it overshoot.'}`;
  },
};

export const LEARN_STEPS: Step[] = [surpriseStep, backpropStep, nudgeStep, afterStep];
