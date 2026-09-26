/** Steps 1–4: one neuron, letters to vectors, self-attention (four screens), the block and the residual stream. */
import { glyph } from '../format';
import { withAlpha } from '../theme';
import { arrow, bar, charBox, ease, fmt, label, maxAbs, P, roundRect, seg, strip, valueColor } from './draw';
import { gelu } from './mini-model';
import type { Step, StepData } from './player';
import { headHabit, row, topK } from './select';

const CHAR_W_MAX = 26;

/** The sentence as a row of boxes; returns each box's x and the box width. */
function sentence(ctx: CanvasRenderingContext2D, d: StepData, x0: number, y: number, w: number, o: { hi?: number; dimAfter?: number; small?: boolean; hiColor?: string } = {}): { xs: number[]; cw: number } {
  const Pl = P();
  const T = d.fwd.tokens.length;
  const cw = Math.min(o.small ? 20 : CHAR_W_MAX, Math.floor(w / T));
  const total = cw * T;
  const start = x0 + (w - total) / 2;
  const xs: number[] = [];
  for (let i = 0; i < T; i++) {
    const x = start + i * cw;
    xs.push(x);
    const hi = o.hi === i;
    const dim = o.dimAfter != null && i > o.dimAfter;
    charBox(ctx, Pl, d.fwd.tokens[i], x + 1, y, cw - 2, cw, {
      fill: hi ? (o.hiColor ?? Pl.ink) : dim ? Pl.paper2 : Pl.paper, color: hi ? Pl.paper : dim ? Pl.muted : undefined,
      stroke: hi ? (o.hiColor ?? Pl.ink) : dim ? Pl.rule : Pl.ruleStrong, size: Math.min(14, cw * 0.55), dim,
    });
    if (dim) { // hatch the future
      ctx.save(); ctx.strokeStyle = withAlpha(Pl.muted, 0.35); ctx.lineWidth = 1;
      for (let k = -cw; k < cw; k += 5) { ctx.beginPath(); ctx.moveTo(x + 2 + k, y + cw - 2); ctx.lineTo(x + 2 + k + cw, y + 2); ctx.stroke(); }
      ctx.restore();
    }
  }
  return { xs, cw };
}

function src(d: StepData): string { return d.fwd.source === 'model' ? '' : ' (illustrative numbers — build a model to see the real ones)'; }
function pad(w: number): number { return w < 480 ? 10 : 18; }

// ------------------------------------------------------------- 1. neuron
export const neuronStep: Step = {
  id: 'neuron', short: 'One neuron', title: 'One neuron: weigh, add, bend', duration: 6,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w);
    const { fwd, pos } = d; const T = fwd.tokens.length;
    const L = fwd.layers[d.neuron.layer]; const N = L.mlpAct.length / T; const n = d.neuron.index;
    const inputs = row(L.ln2, pos, fwd.C);
    const pre = L.mlpPre[pos * N + n], act = L.mlpAct[pos * N + n];
    // sentence + activation bars ("what it responds to")
    const { xs, cw } = sentence(ctx, d, m, 8, w - 2 * m, { hi: pos });
    const barTop = 8 + cw + 6, barH = w < 560 ? 34 : 56;
    let maxA = 1e-6; for (let i = 0; i < T; i++) maxA = Math.max(maxA, Math.abs(L.mlpAct[i * N + n]));
    const showBars = seg(t, 0.72, 1);
    for (let i = 0; i < T; i++) {
      const a = L.mlpAct[i * N + n]; const hh = (Math.abs(a) / maxA) * barH * ease(showBars);
      ctx.fillStyle = a >= 0 ? withAlpha(Pl.red, i === pos ? 0.95 : 0.55) : withAlpha(Pl.blue, 0.5);
      ctx.fillRect(xs[i] + 3, barTop + barH - hh, cw - 6, hh);
    }
    ctx.strokeStyle = Pl.rule; ctx.beginPath(); ctx.moveTo(m, barTop + barH + 0.5); ctx.lineTo(w - m, barTop + barH + 0.5); ctx.stroke();
    label(ctx, Pl, showBars > 0 ? `how much neuron ${n} fires at each position` : `neuron ${n} of ${N}, layer ${d.neuron.layer + 1}`, m, barTop + barH + 12, { size: 10 });

    // inputs strip → Σ → bend (side by side on wide screens, stacked on phones)
    const narrow = w < 560;
    const y1 = barTop + barH + 34;
    const stripW = narrow ? w - 2 * m : Math.min(w - 2 * m - 190, 420);
    const reveal = seg(t, 0, 0.3);
    label(ctx, Pl, `its ${fwd.C} inputs at “${glyph(fwd.tokens[pos])}” (the stream after LayerNorm)`, m, y1 - 9, { size: 10 });
    const stripH = narrow ? 16 : 24;
    strip(ctx, Pl, inputs, 0, fwd.C, { x: m, y: y1, w: stripW, h: stripH, reveal, outline: true });
    const y2 = y1 + stripH + 14;
    const wSeg = seg(t, 0.28, 0.5);
    if (wSeg > 0) label(ctx, Pl, `× ${fwd.C} learned weights (one per input), added up`, m, y2 + 8, { size: 10, color: withAlpha(Pl.ink2, wSeg) });
    // Σ node
    const sumSeg = seg(t, 0.4, 0.68);
    const cx = m + stripW * 0.22, cy = y2 + (narrow ? 48 : 70);
    if (sumSeg > 0) {
      for (let i = 0; i < 6; i++) arrow(ctx, withAlpha(Pl.ink2, 0.35 * sumSeg), m + (i / 5) * stripW * 0.9 + 6, y1 + stripH + 2, cx, cy - 16, { width: 1, head: 4 });
      ctx.fillStyle = Pl.paper; ctx.strokeStyle = Pl.ink; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.arc(cx, cy, 17, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      label(ctx, Pl, 'Σ', cx, cy + 1, { size: 15, align: 'center', color: Pl.ink, font: 'Newsreader, Georgia, serif' });
      label(ctx, Pl, `sum + bias = ${fmt(pre * ease(sumSeg))}`, cx + 24, cy, { size: 11.5, color: Pl.ink, weight: '500' });
    }
    ctx.font = '500 11.5px "IBM Plex Mono", ui-monospace, monospace';
    const sumTextEnd = cx + 24 + ctx.measureText(`sum + bias = ${fmt(pre)}`).width + 10;
    // GELU panel
    const gSeg = seg(t, 0.62, 0.92);
    if (gSeg > 0) {
      const gw = narrow ? Math.min(220, w - 2 * m - 40) : Math.min(260, w - m - stripW - 40), gh = narrow ? Math.min(96, h - (cy + 30) - 26) : Math.min(170, h - y1 - 40);
      const gx = narrow ? m + 40 : w - m - gw, gy = narrow ? cy + 30 : y1 - 2;
      ctx.fillStyle = Pl.paper; ctx.strokeStyle = Pl.rule; roundRect(ctx, gx, gy, gw, gh, 4); ctx.fill(); ctx.stroke();
      const X = (v: number) => gx + ((v + 3) / 6) * gw, Y = (v: number) => gy + gh - 8 - ((v + 0.5) / 3.6) * (gh - 12);
      ctx.strokeStyle = Pl.rule; ctx.beginPath(); ctx.moveTo(X(-3), Y(0)); ctx.lineTo(X(3), Y(0)); ctx.moveTo(X(0), gy + 4); ctx.lineTo(X(0), gy + gh - 4); ctx.stroke();
      ctx.strokeStyle = Pl.ink; ctx.lineWidth = 1.5; ctx.beginPath();
      for (let i = 0; i <= 60; i++) { const v = -3 + (i / 60) * 6; const y = Y(gelu(v)); if (i === 0) ctx.moveTo(X(v), y); else ctx.lineTo(X(v), y); }
      ctx.stroke();
      const px = Math.max(-3, Math.min(3, pre)); const sx = -3 + (px + 3) * ease(gSeg);
      ctx.fillStyle = Pl.red; ctx.beginPath(); ctx.arc(X(sx), Y(gelu(sx)), 4, 0, Math.PI * 2); ctx.fill();
      label(ctx, Pl, 'the bend (GELU): in →', gx + 6, gy + 10, { size: 10 });
      label(ctx, Pl, '↑ out', gx + gw - 6, gy + 10, { size: 10, align: 'right' });
      if (narrow) arrow(ctx, withAlpha(Pl.ink2, 0.6 * gSeg), cx, cy + 18, cx, gy - 2, { width: 1, head: 5 });
      else arrow(ctx, withAlpha(Pl.ink2, 0.6 * gSeg), sumTextEnd, cy, gx - 4, gy + gh / 2, { width: 1, head: 5 });
      const outSeg = seg(t, 0.85, 1);
      if (outSeg > 0) label(ctx, Pl, `${fmt(pre)} in → ${fmt(act)} out`, gx + gw / 2, gy + gh + 13, { size: 11, align: 'center', color: withAlpha(Pl.red, outSeg), weight: '500' });
    }
  },
  caption(t, d) {
    const { fwd, pos } = d; const T = fwd.tokens.length;
    const L = fwd.layers[d.neuron.layer]; const N = L.mlpAct.length / T; const n = d.neuron.index;
    const pre = L.mlpPre[pos * N + n], act = L.mlpAct[pos * N + n];
    const fires = [...new Set(topK(Array.from({ length: T }, (_, i) => L.mlpAct[i * N + n]), 4).map((i) => `“${glyph(fwd.tokens[i])}”`))].slice(0, 3).join(', ');
    if (t < 0.3) return `A neuron is the smallest part. This is neuron ${n} of ${N} in layer ${d.neuron.layer + 1}, looking at position ${pos + 1}, “${glyph(fwd.tokens[pos])}”. It sees ${fwd.C} numbers.${src(d)}`;
    if (t < 0.65) return `Each input is multiplied by its own learned weight and everything is added, plus a bias. Here that comes to ${fmt(pre)}.`;
    if (t < 0.9) return `Then a bend: negative sums are squashed towards zero, positive ones pass through. ${fmt(pre)} becomes ${fmt(act)}. Without the bend, stacking layers would be pointless — it would all collapse into one multiplication.`;
    return `Along this sentence the neuron fires most after ${fires}. Nobody told it what to look for; that came from the weights, and the weights came from training.`;
  },
};

// ---------------------------------------------------------- 2. embedding
export const embedStep: Step = {
  id: 'embed', short: 'Letters → vectors', title: 'A letter becomes a list of numbers', duration: 5,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w);
    const { fwd, pos } = d;
    const { xs, cw } = sentence(ctx, d, m, 8, w - 2 * m, { hi: pos });
    const y0 = 8 + cw + 10;
    const idText = `“${glyph(fwd.tokens[pos])}” is id ${fwd.ids[pos]}; this is position ${pos + 1}`;
    ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
    const tw = ctx.measureText(idText).width;
    label(ctx, Pl, idText, Math.max(m + tw / 2, Math.min(w - m - tw / 2, xs[pos] + cw / 2)), y0, { size: 10, align: 'center', color: Pl.ink2 });
    const stripW = w - 2 * m, sh = Math.max(14, Math.min(22, (h - y0 - 90) / 4));
    const rows: [string, Float32Array, number][] = [
      [`row ${fwd.ids[pos]} of the letter table (${fwd.C} numbers)`, row(fwd.tokEmb, pos, fwd.C), seg(t, 0.05, 0.35)],
      [`the vector for position ${pos + 1} (${fwd.C} numbers)`, row(fwd.posEmb, pos, fwd.C), seg(t, 0.35, 0.62)],
      ['added together: what enters layer 1', row(fwd.x0, pos, fwd.C), seg(t, 0.66, 1)],
    ];
    const scale = Math.max(maxAbs(rows[0][1]), maxAbs(rows[1][1]), maxAbs(rows[2][1]));
    let y = y0 + 22;
    rows.forEach(([name, vec, r], k) => {
      if (k === 2) { label(ctx, Pl, '+', m + stripW / 2, y - 10, { size: 16, align: 'center', color: Pl.ink, font: 'Newsreader, Georgia, serif' }); y += 6; }
      label(ctx, Pl, name, m, y - 8, { size: 10, color: r > 0 ? Pl.ink2 : withAlpha(Pl.muted, 0.6) });
      strip(ctx, Pl, vec, 0, fwd.C, { x: m, y, w: stripW, h: sh, reveal: r, outline: true, scale });
      if (r > 0.5) {
        const nums = Array.from(vec.subarray(0, Math.min(6, fwd.C))).map((v) => fmt(v)).join('  ');
        label(ctx, Pl, `${nums}  …`, m, y + sh + 9, { size: 9.5, color: withAlpha(Pl.muted, Math.min(1, (r - 0.5) * 2)) });
      }
      y += sh + 30;
    });
    // colour key
    label(ctx, Pl, 'blue = negative · red = positive · darker = bigger', w - m, h - 8, { size: 9.5, align: 'right' });
  },
  caption(t, d) {
    const { fwd, pos } = d;
    if (t < 0.35) return `The model keeps a table with one row per character: ${fwd.vocab.length} rows of ${fwd.C} numbers. “${glyph(fwd.tokens[pos])}” is row ${fwd.ids[pos]}. Those numbers are the letter’s meaning to the model, and they are learned.${src(d)}`;
    if (t < 0.66) return `A second table has one row per position. Without it the model could not tell “ab” from “ba”: attention on its own has no sense of order.`;
    return `The two rows are simply added. The result is the residual stream for this position — a ${fwd.C}-number vector that every layer will read from and add to.`;
  },
};

// ----------------------------------------------------- 3a. attention scores
function head(d: StepData) { return d.fwd.layers[d.layer].heads[d.head]; }

export const scoresStep: Step = {
  id: 'scores', short: 'Attention: compare', title: 'Self-attention: one character asks, every earlier one answers', duration: 6,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w);
    const { fwd, pos } = d; const T = fwd.tokens.length; const hd = fwd.hd; const H = head(d);
    const { cw } = sentence(ctx, d, m, 8, w - 2 * m, { hi: pos, dimAfter: pos });
    const y0 = 8 + cw + 8;
    // query strip
    const qw = Math.min(w * 0.3, 140);
    label(ctx, Pl, `q — what “${glyph(fwd.tokens[pos])}” is looking for (${hd} numbers)`, m, y0 + 8, { size: 10, color: Pl.ink2 });
    strip(ctx, Pl, row(H.q, pos, hd), 0, hd, { x: m, y: y0 + 16, w: qw, h: 12, outline: true, reveal: seg(t, 0, 0.15) });
    // keys stacked
    const listY = y0 + 40;
    const rowsAvail = pos + 1;
    const rh = Math.max(10, Math.min(20, (h - listY - 12) / rowsAvail));
    const kx = m + 30, kw = qw;
    const scoreX = kx + kw + 12;
    const barW = Math.max(40, w - m - scoreX - 60);
    const scores = Array.from({ length: pos + 1 }, (_, j) => H.scores[pos * T + j]);
    const scoreMin = Math.min(...scores);
    const scoreMax = Math.max(...scores);
    const scoreRange = scoreMax - scoreMin;
    const minBar = 0.08;
    label(ctx, Pl, 'k of each earlier one', kx, listY - 8, { size: 10, color: Pl.ink2 });
    label(ctx, Pl, 'score = q·k ÷ √' + hd, scoreX + barW + 6, listY - 8, { size: 10, color: Pl.ink2, align: 'right' });
    for (let j = 0; j <= pos; j++) {
      const r = seg(t, 0.15 + (j / (pos + 1)) * 0.75, 0.15 + ((j + 1) / (pos + 1)) * 0.75);
      const y = listY + j * rh;
      charBox(ctx, Pl, fwd.tokens[j], m, y, Math.min(22, rh - 1), Math.min(22, rh - 1) < rh ? Math.min(22, rh - 1) : rh - 1, { size: Math.min(12, rh * 0.6), fill: j === pos ? Pl.ink : undefined, color: j === pos ? Pl.paper : undefined });
      strip(ctx, Pl, row(H.k, j, hd), 0, hd, { x: kx, y: y + 1, w: kw, h: Math.max(6, rh - 4), reveal: r, gap: 0 });
      if (r > 0.5) {
        const reveal = ease((r - 0.5) * 2);
        const s = scores[j] * reveal;
        const relative = scoreRange > 1e-6 ? (scores[j] - scoreMin) / scoreRange : 1;
        const len = barW * (minBar + (1 - minBar) * relative) * reveal;
        ctx.fillStyle = withAlpha(Pl.ink, 0.06); ctx.fillRect(scoreX, y + 1, barW, Math.max(6, rh - 4));
        ctx.fillStyle = scores[j] >= 0 ? Pl.red : Pl.blue;
        ctx.fillRect(scoreX, y + 1, len, Math.max(6, rh - 4));
        label(ctx, Pl, fmt(s), scoreX + barW + 6, y + rh / 2, { size: 10, color: Pl.ink });
      }
      // connect q to this k while it is being computed
      if (r > 0 && r < 1) arrow(ctx, withAlpha(Pl.gold, 0.9), m + qw / 2, y0 + 28, kx + kw / 2, y, { width: 1.2, head: 4 });
    }
    if (pos < T - 1) label(ctx, Pl, `${T - 1 - pos} later character${T - 1 - pos > 1 ? 's' : ''} hidden: it cannot look ahead`, w - m, y0 + 8, { size: 10, align: 'right', color: Pl.muted });
  },
  caption(t, d) {
    const { fwd, pos } = d; const hd = fwd.hd; const H = head(d); const T = fwd.tokens.length;
    const best = topK(Array.from({ length: pos + 1 }, (_, j) => H.scores[pos * T + j]), 1)[0];
    if (t < 0.15) return `Layer ${d.layer + 1}, head ${d.head + 1}. Every position turns its vector into a small query q (${hd} numbers) and a key k (${hd} numbers), each with its own learned weights.${src(d)}`;
    if (t < 0.9) return `The query of “${glyph(fwd.tokens[pos])}” is dotted with the key of every character up to and including itself: multiply pairwise, add, divide by √${hd} so the numbers stay tame. A big score means “this one matters to me”.`;
    return `Highest score: “${glyph(fwd.tokens[best])}” at position ${best + 1} (${fmt(H.scores[pos * T + best])}). Characters after position ${pos + 1} are masked: a GPT predicts the next character, so it may never peek at it.`;
  },
};

// ------------------------------------------------------------ 3b. softmax
export const softmaxStep: Step = {
  id: 'softmax', short: 'Attention: share', title: 'Softmax: scores become shares of attention', duration: 5,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w);
    const { fwd, pos } = d; const T = fwd.tokens.length; const H = head(d);
    const { cw } = sentence(ctx, d, m, 8, w - 2 * m, { hi: pos, dimAfter: pos });
    const listY = 8 + cw + 30;
    const rh = Math.max(11, Math.min(22, (h - listY - 20) / (pos + 1)));
    const scores = Array.from({ length: pos + 1 }, (_, j) => H.scores[pos * T + j]);
    const shares = Array.from({ length: pos + 1 }, (_, j) => H.attn[pos * T + j]);
    const sMax = Math.max(1e-6, ...scores.map(Math.abs));
    const mix = ease(seg(t, 0.35, 0.8));
    const bx = m + 30, bw = w - m - bx - 56;
    label(ctx, Pl, mix < 0.5 ? 'raw scores (any size, any sign)' : 'shares: e^score, divided by their total', bx, listY - 9, { size: 10, color: Pl.ink2 });
    for (let j = 0; j <= pos; j++) {
      const y = listY + j * rh;
      charBox(ctx, Pl, fwd.tokens[j], m, y, rh - 2, rh - 2, { size: Math.min(12, rh * 0.6) });
      const half = bw / 2;
      const s = scores[j]; const rawLen = (Math.abs(s) / sMax) * half;
      const rawX = s >= 0 ? bx + half : bx + half - rawLen;
      const shareLen = shares[j] * bw;
      // interpolate geometry raw → share
      const x = rawX + (bx - rawX) * mix, len = rawLen + (shareLen - rawLen) * mix;
      ctx.fillStyle = withAlpha(Pl.ink, 0.06); ctx.fillRect(bx, y + 1, bw, rh - 4);
      const col = s >= 0 ? Pl.red : Pl.blue;
      ctx.fillStyle = mix < 1 ? col : Pl.red;
      ctx.fillRect(x, y + 1, Math.max(0.5, len), rh - 4);
      const txt = mix < 0.5 ? fmt(s) : `${(shares[j] * 100).toFixed(0)}%`;
      label(ctx, Pl, txt, bx + bw + 6, y + rh / 2, { size: 10, color: Pl.ink });
    }
    if (mix > 0.5) {
      const total = shares.reduce((a, b) => a + b, 0) * 100;
      label(ctx, Pl, `total ${total.toFixed(0)}%`, w - m, listY + (pos + 1) * rh + 8, { size: 10, color: Pl.ink2, weight: '500', align: 'right' });
    }
  },
  caption(t, d) {
    const { fwd, pos } = d; const T = fwd.tokens.length; const H = head(d);
    const shares = Array.from({ length: pos + 1 }, (_, j) => H.attn[pos * T + j]);
    const best = topK(shares, 2);
    if (t < 0.35) return `Raw scores can be any size and any sign. To use them as weights they have to be positive and add up to one.`;
    if (t < 0.8) return `Softmax does that: e to the power of each score, divided by the sum. Big scores become big shares; small and negative ones fade to almost nothing.`;
    return `“${glyph(fwd.tokens[pos])}” now spends ${(shares[best[0]] * 100).toFixed(0)}% of its attention on “${glyph(fwd.tokens[best[0]])}”${best[1] != null ? ` and ${(shares[best[1]] * 100).toFixed(0)}% on “${glyph(fwd.tokens[best[1]])}”` : ''}. These are the arcs you saw in “Look inside”.`;
  },
};

// -------------------------------------------------------------- 3c. blend
export const blendStep: Step = {
  id: 'blend', short: 'Attention: blend', title: 'The weighted blend: what the character takes with it', duration: 5,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w);
    const { fwd, pos } = d; const T = fwd.tokens.length; const hd = fwd.hd; const H = head(d);
    const { cw } = sentence(ctx, d, m, 8, w - 2 * m, { hi: pos, dimAfter: pos });
    const listY = 8 + cw + 26;
    const outH = 22;
    const rh = Math.max(9, Math.min(18, (h - listY - outH - 50) / (pos + 1)));
    const vx = m + 30 + 40, vw = w - m - vx;
    const scale = maxAbs(H.v);
    label(ctx, Pl, 'share × v (each character’s value vector)', vx, listY - 8, { size: 10, color: Pl.ink2 });
    const prog = seg(t, 0.05, 0.85);
    const upto = Math.floor(prog * (pos + 1)); // how many rows have flowed in
    const acc = new Float32Array(hd);
    for (let j = 0; j <= pos; j++) {
      const y = listY + j * rh;
      const share = H.attn[pos * T + j];
      charBox(ctx, Pl, fwd.tokens[j], m, y, rh - 1, rh - 1, { size: Math.min(11, rh * 0.6) });
      label(ctx, Pl, `${(share * 100).toFixed(0)}%`, m + rh + 4, y + rh / 2, { size: 9.5, color: Pl.ink2 });
      ctx.save(); ctx.globalAlpha = 0.25 + 0.75 * Math.min(1, share * 3);
      strip(ctx, Pl, row(H.v, j, hd), 0, hd, { x: vx, y: y + 1, w: vw, h: Math.max(5, rh - 3), gap: 0, scale });
      ctx.restore();
      const flowing = j < upto || (j === upto && prog < 1);
      if (j < upto || prog >= 1) for (let k = 0; k < hd; k++) acc[k] += share * H.v[j * hd + k];
      if (flowing && j === upto) arrow(ctx, withAlpha(Pl.gold, 0.9), vx + vw / 2, y + rh, vx + vw / 2, listY + (pos + 1) * rh + 18, { width: 1.5, head: 5 });
    }
    const oy = listY + (pos + 1) * rh + 22;
    label(ctx, Pl, `= head output for “${glyph(fwd.tokens[pos])}” (${hd} numbers)`, vx, oy - 8, { size: 10, color: Pl.ink2 });
    const finalOut = row(H.out, pos, hd);
    strip(ctx, Pl, prog >= 1 ? finalOut : acc, 0, hd, { x: vx, y: oy, w: vw, h: outH, outline: true, scale: maxAbs(finalOut) });
  },
  caption(t, d) {
    const { fwd, pos } = d; const hd = fwd.hd;
    if (t < 0.4) return `Each position also makes a value vector v (${hd} numbers): the information it is willing to hand over.${src(d)}`;
    if (t < 0.85) return `“${glyph(fwd.tokens[pos])}” takes every earlier v, scaled by its share, and adds them up. A 60% share means most of the output is that character’s value.`;
    return `That blend is this head’s output for this position. It gets projected back to ${fwd.C} numbers and added to the residual stream — the character now carries a bit of what it looked at.`;
  },
};

// -------------------------------------------------------------- 3d. heads
export const headsStep: Step = {
  id: 'heads', short: 'Four heads', title: 'Four heads look at the same sentence for different things', duration: 5,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w);
    const { fwd, pos } = d; const T = fwd.tokens.length; const nH = fwd.nHead;
    const cols = w < 640 ? 2 : Math.min(4, nH);
    const rows = Math.ceil(nH / cols);
    const gw = (w - 2 * m - (cols - 1) * 10) / cols, gh = (h - 16 - (rows - 1) * 10) / rows;
    const L = fwd.layers[d.layer];
    for (let hh = 0; hh < nH; hh++) {
      const r = ease(seg(t, hh / nH * 0.8, hh / nH * 0.8 + 0.25));
      const gx = m + (hh % cols) * (gw + 10), gy = 8 + Math.floor(hh / cols) * (gh + 10);
      ctx.save(); ctx.globalAlpha = 0.15 + 0.85 * r;
      ctx.fillStyle = hh === d.head ? withAlpha(Pl.gold, 0.12) : Pl.paper; ctx.strokeStyle = hh === d.head ? Pl.gold : Pl.rule;
      roundRect(ctx, gx, gy, gw, gh, 5); ctx.fill(); ctx.stroke();
      label(ctx, Pl, `head ${hh + 1}${L.heads[hh].ablated ? ' · off' : ''}`, gx + 8, gy + 11, { size: 10.5, color: Pl.ink, weight: '500' });
      // mini sentence with bars = this head's shares for the query
      const cw = Math.min(16, (gw - 16) / T);
      const sx = gx + 8 + ((gw - 16) - cw * T) / 2;
      const barH = Math.max(20, gh - 62);
      const A = L.heads[hh].attn;
      let maxShare = 1e-6, maxJ = 0;
      for (let j = 0; j <= pos; j++) if (A[pos * T + j] > maxShare) { maxShare = A[pos * T + j]; maxJ = j; }
      for (let j = 0; j < T; j++) {
        const share = j <= pos ? A[pos * T + j] : 0;
        const bh = (share / maxShare) * (barH - 14) * r;
        ctx.fillStyle = withAlpha(Pl.red, j <= pos ? 0.85 : 0.1);
        ctx.fillRect(sx + j * cw + 1.5, gy + 20 + barH - bh, cw - 3, bh);
        if (j === maxJ && r > 0.9) label(ctx, Pl, `${(share * 100).toFixed(0)}%`, sx + j * cw + cw / 2, gy + 20 + barH - bh - 7, { size: 9, align: 'center', color: Pl.red });
        charBox(ctx, Pl, fwd.tokens[j], sx + j * cw + 0.5, gy + 24 + barH, cw - 1, cw - 1, { size: Math.min(10, cw * 0.6), fill: j === pos ? Pl.ink : undefined, color: j === pos ? Pl.paper : undefined, dim: j > pos });
      }
      const habit = headHabit(fwd, d.layer, hh);
      ctx.font = `9.5px "IBM Plex Mono", ui-monospace, monospace`;
      const words = habit.split(' '); let line = ''; let ly = gy + 24 + barH + cw + 10;
      for (const wd of words) {
        const test = line ? line + ' ' + wd : wd;
        if (ctx.measureText(test).width > gw - 16 && line) { label(ctx, Pl, line, gx + 8, ly, { size: 9.5, color: Pl.ink2 }); line = wd; ly += 11; } else line = test;
      }
      if (line) label(ctx, Pl, line, gx + 8, ly, { size: 9.5, color: Pl.ink2 });
      ctx.restore();
    }
  },
  caption(t, d) {
    const { fwd, pos } = d;
    if (t < 0.5) return `The layer does not run one attention but ${fwd.nHead} in parallel, each with its own q, k and v weights. The bars are each head’s shares for “${glyph(fwd.tokens[pos])}”.${src(d)}`;
    return `Nobody assigned the heads a job. The habits written under each one are read off the numbers: one tends to watch the previous character, another the start of the word, another itself. Their outputs are glued side by side (${fwd.nHead} × ${fwd.hd} = ${fwd.C}) and projected back into the stream.`;
  },
};

// ---------------------------------------------------------------- 4. block
export const blockStep: Step = {
  id: 'block', short: 'The block', title: 'One block, the residual stream, and the last step to a probability', duration: 8,
  draw(ctx, w, h, t, d) {
    const Pl = P(); const m = pad(w);
    const { fwd, pos } = d; const T = fwd.tokens.length; const C = fwd.C; const L = fwd.layers[d.layer];
    const twoCol = w >= 640;
    const pipeW = twoCol ? w * 0.56 : w - 2 * m;
    const xIn = d.layer === 0 ? row(fwd.x0, pos, C) : row(fwd.layers[d.layer - 1].resid2, pos, C);
    const stages: { name: string; vec: Float32Array | null; n: number; kind: 'strip' | 'add' | 'grid' }[] = [
      { name: `x in — the stream at “${glyph(fwd.tokens[pos])}” (${C})`, vec: xIn, n: C, kind: 'strip' },
      { name: 'LayerNorm 1 (rescaled to a standard size)', vec: row(L.ln1, pos, C), n: C, kind: 'strip' },
      { name: `attention (${fwd.nHead} heads, projected back to ${C})`, vec: row(L.attnProj, pos, C), n: C, kind: 'strip' },
      { name: '+ added back to the stream', vec: row(L.resid1, pos, C), n: C, kind: 'add' },
      { name: 'LayerNorm 2', vec: row(L.ln2, pos, C), n: C, kind: 'strip' },
      { name: `MLP: ${4 * C} neurons like step 1, after the bend`, vec: row(L.mlpAct, pos, 4 * C), n: 4 * C, kind: 'grid' },
      { name: `neurons combined back to ${C}`, vec: row(L.mlpOut, pos, C), n: C, kind: 'strip' },
      { name: '+ added back: x out, the next layer’s x in', vec: row(L.resid2, pos, C), n: C, kind: 'add' },
    ];
    const reserve = twoCol ? 0 : 58; // room for the probabilities under the pipeline on phones
    const gridH = Math.min(64, Math.max(40, (h - reserve - 40) / 5));
    const rowH = (h - reserve - 24 - gridH) / (stages.length - 1);
    const pulse = seg(t, 0, 0.8) * stages.length; // which stage the pulse has reached
    let y = 10;
    const streamX = m + 4;
    for (let i = 0; i < stages.length; i++) {
      const s = stages[i];
      const on = pulse >= i; const part = Math.min(1, pulse - i);
      const alpha = on ? 1 : 0.28;
      ctx.save(); ctx.globalAlpha = alpha;
      const isGrid = s.kind === 'grid';
      const hh = isGrid ? gridH - 16 : Math.max(8, rowH - 16);
      label(ctx, Pl, s.name, streamX + 26, y - 1, { size: 9.5, color: s.kind === 'add' ? Pl.ink : Pl.ink2, weight: s.kind === 'add' ? '500' : undefined });
      if (isGrid) {
        const N = s.n; const cols = Math.ceil(Math.sqrt(N * 4)); const rows = Math.ceil(N / cols);
        const cell = Math.min((pipeW - 30) / cols, hh / rows);
        const scale = maxAbs(s.vec!);
        for (let k = 0; k < N; k++) {
          const v = s.vec![k]; const cx = streamX + 26 + (k % cols) * cell, cy = y + 6 + Math.floor(k / cols) * cell;
          ctx.fillStyle = k < N * part ? valueColor(Pl, v, scale) : withAlpha(Pl.ink, 0.05);
          ctx.fillRect(cx, cy, Math.max(1, cell - 1), Math.max(1, cell - 1));
        }
      } else {
        strip(ctx, Pl, s.vec!, 0, s.n, { x: streamX + 26, y: y + 6, w: pipeW - 30, h: hh, reveal: on ? part : 0, outline: true, gap: 0 });
      }
      // the stream line on the left, with + circles
      ctx.strokeStyle = on ? Pl.ink : Pl.rule; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(streamX + 8, y - 6); ctx.lineTo(streamX + 8, y + (isGrid ? gridH : rowH) - 6); ctx.stroke();
      if (s.kind === 'add') {
        ctx.fillStyle = Pl.paper; ctx.beginPath(); ctx.arc(streamX + 8, y + 6 + hh / 2, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        label(ctx, Pl, '+', streamX + 8, y + 7 + hh / 2, { size: 12, align: 'center', color: Pl.ink });
      } else if (i > 0) {
        arrow(ctx, on ? Pl.ink2 : Pl.rule, streamX + 8, y + 6 + hh / 2, streamX + 24, y + 6 + hh / 2, { width: 1, head: 4 });
      }
      ctx.restore();
      y += isGrid ? gridH : rowH;
    }
    // final: probabilities for the next character (after the LAST position)
    const pSeg = seg(t, 0.8, 1);
    if (pSeg > 0) {
      ctx.save(); ctx.globalAlpha = pSeg;
      if (twoCol) {
        const px = m + pipeW + 24, py = 10;
        label(ctx, Pl, `× ${fwd.nLayer} layers → final LayerNorm → ${fwd.vocab.length} scores → softmax`, px, py + 4, { size: 10, color: Pl.ink2 });
        label(ctx, Pl, `next character after “${glyph(fwd.tokens[T - 1])}”:`, px, py + 20, { size: 10.5, color: Pl.ink, weight: '500' });
        const top = fwd.top.slice(0, 7); const pw = w - m - px - 60;
        top.forEach((tp, i) => {
          const yy = py + 34 + i * 20;
          charBox(ctx, Pl, tp.char, px, yy, 16, 16, { size: 11 });
          bar(ctx, Pl, px + 22, yy + 3, pw, 10, tp.p / Math.max(1e-6, top[0].p) * ease(pSeg), i === 0 ? Pl.red : Pl.ink, `${(tp.p * 100).toFixed(tp.p < 0.1 ? 1 : 0)}%`);
        });
      } else {
        const py = h - reserve + 4;
        label(ctx, Pl, `× ${fwd.nLayer} layers → final LayerNorm → ${fwd.vocab.length} scores → softmax → next after “${glyph(fwd.tokens[T - 1])}”:`, m, py + 4, { size: 9.5, color: Pl.ink2 });
        const top = fwd.top.slice(0, 5); const cellW = (w - 2 * m) / 5;
        top.forEach((tp, i) => {
          const x = m + i * cellW;
          charBox(ctx, Pl, tp.char, x, py + 14, 18, 18, { size: 12, fill: i === 0 ? Pl.red : undefined, color: i === 0 ? Pl.paper : undefined, stroke: i === 0 ? Pl.red : undefined });
          bar(ctx, Pl, x + 22, py + 18, cellW - 30, 10, tp.p / Math.max(1e-6, top[0].p) * ease(pSeg), i === 0 ? Pl.red : Pl.ink);
          label(ctx, Pl, `${(tp.p * 100).toFixed(tp.p < 0.1 ? 1 : 0)}%`, x + 22, py + 38, { size: 9.5, color: Pl.ink });
        });
      }
      ctx.restore();
    }
  },
  caption(t, d) {
    const { fwd } = d;
    if (t < 0.25) return `Now the whole block. The residual stream is the vector on the left; every part reads it, computes something, and adds its answer back. Nothing overwrites it.${src(d)}`;
    if (t < 0.55) return `LayerNorm rescales the vector so the next part gets numbers of a standard size. Attention (steps 3–6) contributes what this character gathered from the others, and is added back.`;
    if (t < 0.8) return `Then the MLP: ${4 * fwd.C} neurons like the one in step 1, each with its own ${fwd.C} weights and its own bend, lighting up on their own patterns; their outputs are combined back to ${fwd.C} numbers and added to the stream.`;
    const top = fwd.top[0];
    return `${fwd.nLayer} such blocks, then a final LayerNorm and a score for each of the ${fwd.vocab.length} characters (the letter table used backwards). Softmax again: after “${glyph(fwd.tokens[fwd.tokens.length - 1])}” the model gives “${glyph(top.char)}” ${(top.p * 100).toFixed(0)}%.${d.fwd.loss != null ? ` Its average surprise on this sentence is ${fmt(d.fwd.loss)} nats.` : ''}`;
  },
};

export const FORWARD_STEPS: Step[] = [neuronStep, embedStep, scoresStep, softmaxStep, blendStep, headsStep, blockStep];
