/** Canvas primitives shared by the chapter's steps: value strips, bars, labels, arrows. Colours come from the theme. */
import { palette, withAlpha, type Palette } from '../theme';
import { glyph } from '../format';

export const MONO = '"IBM Plex Mono", ui-monospace, Menlo, monospace';
export const SERIF = 'Newsreader, Georgia, serif';

export type Ctx = CanvasRenderingContext2D;

/** Signed value → colour: blue below zero, red above, paper at zero. `scale` is the |value| that saturates. */
export function valueColor(P: Palette, v: number, scale: number): string {
  if (!Number.isFinite(v)) return P.rule;
  const a = Math.min(1, Math.abs(v) / Math.max(1e-6, scale));
  return withAlpha(v >= 0 ? P.red : P.blue, 0.08 + 0.92 * Math.pow(a, 0.7));
}

export function maxAbs(a: ArrayLike<number>, from = 0, to = a.length): number {
  let m = 1e-6;
  for (let i = from; i < to; i++) { const x = Math.abs(a[i]); if (Number.isFinite(x) && x > m) m = x; }
  return m;
}

export interface StripOpts { x: number; y: number; w: number; h: number; scale?: number; reveal?: number; outline?: boolean; gap?: number }

/** A row of coloured cells for a vector. `reveal` (0..1) draws only the first fraction of cells. */
export function strip(ctx: Ctx, P: Palette, values: ArrayLike<number>, from: number, n: number, o: StripOpts): void {
  const scale = o.scale ?? maxAbs(values, from, from + n);
  const gap = o.gap ?? (o.w / n > 6 ? 1 : 0);
  const cw = o.w / n;
  const shown = o.reveal == null ? n : Math.round(n * Math.max(0, Math.min(1, o.reveal)));
  ctx.fillStyle = withAlpha(P.ink, 0.05);
  ctx.fillRect(o.x, o.y, o.w, o.h);
  for (let i = 0; i < shown; i++) {
    ctx.fillStyle = valueColor(P, values[from + i], scale);
    ctx.fillRect(o.x + i * cw + gap / 2, o.y, Math.max(0.5, cw - gap), o.h);
  }
  if (o.outline) { ctx.strokeStyle = P.ruleStrong; ctx.lineWidth = 1; ctx.strokeRect(o.x + 0.5, o.y + 0.5, o.w - 1, o.h - 1); }
}

/** A square grid of coloured cells (row-major). */
export function grid(ctx: Ctx, P: Palette, values: ArrayLike<number>, rows: number, cols: number, x: number, y: number, size: number, scale?: number, reveal = 1): void {
  const sc = scale ?? maxAbs(values);
  const cell = size / Math.max(rows, cols);
  const total = rows * cols;
  const shown = Math.round(total * reveal);
  for (let i = 0; i < total; i++) {
    const r = Math.floor(i / cols), c = i % cols;
    ctx.fillStyle = i < shown ? valueColor(P, values[i], sc) : withAlpha(P.ink, 0.05);
    ctx.fillRect(x + c * cell + 0.5, y + r * cell + 0.5, cell - 1, cell - 1);
  }
}

export function label(ctx: Ctx, P: Palette, text: string, x: number, y: number, o: { size?: number; color?: string; align?: CanvasTextAlign; font?: string; base?: CanvasTextBaseline; weight?: string } = {}): void {
  ctx.font = `${o.weight ?? ''} ${o.size ?? 11}px ${o.font ?? MONO}`.trim();
  ctx.fillStyle = o.color ?? P.muted;
  ctx.textAlign = o.align ?? 'left';
  ctx.textBaseline = o.base ?? 'middle';
  ctx.fillText(text, x, y);
}

/** A character in a small box. */
export function charBox(ctx: Ctx, P: Palette, ch: string, x: number, y: number, w: number, h: number, o: { fill?: string; color?: string; stroke?: string; size?: number; dim?: boolean } = {}): void {
  ctx.fillStyle = o.fill ?? P.paper;
  ctx.strokeStyle = o.stroke ?? P.ruleStrong;
  ctx.lineWidth = 1;
  roundRect(ctx, x + 0.5, y + 0.5, w - 1, h - 1, 3); ctx.fill(); ctx.stroke();
  const isSpace = ch === ' ' || ch === '\n';
  label(ctx, P, glyph(ch), x + w / 2, y + h / 2 + 0.5, { size: o.size ?? Math.min(14, h * 0.6), color: o.color ?? (isSpace || o.dim ? P.muted : P.ink), align: 'center' });
}

export function roundRect(ctx: Ctx, x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.closePath();
}

export function arrow(ctx: Ctx, color: string, x1: number, y1: number, x2: number, y2: number, o: { width?: number; head?: number; dash?: number[]; alpha?: number } = {}): void {
  const head = o.head ?? 6;
  ctx.save();
  ctx.globalAlpha = o.alpha ?? 1;
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = o.width ?? 1.2;
  if (o.dash) ctx.setLineDash(o.dash);
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  ctx.setLineDash([]);
  const ang = Math.atan2(y2 - y1, x2 - x1);
  ctx.beginPath(); ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(ang - 0.45), y2 - head * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - head * Math.cos(ang + 0.45), y2 - head * Math.sin(ang + 0.45));
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

/** Horizontal bar with a value label. `frac` is 0..1 of `w`. */
export function bar(ctx: Ctx, P: Palette, x: number, y: number, w: number, h: number, frac: number, color: string, text?: string): void {
  ctx.fillStyle = withAlpha(P.ink, 0.06); ctx.fillRect(x, y, w, h);
  ctx.fillStyle = color; ctx.fillRect(x, y, Math.max(0, Math.min(1, frac)) * w, h);
  if (text) label(ctx, P, text, x + w + 6, y + h / 2, { size: 10, color: P.ink2 });
}

export function fmt(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return '—';
  const s = v.toFixed(digits);
  return v >= 0 ? s : s.replace('-', '−');
}

/** Ease-out cubic. */
export function ease(t: number): number { return 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3); }
/** Map t from [a,b] to 0..1 (clamped). */
export function seg(t: number, a: number, b: number): number { return Math.max(0, Math.min(1, (t - a) / (b - a))); }

export function P(): Palette { return palette(); }
