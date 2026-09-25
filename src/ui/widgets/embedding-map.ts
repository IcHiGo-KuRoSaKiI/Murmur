/** 2-D PCA of the character embeddings on a canvas, coloured by what kind of character it is, animated between refreshes. */
import { fitCanvas, h, watchVisible } from '../dom';
import { charKind, glyph, KIND_LABEL, type CharKind } from '../format';
import { onThemeChange, palette, reducedMotion, withAlpha, type Palette } from '../theme';
import type { EmbeddingResult } from '../engine-client';

const KINDS: CharKind[] = ['vowel', 'consonant', 'upper', 'digit', 'punct', 'space'];
const kindColor = (P: Palette, k: CharKind): string =>
  ({ vowel: P.red, consonant: P.ink, upper: P.gold, digit: P.blue, punct: P.muted, space: P.green })[k];

interface Pt { char: string; kind: CharKind; x: number; y: number; tx: number; ty: number; fx: number; fy: number }

export function embeddingMap(): { el: HTMLElement; update(r: EmbeddingResult): void; reset(): void } {
  const canvas = h('canvas', { class: 'embed__canvas', role: 'img', 'aria-label': 'Map of character embeddings' });
  const P0 = palette();
  const legend = h('div', { class: 'embed__legend' }, ...KINDS.map((k) => h('span', null, h('i', { style: { background: kindColor(P0, k) } }), KIND_LABEL[k])));
  const caption = h('div', { class: 'hint' }, 'Waiting for the first map.');
  const el = h('div', { class: 'embed' }, canvas, legend, caption);

  let pts: Pt[] = [];
  let prevAxes: [number, number] | null = null; // sign alignment across refreshes
  let anim: number | null = null;
  let visible = false;
  let dirty = false;

  function draw(): void {
    if (!visible) { dirty = true; return; }
    dirty = false;
    const { w, h: hh, dpr } = fitCanvas(canvas);
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const P = palette();
    ctx.clearRect(0, 0, w, hh);
    if (!pts.length) {
      ctx.fillStyle = P.muted; ctx.font = 'italic 14px Newsreader, Georgia, serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('The embedding map appears once the model exists.', w / 2, hh / 2);
      return;
    }
    // axes cross
    ctx.strokeStyle = P.rule; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, hh); ctx.moveTo(0, hh / 2); ctx.lineTo(w, hh / 2); ctx.stroke();
    ctx.fillStyle = P.muted; ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText('PC 1 →', 8, hh - 16); ctx.save(); ctx.translate(10, 8); ctx.fillText('PC 2 ↑', 0, 0); ctx.restore();
    // scale
    let r = 1e-6; for (const p of pts) r = Math.max(r, Math.abs(p.x), Math.abs(p.y));
    const pad = 26; const sc = Math.min(w, hh) / 2 - pad;
    const X = (x: number) => w / 2 + (x / r) * sc, Y = (y: number) => hh / 2 - (y / r) * sc;
    ctx.font = '12px "IBM Plex Mono", ui-monospace, monospace'; ctx.textBaseline = 'middle';
    for (const p of pts) {
      const x = X(p.x), y = Y(p.y); const c = kindColor(P, p.kind);
      ctx.fillStyle = withAlpha(c, 0.9);
      ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = c; ctx.textAlign = 'left';
      ctx.fillText(glyph(p.char), x + 5, y - 1);
    }
  }

  function animate(): void {
    if (anim) cancelAnimationFrame(anim);
    if (reducedMotion()) { for (const p of pts) { p.x = p.tx; p.y = p.ty; } draw(); return; }
    const t0 = performance.now(); const D = 700;
    const step = (now: number) => {
      const t = Math.min(1, (now - t0) / D); const e = 1 - Math.pow(1 - t, 3);
      for (const p of pts) { p.x = p.fx + (p.tx - p.fx) * e; p.y = p.fy + (p.ty - p.fy) * e; }
      draw();
      anim = t < 1 ? requestAnimationFrame(step) : null;
    };
    anim = requestAnimationFrame(step);
  }

  onThemeChange(draw);
  new ResizeObserver(draw).observe(canvas);
  watchVisible(canvas, (v) => { visible = v; if (v && dirty) draw(); });

  return {
    el,
    update(r) {
      // PCA axes have arbitrary sign; flip to match the previous frame so points do not jump across.
      let sx = 1, sy = 1;
      if (prevAxes && pts.length === r.points.length) {
        let dx = 0, dy = 0;
        for (let i = 0; i < pts.length; i++) { dx += pts[i].tx * r.points[i].x; dy += pts[i].ty * r.points[i].y; }
        sx = dx < 0 ? -1 : 1; sy = dy < 0 ? -1 : 1;
      }
      const byChar = new Map(pts.map((p) => [p.char, p]));
      pts = r.points.map((q) => {
        const old = byChar.get(q.char);
        const tx = q.x * sx, ty = q.y * sy;
        return { char: q.char, kind: charKind(q.char), x: old?.x ?? tx, y: old?.y ?? ty, fx: old?.x ?? tx, fy: old?.y ?? ty, tx, ty };
      });
      prevAxes = [sx, sy];
      caption.textContent = `${pts.length} characters. These two directions keep ${(r.explained[0] * 100).toFixed(0)}% + ${(r.explained[1] * 100).toFixed(0)}% of the spread.`;
      animate();
    },
    reset() { pts = []; prevAxes = null; caption.textContent = 'Waiting for the first map.'; draw(); },
  };
}
