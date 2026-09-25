/**
 * One attention head on one sentence: characters in a row, arcs from the
 * selected character to what it looks at, and a small heatmap of the whole
 * T×T matrix. SVG scales with the box so it fits a phone.
 */
import { clear, h, s } from '../dom';
import { glyph } from '../format';
import { palette, withAlpha } from '../theme';

const UNIT = 22;
const BOX_Y = 118;
const H = 152;

export interface AttentionView {
  el: HTMLElement;
  update(tokens: string[], matrix: Float32Array): void;
  select(i: number): void;
}

export function attentionView(): AttentionView {
  const svg = s('svg', { role: 'img', 'aria-label': 'Attention arcs' });
  const heat = h('canvas', { width: 1, height: 1, 'aria-label': 'Attention matrix heat map' });
  const caption = h('div', { class: 'hint' }, 'Tap a character to see where it looks.');
  const el = h('div', { class: 'attn' },
    h('div', { class: 'attn__svgwrap' }, svg),
    caption,
    h('div', { class: 'heat' },
      heat,
      h('div', { class: 'hint' }, h('b', null, 'Heat map.'), ' Each row is a character; each column is an earlier character it may look at. Darker = more weight. The empty top-right triangle is the future, which it cannot see.'),
    ),
  );

  let tokens: string[] = [];
  let M: Float32Array | null = null;
  let sel = -1;

  function drawArcs(): void {
    clear(svg);
    const T = tokens.length; if (!T || !M) return;
    const P = palette();
    svg.setAttribute('viewBox', `0 0 ${T * UNIT} ${H}`);
    const cx = (i: number) => i * UNIT + UNIT / 2;
    const arc = (i: number, j: number, w: number, cls: string, width: number, opacity: number) => {
      const x1 = cx(i), x2 = cx(j);
      if (i === j) {
        // a small loop above the box
        const d = `M ${x1 - 4} ${BOX_Y - 2} C ${x1 - 12} ${BOX_Y - 26}, ${x1 + 12} ${BOX_Y - 26}, ${x1 + 4} ${BOX_Y - 2}`;
        svg.appendChild(s('path', { d, class: cls, 'stroke-width': width, 'stroke-opacity': opacity, 'data-w': w.toFixed(2) }));
        return;
      }
      const lift = Math.min(BOX_Y - 8, 14 + Math.abs(x1 - x2) * 0.42);
      const d = `M ${x1} ${BOX_Y - 2} Q ${(x1 + x2) / 2} ${BOX_Y - 2 - lift * 1.6} ${x2} ${BOX_Y - 2}`;
      svg.appendChild(s('path', { d, class: cls, 'stroke-width': width, 'stroke-opacity': opacity }));
    };
    // faint: each character's strongest look-back, to show the head's habit
    for (let i = 1; i < T; i++) {
      if (i === sel) continue;
      let best = 0, bj = 0;
      for (let j = 0; j <= i; j++) { const w = M[i * T + j]; if (w > best) { best = w; bj = j; } }
      if (best > 0.15) arc(i, bj, best, 'arc faint', 1, 0.12);
    }
    // selected query: all weights above a floor
    if (sel >= 0 && sel < T) {
      for (let j = 0; j <= sel; j++) {
        const w = M[sel * T + j];
        if (w < 0.04) continue;
        arc(sel, j, w, 'arc', 1 + w * 7, 0.25 + w * 0.75);
      }
    }
    // boxes
    for (let i = 0; i < T; i++) {
      const g = s('g', { class: 'q', 'data-sel': i === sel ? '1' : '0', tabindex: 0, role: 'button', 'aria-label': `Character ${glyph(tokens[i])} at position ${i}` });
      g.appendChild(s('rect', { x: i * UNIT + 1.5, y: BOX_Y, width: UNIT - 3, height: 30, rx: 4, fill: P.paper2, stroke: P.ruleStrong }));
      g.appendChild(s('text', { x: cx(i), y: BOX_Y + 20, 'text-anchor': 'middle', 'font-size': 14, fill: tokens[i] === ' ' || tokens[i] === '\n' ? P.muted : P.ink }, glyph(tokens[i])));
      if (i === sel) {
        // weight labels on the strongest three
        const top = [...Array(sel + 1).keys()].map((j) => [j, M![sel * T + j]] as const).sort((a, b) => b[1] - a[1]).slice(0, 3);
        for (const [j, w] of top) if (w >= 0.04) svg.appendChild(s('text', { x: cx(j), y: BOX_Y + 44, 'text-anchor': 'middle', 'font-size': 9, fill: P.red }, (w * 100).toFixed(0) + '%'));
      }
      const pick = () => select(i);
      g.addEventListener('click', pick);
      g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
      svg.appendChild(g);
    }
  }

  function drawHeat(): void {
    const T = tokens.length; if (!T || !M) return;
    heat.width = T; heat.height = T;
    const ctx = heat.getContext('2d')!;
    const img = ctx.createImageData(T, T);
    const P = palette();
    const ink = parseRgb(P.ink), paper = parseRgb(P.paper);
    const accent = parseRgb(P.red);
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
      const w = j <= i ? M[i * T + j] : 0;
      const a = j <= i ? Math.min(1, Math.pow(w, 0.6)) : 0;
      const src = i === sel ? accent : ink;
      const k = (i * T + j) * 4;
      img.data[k] = paper[0] + (src[0] - paper[0]) * a;
      img.data[k + 1] = paper[1] + (src[1] - paper[1]) * a;
      img.data[k + 2] = paper[2] + (src[2] - paper[2]) * a;
      img.data[k + 3] = j <= i ? 255 : 0;
    }
    ctx.putImageData(img, 0, 0);
  }

  function select(i: number): void {
    sel = i;
    drawArcs(); drawHeat();
    if (i >= 0 && M) {
      const T = tokens.length;
      const top = [...Array(i + 1).keys()].map((j) => [j, M![i * T + j]] as const).sort((a, b) => b[1] - a[1]).slice(0, 3);
      caption.innerHTML = '';
      caption.append(h('b', null, `“${glyph(tokens[i])}” (position ${i})`), ' looks mostly at ',
        ...top.flatMap(([j, w], k) => [k ? ', ' : '', h('b', null, `“${glyph(tokens[j])}”`), ` (${(w * 100).toFixed(0)}%)`]), '.');
    }
  }

  return {
    el,
    update(t, m) {
      tokens = t; M = m;
      if (sel < 0 || sel >= t.length) sel = t.length - 1;
      drawArcs(); drawHeat();
      if (sel >= 0) select(sel);
    },
    select,
  };
}

function parseRgb(c: string): [number, number, number] {
  const m = withAlpha(c, 1).match(/rgba?\(([^)]+)\)/);
  if (!m) return [0, 0, 0];
  const [r, g, b] = m[1].split(',').map((x) => parseFloat(x));
  return [r, g, b];
}
