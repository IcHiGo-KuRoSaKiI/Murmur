/** Twelve bars for the next character, plus "everything else". Updated in place; widths animate in CSS. */
import { h } from '../dom';
import { fmtPct, glyph } from '../format';
import type { ProbsResult } from '../engine-client';

export function probBars(): { el: HTMLElement; update(r: ProbsResult): void; reset(): void } {
  const rows: { el: HTMLElement; c: HTMLElement; bar: HTMLElement; p: HTMLElement }[] = [];
  const el = h('div', { class: 'probs', role: 'list', 'aria-label': 'Next-character probabilities' });
  for (let i = 0; i < 13; i++) {
    const c = h('span', { class: 'c' }, i === 12 ? 'rest' : '·');
    const bar = h('b', { style: { '--w': '0%' } });
    const p = h('span', { class: 'p' }, '');
    const row = h('div', { class: 'prob' + (i === 12 ? ' is-rest' : ''), role: 'listitem' }, c, h('span', { class: 'bar' }, bar), p);
    rows.push({ el: row, c, bar, p });
    el.appendChild(row);
  }
  return {
    el,
    update(r) {
      const max = Math.max(1e-6, ...r.top.map((t) => t.p), r.rest);
      r.top.forEach((t, i) => {
        const row = rows[i]; if (!row) return;
        row.c.textContent = glyph(t.char);
        row.c.className = 'c' + (t.char === ' ' ? ' k-space' : t.char === '\n' ? ' k-nl' : '');
        row.bar.style.setProperty('--w', ((t.p / max) * 100).toFixed(1) + '%');
        row.p.textContent = fmtPct(t.p);
        row.el.setAttribute('aria-label', `${glyph(t.char)}: ${fmtPct(t.p)}`);
        row.el.hidden = false;
      });
      for (let i = r.top.length; i < 12; i++) rows[i].el.hidden = true;
      const rest = rows[12];
      rest.bar.style.setProperty('--w', ((r.rest / max) * 100).toFixed(1) + '%');
      rest.p.textContent = fmtPct(r.rest);
    },
    reset() { for (const r of rows) { r.bar.style.setProperty('--w', '0%'); r.p.textContent = ''; } },
  };
}
