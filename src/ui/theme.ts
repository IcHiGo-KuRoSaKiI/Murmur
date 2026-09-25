/** Colours for canvas drawing come from the same CSS variables the page uses. */

export interface Palette {
  paper: string; paper2: string; paper3: string; ink: string; ink2: string; muted: string; rule: string; ruleStrong: string;
  red: string; blue: string; gold: string; green: string;
}

let cache: Palette | null = null;
const listeners = new Set<() => void>();

function read(): Palette {
  const cs = getComputedStyle(document.documentElement);
  const v = (n: string) => cs.getPropertyValue(n).trim();
  return {
    paper: v('--paper'), paper2: v('--paper-2'), paper3: v('--paper-3'), ink: v('--ink'), ink2: v('--ink-2'), muted: v('--muted'),
    rule: v('--rule'), ruleStrong: v('--rule-strong'), red: v('--red'), blue: v('--blue'), gold: v('--gold'), green: v('--green'),
  };
}

export function palette(): Palette { return (cache ??= read()); }

export function onThemeChange(fn: () => void): () => void { listeners.add(fn); return () => listeners.delete(fn); }

function changed(): void {
  cache = null;
  const dark = isDark();
  const meta = document.querySelector<HTMLMetaElement>('#theme-color');
  if (meta) meta.content = dark ? '#15130f' : '#f6f2ea';
  for (const fn of listeners) fn();
}

export function isDark(): boolean {
  const t = document.documentElement.dataset.theme;
  if (t === 'dark') return true;
  if (t === 'light') return false;
  return matchMedia('(prefers-color-scheme: dark)').matches;
}

export function setTheme(t: 'light' | 'dark' | 'auto'): void {
  if (t === 'auto') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = t;
  try { if (t === 'auto') localStorage.removeItem('murmur-theme'); else localStorage.setItem('murmur-theme', t); } catch { /* private mode */ }
  changed();
}

export function toggleTheme(): void { setTheme(isDark() ? 'light' : 'dark'); }

matchMedia('(prefers-color-scheme: dark)').addEventListener('change', changed);

const rm = matchMedia('(prefers-reduced-motion: reduce)');
export function reducedMotion(): boolean { return rm.matches; }

/** rgba() from a hex or rgb() colour string. */
export function withAlpha(color: string, a: number): string {
  const c = color.trim();
  if (c.startsWith('#')) {
    const hex = c.length === 4 ? c.slice(1).split('').map((x) => x + x).join('') : c.slice(1, 7);
    const n = parseInt(hex, 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  }
  const m = c.match(/rgba?\(([^)]+)\)/);
  if (m) { const [r, g, b] = m[1].split(',').map((x) => parseFloat(x)); return `rgba(${r}, ${g}, ${b}, ${a})`; }
  return c;
}
