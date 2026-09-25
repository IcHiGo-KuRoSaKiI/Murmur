export function fmtLoss(x: number | undefined | null): string {
  return x == null || !Number.isFinite(x) ? '—' : x.toFixed(2);
}

export function fmtCount(n: number): string {
  if (!Number.isFinite(n)) return '—';
  if (n >= 1e9) return (n / 1e9).toFixed(1) + 'B';
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + 'M';
  if (n >= 1e4) return (n / 1e3).toFixed(0) + 'k';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'k';
  return String(Math.round(n));
}

export function fmtInt(n: number): string { return Math.round(n).toLocaleString('en-US'); }

export function fmtRate(x: number): string {
  if (!Number.isFinite(x) || x <= 0) return '—';
  return x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2);
}

export function fmtLr(lr: number): string {
  if (lr >= 0.01) return lr.toFixed(3).replace(/0+$/, '').replace(/\.$/, '');
  if (lr >= 0.001) return lr.toFixed(4).replace(/0+$/, '');
  return lr.toExponential(1).replace('e-', 'e-');
}

export function fmtPct(p: number): string {
  if (p >= 0.1) return (p * 100).toFixed(0) + '%';
  if (p >= 0.01) return (p * 100).toFixed(1) + '%';
  return (p * 100).toFixed(2) + '%';
}

/** A visible stand-in for whitespace characters. */
export function glyph(ch: string): string {
  if (ch === ' ') return '␣';
  if (ch === '\n') return '⏎';
  if (ch === '\t') return '⇥';
  if (ch === '\r') return '␍';
  if (ch === ' ') return '⍽';
  return ch;
}

export type CharKind = 'vowel' | 'consonant' | 'upper' | 'digit' | 'punct' | 'space';

export function charKind(ch: string): CharKind {
  if (/\s/.test(ch)) return 'space';
  if (/[0-9]/.test(ch)) return 'digit';
  if (/[A-Z]/.test(ch)) return 'upper';
  if (/[aeiou]/.test(ch)) return 'vowel';
  if (/[a-z]/.test(ch)) return 'consonant';
  return 'punct';
}

export const KIND_LABEL: Record<CharKind, string> = {
  vowel: 'vowels', consonant: 'consonants', upper: 'capitals', digit: 'digits', punct: 'punctuation', space: 'spaces & newlines',
};

export function clamp(x: number, lo: number, hi: number): number { return Math.min(hi, Math.max(lo, x)); }
