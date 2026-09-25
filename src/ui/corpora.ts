export interface CorpusMeta {
  id: string;
  title: string;
  source: string;
  license: string;
  chars: number;
  vocab: number;
  file: string;
}

const cache = new Map<string, Promise<string>>();

export async function loadIndex(): Promise<CorpusMeta[]> {
  const res = await fetch('/corpora/index.json');
  if (!res.ok) throw new Error(`Could not load the text list (${res.status})`);
  return (await res.json()) as CorpusMeta[];
}

export function loadText(meta: CorpusMeta): Promise<string> {
  let p = cache.get(meta.id);
  if (!p) {
    p = fetch(`/corpora/${meta.file}`).then((r) => {
      if (!r.ok) throw new Error(`Could not load “${meta.title}” (${r.status})`);
      return r.text();
    });
    cache.set(meta.id, p);
  }
  return p;
}

/** Short blurbs for the built-in texts. */
export const BLURB: Record<string, string> = {
  sonnets: 'Short lines, strict rhythm, old spelling. Learns fast; the line breaks are the first thing it gets.',
  alice: 'Dialogue, capital letters, a lot of “said the”. A good default.',
  'pride-prejudice': 'Long sentences and long words. Slower to look like English, but it gets the manners.',
  grimms: 'Once upon a time, over and over. The most repetitive one, so words appear early.',
  code: 'Braces, indentation, def and return. Watch it learn to close what it opened.',
};
