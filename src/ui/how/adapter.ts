/** Turns the engine's ForwardTrace / LearnTrace (src/engine/types.ts) into the chapter's flat view models. */
import type { ForwardTrace, LearnTrace, Rows } from '../../engine/types';
import type { ForwardView, LearnView, WeightSlice } from './types';

/** Rows (one Float32Array per position) → one flat row-major array. */
function flat(rows: Rows): Float32Array {
  if (!rows.length) return new Float32Array(0);
  const n = rows[0].length;
  const out = new Float32Array(rows.length * n);
  rows.forEach((r, i) => out.set(r, i * n));
  return out;
}

export function toForwardView(t: ForwardTrace, vocab: string[]): ForwardView {
  const C = t.config.dModel, nHead = t.config.nHead;
  return {
    source: 'model',
    tokens: t.tokens.slice(), ids: t.ids.slice(), vocab,
    C, nHead, hd: C / nHead, nLayer: t.layers.length,
    tokEmb: flat(t.tokEmb), posEmb: flat(t.posEmb), x0: flat(t.x0),
    layers: t.layers.map((L) => ({
      ln1: flat(L.ln1),
      heads: L.heads.map((H) => ({ q: flat(H.q), k: flat(H.k), v: flat(H.v), scores: flat(H.scores), attn: flat(H.attn), out: flat(H.out), ablated: H.ablated })),
      attnProj: flat(L.attnProj), resid1: flat(L.resid1), ln2: flat(L.ln2),
      mlpPre: flat(L.mlpPre), mlpAct: flat(L.mlpAct), mlpOut: flat(L.mlpOut), resid2: flat(L.resid2),
    })),
    lnf: flat(t.lnf),
    probsLast: t.probs, top: t.top,
    nextChar: t.tokens.slice(1), pNext: t.nextProb.slice(), loss: t.loss,
  };
}

export function toLearnView(t: LearnTrace): LearnView {
  const slices: WeightSlice[] = t.slices.map((s) => ({ ...s }));
  const slice = slices.find((s) => /MLP W1/.test(s.name)) ?? slices[0] ?? {
    name: 'no slice', rows: 0, cols: 0, before: new Float32Array(0), grad: new Float32Array(0), after: new Float32Array(0),
  };
  return {
    source: 'model', tokens: t.tokens.slice(), nextChar: t.tokens.slice(1), lr: t.lr,
    lossBefore: t.lossBefore.slice(), lossAfter: t.lossAfter.slice(), meanBefore: t.meanBefore, meanAfter: t.meanAfter,
    groups: t.groups.map((g) => ({ ...g })), layerNorms: t.layerNorms.slice(),
    embeddingNorm: t.embeddingNorm, finalNorm: t.finalNorm, totalNorm: t.totalNorm, slices, slice,
  };
}
