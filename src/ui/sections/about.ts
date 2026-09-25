/** 6. What's real, save/load, credits. */
import { COPY } from '../copy';
import { h } from '../dom';
import { fmtInt } from '../format';
import type { Store } from '../store';

export function aboutSection(store: Store): HTMLElement {
  const exportBtn = h('button', { class: 'btn', type: 'button', disabled: true }, 'Save weights');
  const importInput = h('input', { type: 'file', accept: '.murmur,.bin,application/octet-stream', class: 'sr-only', id: 'import-file' });
  const importBtn = h('button', { class: 'btn', type: 'button' }, 'Load weights');
  const ioHint = h('span', { class: 'hint' }, 'Weights are saved as fp16 — a few hundred KB.');

  exportBtn.addEventListener('click', async () => {
    const m = store.state.model; if (!m) return;
    exportBtn.disabled = true;
    try {
      const data = await store.state.engine.exportModel();
      const blob = new Blob([data], { type: 'application/octet-stream' });
      const a = h('a', { href: URL.createObjectURL(blob), download: `murmur-${store.state.chosen?.id ?? 'model'}-step${store.state.latest?.step ?? 0}.murmur` });
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      store.toast(`Saved ${fmtInt(data.byteLength / 1024)} KB.`);
    } catch (e) { store.toast((e as Error).message, true); }
    finally { exportBtn.disabled = !store.state.model; }
  });
  importBtn.addEventListener('click', () => importInput.click());
  importInput.addEventListener('change', async () => {
    const f = importInput.files?.[0]; if (!f) return;
    try {
      if (store.state.running) store.setRunning(false);
      const data = await f.arrayBuffer();
      store.state.building = true; store.emit('building', true);
      const m = await store.state.engine.importModel(data);
      if (!store.state.chosen) store.chooseText({ id: 'loaded', title: f.name, text: '' });
      store.toast(`Loaded ${f.name}: ${fmtInt(m.params)} weights. Training text is not stored in the file, so pick the same text to continue training.`);
    } catch (e) { store.state.building = false; store.emit('building', false); store.toast((e as Error).message, true); }
    finally { importInput.value = ''; }
  });
  store.on('ready', () => { exportBtn.disabled = false; });

  const texts = h('ul');
  const renderTexts = () => {
    texts.replaceChildren(...store.state.corpora.map((c) => h('li', null, h('b', null, c.title), ` — ${c.license}.`)));
  };
  store.on('corpora', renderTexts);
  renderTexts();

  const tagClass = { real: 't-real', simplified: 't-simple', tiny: 't-tiny' } as const;
  return h('section', { class: 'section', id: 'about' },
    h('div', { class: 'section__label' }, '06 · What’s real'),
    h('h2', null, 'Real, simplified, tiny.'),
    h('p', { class: 'lede' }, 'I would rather you know exactly what you are looking at.'),
    h('div', { class: 'split' },
      h('div', { class: 'prose' },
        h('h3', null, 'Save and load'),
        h('p', null, 'Save the weights to a file and load them back later. Loading gives you the trained model for talking and looking inside; to keep training, pick the same text first.'),
        h('div', { class: 'io-row' }, exportBtn, importBtn, importInput),
        h('p', { style: { marginTop: '8px' } }, ioHint),
        h('h3', null, 'Credits'),
        h('div', { class: 'credits' },
          h('p', null, COPY.credits.engine),
          h('p', null, COPY.credits.fonts),
          h('p', null, COPY.credits.author),
          h('p', null, 'Texts:'), texts)),
      h('div', null,
        h('div', { class: 'real' }, ...COPY.real.map((r) => h('div', null, h('b', { class: tagClass[r.tag as keyof typeof tagClass] }, r.tag), h('div', null, h('strong', null, r.title + '. '), r.body)))),
        h('div', { class: 'note note--quiet' }, 'Everything runs in your browser. No text you paste leaves your device. Nothing is sent anywhere.')),
    ),
  );
}
