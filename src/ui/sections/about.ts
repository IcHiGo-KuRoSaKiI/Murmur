/** 6. What's real, save/load, local data, credits. */
import { COPY } from '../copy';
import { h } from '../dom';
import { fmtInt } from '../format';
import { textBytes } from '../session-store';
import type { Store } from '../store';

function kilobytes(bytes: number): string { return `${fmtInt(bytes / 1024)} KB`; }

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

  const dataSummary = h('p', { class: 'data-summary', 'aria-live': 'polite' }, 'Checking this device…');
  const rememberInput = h('input', { type: 'checkbox', id: 'remember-model', checked: store.state.rememberModel });
  const rememberRow = h('label', { class: 'data-toggle', for: 'remember-model' }, rememberInput, h('span', null, 'Remember my model on this device'));
  const storageUnavailable = h('p', { class: 'hint', hidden: true }, 'This browser is not offering local storage, so I am not saving a model.');
  const clearBtn = h('button', { class: 'btn btn--danger', type: 'button' }, 'Clear all data');
  let clearArmed = false;
  let clearTimer: ReturnType<typeof setTimeout> | undefined;

  const renderData = () => {
    rememberInput.checked = store.state.rememberModel;
    rememberInput.disabled = store.state.sessionChecked && !store.state.sessionAvailable;
    rememberRow.hidden = rememberInput.disabled;
    storageUnavailable.hidden = !rememberInput.disabled;
    clearBtn.disabled = false;
    clearArmed = false;
    clearBtn.textContent = 'Clear all data';
    const parts: string[] = [];
    const saved = store.state.savedSession;
    if (saved) {
      parts.push(`your model (${kilobytes(saved.model.byteLength)})`);
      if (saved.customText != null) parts.push(`your pasted text (${kilobytes(textBytes(saved.customText))})`);
    }
    if (store.hasThemeChoice()) parts.push('your theme choice');
    if (!store.state.sessionChecked) dataSummary.textContent = 'Checking this device…';
    else if (store.state.dataCleared) dataSummary.textContent = 'Done. Murmur has nothing stored on this device.';
    else dataSummary.textContent = parts.length ? `Murmur has ${parts.join(', ')} stored on this device.` : 'Murmur has nothing stored on this device.';
  };
  store.on('storage', renderData);
  rememberInput.addEventListener('change', () => { void store.setRememberModel(rememberInput.checked); });
  clearBtn.addEventListener('click', async () => {
    if (!clearArmed) {
      clearArmed = true;
      clearBtn.textContent = 'Clear everything?';
      clearTimeout(clearTimer);
      clearTimer = setTimeout(() => { clearArmed = false; clearBtn.textContent = 'Clear all data'; }, 5000);
      return;
    }
    clearBtn.disabled = true;
    clearBtn.textContent = 'Clearing…';
    await store.clearAllDeviceData();
  });
  renderData();

  const texts = h('ul');
  const renderTexts = () => {
    texts.replaceChildren(...store.state.corpora.map((c) => h('li', null, h('b', null, c.title), ` — ${c.license}.`)));
  };
  store.on('corpora', renderTexts);
  renderTexts();

  const tagClass = { real: 't-real', simplified: 't-simple', tiny: 't-tiny' } as const;
  return h('section', { class: 'section', id: 'about' },
    h('div', { class: 'section__label' }, '07 · What’s real'),
    h('h2', null, 'Real, simplified, tiny.'),
    h('p', { class: 'lede' }, 'I would rather you know exactly what you are looking at.'),
    h('div', { class: 'split' },
      h('div', { class: 'prose' },
        h('h3', null, 'Save and load'),
        h('p', null, 'Save the weights to a file and load them back later. Loading gives you the trained model for talking and looking inside; to keep training, pick the same text first.'),
        h('div', { class: 'io-row' }, exportBtn, importBtn, importInput),
        h('p', { style: { marginTop: '8px' } }, ioHint),
        h('h3', { id: 'your-data' }, 'Your data'),
        dataSummary,
        rememberRow,
        storageUnavailable,
        h('p', { class: 'data-plain' }, 'Nothing is ever uploaded. Saved data expires after 24 hours.'),
        h('div', { class: 'data-actions' }, clearBtn),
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
