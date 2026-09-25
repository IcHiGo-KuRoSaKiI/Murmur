import { h } from '../dom';

export interface SliderOpts {
  label: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  /** Logarithmic mapping (for learning rate). */
  log?: boolean;
  format: (v: number) => string;
  onInput: (v: number) => void;
  onChange?: (v: number) => void;
  /** Three tick labels under the track. */
  scale?: [string, string, string];
  /** Colour the track green→gold→red. */
  hot?: boolean;
  id?: string;
}

export interface Slider { el: HTMLElement; input: HTMLInputElement; set(v: number): void; get(): number }

const LOG_STEPS = 1000;

export function slider(o: SliderOpts): Slider {
  const out = h('output');
  const input = h('input', {
    type: 'range', id: o.id, class: o.hot ? 'range--hot' : undefined,
    min: o.log ? 0 : o.min, max: o.log ? LOG_STEPS : o.max, step: o.log ? 1 : (o.step ?? 1),
  });
  const toValue = (t: number) => (o.log ? o.min * Math.pow(o.max / o.min, t / LOG_STEPS) : t);
  const toPos = (v: number) => (o.log ? (Math.log(v / o.min) / Math.log(o.max / o.min)) * LOG_STEPS : v);
  const paint = () => {
    const t = Number(input.value);
    const pct = ((t - Number(input.min)) / (Number(input.max) - Number(input.min))) * 100;
    input.style.setProperty('--fill', pct.toFixed(1) + '%');
    const v = toValue(t);
    out.textContent = o.format(v);
    input.setAttribute('aria-valuetext', o.format(v));
  };
  input.value = String(toPos(o.value));
  paint();
  input.addEventListener('input', () => { paint(); o.onInput(toValue(Number(input.value))); });
  input.addEventListener('change', () => o.onChange?.(toValue(Number(input.value))));
  const label = h('label', { for: o.id }, o.label, out);
  const el = h('div', { class: 'field' }, label, input, o.scale ? h('div', { class: 'range-scale' }, ...o.scale.map((t) => h('span', null, t))) : null);
  return {
    el, input,
    set(v) { input.value = String(toPos(v)); paint(); },
    get() { return toValue(Number(input.value)); },
  };
}
