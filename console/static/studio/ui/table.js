// Tables on a card: rows of numbers under their own headings, such as a stress-strain curve or the strength of a shaking at each frequency.
import { S, act, emit } from '../store.js';
import { base, ctx } from '../setup.js';
import { into, out, unit, typed, say } from '../units.js';
import * as M from '../model.js';
import { $, esc, icon } from './dom.js';

const CURVE = 'material.plastic_curve', rowOf = (key) => M.details(base(), S.sel, ctx())?.groups.flatMap((g) => g.rows).find((r) => r.key === key && r.type === 'table');
const idOf = (key) => `c-${key.replace(/\W/g, '-')}`, least = (r) => r.min ?? 2, few = (r) => r.value.length <= least(r), fewer = (r) => `The table needs at least ${least(r) === 1 ? 'one row' : `${least(r)} rows`}.`;
const cells = (r, i) => r.cols.map((_, j) => $(`#${idOf(r.key)}-${i}-${j}`)).filter(Boolean);
function drop(r, i) {   // a row goes with what was typed in it; the rows below move up into its fields
  for (let k = i; k < r.value.length; k++) for (const x of cells(r, k)) { x._wrong = ''; x._kept = false; x.value = x.defaultValue; }
  act.field(r.key, 'raw', r.value.filter((_, k) => k !== i));
}
Object.assign(act, {
  tabSet(key, i, j, value) {
    const r = rowOf(key), { v: n, why } = typed(value); if (!r) return;
    if (n == null) {   // an emptied field stays empty and holds Apply back; a row with nothing left in it is gone
      const L = cells(r, +i); if (L.every((x) => !x.value.trim()) && !few(r)) return drop(r, +i);
      const x = $(`#${idOf(key)}-${i}-${j}`), t = L.every((y) => !y.value.trim()) ? `Type a number. ${fewer(r)}` : 'Type a number, or empty the whole row to take it out.'; if (x) x._wrong = t; S.problems = [t]; return emit();
    }
    if (why) { S.problems = [why]; return emit(); }
    const L = r.value.map((x) => [...x]); L[+i][+j] = +into(n, r.cols[+j][1]).toPrecision(9); act.field(key, 'raw', L);
  },
  tabAdd(key) { const r = rowOf(key); if (!r) return; const L = r.value.map((x) => [...x]), [a, b] = [L.at(-2), L.at(-1)]; L.push(r.more ? r.more(L) : r.cols.length === 3 ? [...b] : !b ? [0, 0] : key === CURVE ? [+(b[0] * 1.1).toPrecision(4), +(b[1] + 0.02).toPrecision(4)] : [a && b[0] > a[0] ? +(2 * b[0] - a[0]).toPrecision(6) : +(2 * b[0] || 1).toPrecision(6), b[1]]); act.field(key, 'raw', L); },
  tabDel(key, i) { const r = rowOf(key); if (r && !few(r)) drop(r, +i); },
});

// What is wrong with a stress-strain curve, said at the row it is about: [the field, the sentence, whether a check refuses it]
function curve(q) {
  for (let i = 0; i < q.length; i++) {
    const [s, e] = q[i], b = q[i - 1];
    if (!b && e !== 0) return [[0, 1], 'Row 1 is where it starts to yield, so 0 % stays there.', true];
    if (b && e <= b[1]) return [[i, 1], `Row ${i + 1}: what stays has to be more than in row ${i}.`, true];
    if (b && s < b[0]) return [[i, 0], `Row ${i + 1} falls to ${say(s, 'stress')} after ${say(b[0], 'stress')}. The stress may stay level or rise.`, true];
  }
  const y = M.yieldOf(base().material); return q.length && y > 0 && Math.abs(q[0][0] - y) > 1e-3 * y ? [[0, 0], `The curve starts at ${say(q[0][0], 'stress')}, but the material yields at ${say(y, 'stress')}. Row 1 is normally the yield stress.`] : null;
}
export function table(r, label, fmt, word) {
  const C = r.cols.map(([t, kind]) => [t || unit(kind)[0], kind]), no = r.key === CURVE ? curve(r.value) : null, last = few(r);
  return `<span class="tab c${C.length}">${C.map(([t], j) => `<i>${esc(r.cols[j][2] != null ? [r.cols[j][2], t].filter(Boolean).join(', ') : word(r.cols[j][1]) + t)}</i>`).join('')}<b></b>${r.value.map((q, i) => C.map(([t, kind], j) => `<input class="mono" id="${idOf(r.key)}-${i}-${j}" value="${esc(fmt(out(q[j] ?? 0, kind)).replace(/,/g, ''))}" inputmode="decimal" data-change="tabSet:${esc(r.key)}:${i}:${j}" aria-label="${esc(label)}, row ${i + 1}, ${esc(t)}" ${no && no[0][0] === i && no[0][1] === j ? `data-off="${no[2] ? 'no' : 'odd'}" aria-describedby="${idOf(r.key)}-says"` : ''} autocomplete="off">`).join('') + `<button type="button" class="ib sm" data-do="tabDel:${esc(r.key)}:${i}" title="${last ? fewer(r) : 'Take this row out'}" aria-label="Take row ${i + 1} out" ${last ? 'disabled' : ''}>${icon('close')}</button>`).join('')}${no ? `<p id="${idOf(r.key)}-says" class="${no[2] ? 'no' : 'mut'}" role="${no[2] ? 'alert' : 'status'}">${esc(no[1])}</p>` : ''}${r.max && r.value.length >= r.max ? '' : `<button type="button" class="tx add" data-do="tabAdd:${esc(r.key)}">Add a row</button>`}</span>`;
}
