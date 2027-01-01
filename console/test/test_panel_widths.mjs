// The part keeps its place beside panels that were made wide in a larger window. Run: node test_panel_widths.mjs
import assert from 'node:assert/strict';
globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.addEventListener ??= () => {}; globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {} }); globalThis.location ??= new URL('http://x/?part=a');
const { fit } = await import('../static/studio/ui/panes.js');
const plain = { L: 320, R: 216 }, least = { L: 300, R: 200 }, both = { L: true, R: true }, wide = { L: 560, R: 560 };

assert.deepEqual(fit({}, plain, both, least, 1280), {}, 'no width of its own: the style sheet decides');
assert.deepEqual(fit(wide, plain, both, least, 2560), wide, 'room for all: the kept widths');
const a = fit(wide, plain, both, least, 1280); assert.ok(1280 - a.L - a.R >= 520, `the part keeps 520 px, not ${1280 - a.L - a.R}`);
assert.deepEqual(fit(wide, plain, { L: true, R: false }, least, 1280), { L: 560, R: 200 }, 'a shut panel takes only its rail');
const t = fit({ L: 560 }, { L: 320, R: 440 }, both, { L: 300, R: 360 }, 1280); assert.equal(t.L, 320, 'the terminal at its normal width counts too');
assert.deepEqual(fit(wide, plain, both, least, 700), { L: 300, R: 200 }, 'never below the least width');
console.log('ok');
