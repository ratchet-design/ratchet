// What the page says while a file is still being read: the time so far from 10 s on, and that a file with several solids is being looked at. node app/console/test/test_wait_words.mjs
import { readFileSync } from 'node:fs';
const src = readFileSync(new URL('../static/studio/store.js', import.meta.url), 'utf8'), line = (n) => src.match(new RegExp(`^(?:export )?const ${n} = .*$`, 'm'))[0].replace('export ', ''), bad = [];
const page = new Function('S', 'isFrame', 'userWhy', `${line('soFar')}\n${line('seekingTouch')}\n${line('noPicture')}\nreturn { seekingTouch, noPicture };`), ago = (s) => new Date(Date.now() - 1000 * s).toISOString();
const say = (M, b) => { const p = page({ M, b }, () => false, (x) => x); return [p.noPicture(), p.seekingTouch()]; }, is = (name, got, want) => { if (JSON.stringify(got) !== JSON.stringify(want)) bad.push(`${name}: ${JSON.stringify(got)}`); }, run = (s) => ({ state: 'running', at: ago(s) });
is('just begun', say(null, { step_export: run(3) }), ['Drawing the shape.', '']); is('after 40 s', say(null, { step_export: run(40) }), ['Drawing the shape. 40 s so far.', '']); is('after 130 s', say(null, { step_export: run(130) }), ['Drawing the shape. 2 min so far.', '']);
is('two solids', say({}, { step_export: run(5), props: { solids: 2 } }), ['', 'This file has 2 solids. Looking for where they touch.']); is('one solid', say({}, { step_export: run(5), props: { solids: 1 } }), ['', '']);
is('the answer is there', say({}, { step_export: run(5), props: { solids: 2 }, solids: { open: true } }), ['', '']); is('done', say({}, { step_export: { state: 'done' }, props: { solids: 2 } }), ['', '']);
console.log(bad.length ? `FAIL: ${bad.join('; ')}` : 'ok: 7 waits'); process.exit(bad.length ? 1 : 0);
