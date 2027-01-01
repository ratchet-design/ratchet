// md.js must not let a caller-supplied base path break out of the img src attribute. Run: node test_md_escape.mjs
import assert from 'node:assert/strict';
import { md } from '../static/md.js';

// base containing a quote used to close src="" and add an onerror attribute
const evil = md('![s](pics/a.png)', '/parts/a"onerror="alert(1)/files/');
assert.doesNotMatch(evil, /onerror="alert/, evil);
assert.match(evil, /src="\/parts\/a&quot;onerror=&quot;alert\(1\)\/files\/pics\/a\.png"/);

// a normal base path renders unchanged
assert.match(md('![s](pics/a.png)', '/parts/p%201/files/'), /<img class="repimg" alt="s" src="\/parts\/p%201\/files\/pics\/a\.png">/);

// raw HTML, javascript: links and event attributes stay escaped text
assert.equal(md('<img src=x onerror=alert(1)>'), '<p>&lt;img src=x onerror=alert(1)&gt;</p>');
assert.equal(md('[click](javascript:alert(1))'), '<p>[click](javascript:alert(1))</p>');
assert.doesNotMatch(md('# <b>h</b>'), /<b>/);

console.log('PASS test_md_escape.mjs');
