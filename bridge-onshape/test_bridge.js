// Onshape bridge test: node test_bridge.js   (fully offline: fake Onshape + fake FEA upload target on localhost; never run against real Onshape)
'use strict';
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const http = require('node:http');
const path = require('node:path');

const DID = 'd'.repeat(24), WID = 'a'.repeat(24), EID = 'e'.repeat(24);
const url = (k = 'w', e = EID) => `https://cad.onshape.com/documents/${DID}/${k}/${WID}/e/${e}`;
const ACCESS = 'AK_test_access', SECRET = 'SK_test_secret_value';
const STEP = 'ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n';

// ---- fake Onshape
const reqs = []; let polls = 0;
const feature = (name, v) => ({ btType: 'BTMFeature-134', featureType: 'assignVariable', name: 'Var ' + name, featureId: 'F_' + name, parameters: [{ btType: 'BTMParameterString-149', parameterId: 'name', value: name }, { btType: 'BTMParameterQuantity-147', parameterId: 'value', expression: v, value: 0, units: '' }] });
let filletFails = false;
const onshape = http.createServer((req, res) => {
  const chunks = []; req.on('data', (c) => chunks.push(c));
  req.on('end', () => {
    const body = Buffer.concat(chunks).toString(), u = req.url;
    reqs.push({ method: req.method, url: u, body, auth: req.headers.authorization });
    const json = (o, s = 200, h = {}) => { res.writeHead(s, { 'content-type': 'application/json', ...h }); res.end(JSON.stringify(o)); };
    if (req.headers.authorization !== 'Basic ' + Buffer.from(`${ACCESS}:${SECRET}`).toString('base64')) return json({ message: 'bad key' }, 401);
    if (u.includes('/e/' + 'c'.repeat(24))) return json({ message: 'no' }, 403);
    if (u.includes('/e/' + 'f'.repeat(24))) return json({ message: 'slow' }, 429, { 'retry-after': '7' });
    if (req.method === 'GET') {
      if (u.startsWith(`/api/v9/documents/${DID}`) && !u.includes('/elements')) return json({ name: 'Test Doc' });
      if (u.includes('/elements?')) return json([{ id: EID, name: 'Part Studio 1' }]);
      if (u.startsWith('/api/v9/parts/')) return json([{ name: 'Bracket' }]);
      if (u.includes('/massproperties')) return json({ bodies: { '-all-': { mass: [0.5, 0.4, 0.6], volume: [2e-5], hasMass: true } } });
      if (u.includes('/boundingboxes')) return json({ lowX: 0, lowY: 0, lowZ: 0, highX: 0.1, highY: 0.05, highZ: 0.01 });
      if (u.includes('/configuration')) return json({ configurationParameters: [{ btType: 'BTMConfigurationParameterQuantity-1826', parameterId: 'Len', parameterName: 'Length', rangeAndDefault: { units: 'meter', defaultValue: 0.02, minValue: 0.005, maxValue: 0.1 } }, { btType: 'BTMConfigurationParameterQuantity-1826', parameterId: 'Big', parameterName: 'Big', rangeAndDefault: { units: 'meter', defaultValue: 1 } }] });
      if (u.includes('/features')) return json({ features: [feature('width', '0.5 in'), feature('Length', '5 mm'), feature('calc', 'width * 2'), { btType: 'BTMFeature-134', featureType: 'fillet', name: 'Fillet 1', featureId: 'F_fillet', parameters: [] }],
        featureStates: { F_width: { featureStatus: 'OK' }, F_fillet: { featureStatus: filletFails || decodeURIComponent(u).includes('Len=0.09+meter') ? 'ERROR' : 'OK' } } });
      if (u.startsWith('/api/v9/translations/T1')) return json(++polls < 2 ? { id: 'T1', requestState: 'ACTIVE' } : { id: 'T1', requestState: 'DONE', resultExternalDataIds: ['X1'] });
      if (u.startsWith(`/api/v6/documents/d/${DID}/externaldata/X1`)) { res.end(STEP); return; }
    } else if (req.method === 'POST') {
      if (u.endsWith('/export/step') || u.endsWith('/translations')) return json({ id: 'T1', requestState: 'ACTIVE' });
      if (u.includes('/features/featureid/')) filletFails = /"1\.9685\d* in"/.test(body); // 50 mm: the variable is fine, the fillet after it is not
      if (u.includes('/features/featureid/')) return json({ featureState: { featureStatus: /"99 mm"|"3\.8976\d* in"/.test(body) ? 'ERROR' : /"0\.2755\d* in"/.test(body) ? 'INFO' : 'OK' } });
    }
    json({ message: 'not found ' + u }, 404);
  });
});

const { puts, hits, fea, clientOf } = require('../bridge/test_client.js');
const client = clientOf(__dirname);

(async () => {
  await Promise.all([new Promise((r) => onshape.listen(0, '127.0.0.1', r)), new Promise((r) => fea.listen(0, '127.0.0.1', r))]);
  const feaBase = `http://127.0.0.1:${fea.address().port}`;
  const env = { BRIDGE_TEST_FAST_POLL: '1', FEA_SERVER_URL: feaBase, ONSHAPE_BASE_URL: `http://127.0.0.1:${onshape.address().port}`, ONSHAPE_ACCESS_KEY: ACCESS, ONSHAPE_SECRET_KEY: SECRET, ONSHAPE_POLL_MS: '30', ONSHAPE_URL: url() };
  const c = client(env), all = [];
  const T = async (...a) => { const r = await c.tool(...a); all.push(r.text); return r; };
  let failed = false;
  try {
    // protocol
    const init = (await c.call('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'test', version: '0' } })).result;
    assert.equal(init.serverInfo.name, 'onshape-bridge'); assert.match(init.instructions, /create_upload/);
    c.notify('notifications/initialized');
    assert.deepEqual((await c.call('tools/list', {})).result.tools.map((t) => t.name).sort(), ['export_active_part', 'get_active_part', 'list_dimensions', 'set_dimension']);
    assert.ok((await c.call('ping', {})).result);
    assert.equal((await c.call('nope', {})).error.code, -32601);
    assert.equal((await c.call('tools/call', { name: 'nope', arguments: {} })).error.code, -32602);
    console.log('PASS initialize, tools/list, ping, errors');

    // regression: a non-object JSON line (null) used to crash the bridge; it must get an error reply and the bridge must stay up
    const raw = spawnSync('node', [path.join(__dirname, 'server.js')], { input: 'null\n5\n{"jsonrpc":"2.0","id":7,"method":"ping"}\n', encoding: 'utf8', timeout: 20000 });
    assert.equal(raw.status, 0, raw.stderr);
    assert.match(raw.stdout, /"code":-32600/); assert.match(raw.stdout, /"id":7,"result":\{\}/);
    console.log('PASS non-object JSON lines get Invalid Request and the bridge stays up');

    // get_active_part: metres to mm
    let r = await T('get_active_part', {});
    let j = r.json(); assert.ok(!r.isError, r.text);
    assert.equal(j.document, 'Test Doc'); assert.equal(j.element, 'Part Studio 1'); assert.deepEqual(j.parts, ['Bracket']);
    assert.deepEqual(j.bbox_mm.max, [100, 50, 10]); assert.equal(j.mass_kg, 0.5); assert.equal(j.volume_mm3, 20000);
    console.log(`PASS get_active_part (m to mm: bbox ${j.bbox_mm.max}, ${j.api_calls} API calls)`);

    // list_dimensions: configuration (metres in the API) and variables (inches)
    reqs.length = 0;
    j = (await T('list_dimensions', {})).json();
    const by = (k, n) => j.dimensions.find((d) => d.kind === k && d.name === n);
    assert.equal(by('configuration', 'Length').value, 20); assert.equal(by('configuration', 'Length').unit, 'mm'); assert.equal(by('configuration', 'Length').min, 5);
    assert.equal(by('variable', 'width').value, 12.7); assert.equal(by('variable', 'Length').shadowed_by_configuration, true);
    assert.equal(by('variable', 'calc').settable, false);
    assert.equal(reqs.length, 2, 'features + configuration, one request each');
    assert.ok(reqs.every((q) => q.auth.startsWith('Basic ')));
    console.log('PASS list_dimensions (20 mm from 0.02 m, 12.7 mm from 0.5 in, shadow flag, 2 requests)');

    // configuration value reaches the export, document untouched
    reqs.length = 0;
    r = await T('set_dimension', { name: 'Length', value: 30 }); j = r.json();
    assert.ok(!r.isError, r.text); assert.equal(j.kind, 'configuration'); assert.equal(j.old, 20); assert.equal(j.document_changed, false);
    assert.ok(!reqs.some((q) => q.method === 'POST'), 'configuration set must not write to Onshape');
    assert.equal((await T('set_dimension', { name: 'Length', value: 1000 })).isError, true);
    assert.equal((await T('set_dimension', { name: 'Length', value: 'x' })).isError, true);
    assert.equal((await T('set_dimension', { name: 'Nope', value: 5 })).isError, true);
    reqs.length = 0;
    r = await T('export_active_part', { put_url: `${feaBase}/u/ticket.abc` }); j = r.json();
    assert.ok(!r.isError, r.text);
    const exp = reqs.find((q) => q.method === 'POST'), sent = JSON.parse(exp.body);
    assert.ok(exp.url.endsWith('/translations'), exp.url); assert.deepEqual(sent, { formatName: 'STEP', storeInDocument: false, configuration: 'Len=0.03+meter' }); // export/step takes no configuration
    assert.equal(reqs.filter((q) => q.url.includes('/translations/')).length, 2, 'polled until DONE');
    assert.equal(puts.length, 1); assert.equal(puts[0].url, '/u/ticket.abc'); assert.equal(puts[0].body.toString(), STEP); assert.equal(j.step_bytes, STEP.length);
    console.log(`PASS set_dimension configuration, export used ${sent.configuration}, STEP uploaded (${j.step_bytes} bytes)`);
    j = (await T('list_dimensions', {})).json();
    assert.equal(j.dimensions.find((d) => d.kind === 'configuration').value, 30);

    // variable edit writes to the workspace
    reqs.length = 0;
    r = await T('set_dimension', { name: 'width', value: 20 }); j = r.json();
    assert.ok(!r.isError, r.text); assert.equal(j.kind, 'variable'); assert.equal(j.old, 12.7); assert.equal(j.document_changed, true);
    assert.match(j.note, /workspace/); assert.match(j.note, /history/);
    const post = reqs.find((q) => q.method === 'POST');
    assert.ok(post.url.endsWith(`/api/v9/partstudios/d/${DID}/w/${WID}/e/${EID}/features/featureid/F_width`), post.url);
    const pb = JSON.parse(post.body); assert.equal(pb.btType, 'BTFeatureDefinitionCall-1406'); assert.equal(pb.feature.featureId, 'F_width');
    const ex = pb.feature.parameters.find((p) => p.parameterId === 'value').expression;
    assert.match(ex, /^0\.78740157\d* in$/); assert.ok(Math.abs(parseFloat(ex) * 25.4 - 20) < 1e-9);
    assert.equal((await T('set_dimension', { name: 'calc', value: 3 })).isError, true);
    console.log(`PASS set_dimension variable: POST body expression "${ex}", result says workspace changed`);

    // a value the Part Studio cannot rebuild with: the old expression is written back
    reqs.length = 0;
    r = await T('set_dimension', { name: 'width', value: 99 });
    assert.equal(r.isError, true); assert.match(r.text, /status ERROR.*old value \(0\.5 in\) is set again/);
    const wrote = reqs.filter((q) => q.method === 'POST').map((q) => JSON.parse(q.body).feature.parameters.find((p) => p.parameterId === 'value').expression);
    assert.equal(wrote.length, 2); assert.equal(wrote[1], '0.5 in');
    console.log('PASS a failed rebuild writes the old value back');

    // the variable itself is fine, a later feature fails: found in featureStates, for a variable and for a configuration value
    reqs.length = 0;
    r = await T('set_dimension', { name: 'width', value: 50 });
    assert.equal(r.isError, true, r.text); assert.match(r.text, /could not rebuild Fillet 1 .*old value \(0\.5 in\) is set again/);
    assert.equal(reqs.filter((q) => q.method === 'POST').length, 2); assert.equal(filletFails, false);
    assert.ok(!(await T('set_dimension', { name: 'Length', value: 90 })).isError);
    r = await T('export_active_part', { put_url: `${feaBase}/u/ticket.bad` });
    assert.equal(r.isError, true, r.text); assert.match(r.text, /could not rebuild Fillet 1 .*Len = /); assert.ok(!puts.some((q) => q.url.endsWith('ticket.bad')));
    assert.ok(!(await T('set_dimension', { name: 'Length', value: 30 })).isError);
    console.log('PASS a later feature that fails is named, and no part is sent');

    // INFO is a note, not a failure: the new value stays (7 mm = 0.2755... in)
    reqs.length = 0;
    r = await T('set_dimension', { name: 'width', value: 7 });
    assert.ok(!r.isError, r.text); assert.equal(r.json().feature_status, 'INFO'); assert.equal(reqs.filter((q) => q.method === 'POST').length, 1);
    console.log('PASS an INFO rebuild keeps the value');

    // the keys never go over plain http to another machine
    const remote = client({ ...env, ONSHAPE_BASE_URL: 'http://192.168.1.20:8080' });
    r = await remote.tool('list_dimensions', {}); assert.equal(r.isError, true); assert.match(r.text, /must be https/); remote.close();
    console.log('PASS plain-http ONSHAPE_BASE_URL off this PC refused');

    // a version URL cannot be edited, but can be read
    r = await T('set_dimension', { name: 'width', value: 20, url: url('v') });
    assert.equal(r.isError, true); assert.match(r.text, /workspace/);
    assert.ok(!(await T('list_dimensions', { url: url('v') })).isError);
    console.log('PASS version URL: edit refused, read ok');

    // bad URLs
    for (const bad of ['not a url', `https://cad.onshape.com/documents/${DID}`, `https://cad.onshape.com/documents/${DID}/x/${WID}/e/${EID}`, `https://cad.onshape.com/documents/zz/w/${WID}/e/${EID}`]) {
      r = await T('list_dimensions', { url: bad }); assert.equal(r.isError, true, bad); assert.match(r.text, /URL/, bad);
    }
    const noUrl = client({ ...env, ONSHAPE_URL: '' });
    r = await noUrl.tool('list_dimensions', {}); assert.equal(r.isError, true); assert.match(r.text, /ONSHAPE_URL/); noUrl.close();
    console.log('PASS bad and missing URL give clear errors');

    // upload host guard: nothing is contacted
    reqs.length = 0; const before = puts.length;
    for (const bad of ['https://evil.example.org/u/x', 'http://evil.example.org/u/x', 'not a url']) {
      r = await T('export_active_part', { put_url: bad }); assert.equal(r.isError, true, bad); assert.match(r.text, /Refused|not a valid/, bad);
    }
    const other = client({ ...env, FEA_SERVER_URL: 'https://mcp.example.com' });
    r = await other.tool('export_active_part', { put_url: `${feaBase}/u/abc` });
    assert.match(r.text, /Refused/); other.close();
    const plain = client({ ...env, FEA_SERVER_URL: 'http://192.168.1.20:8081' });
    r = await plain.tool('export_active_part', { put_url: 'http://192.168.1.20:8081/u/abc' });
    assert.match(r.text, /Refused: uploads must use https/); plain.close();
    assert.equal(reqs.length, 0); assert.equal(puts.length, before); assert.equal(hits.other, 0);
    console.log('PASS disallowed upload hosts refused (other origin, non-loopback http); Onshape and FEA not contacted');

    // 401, 403, 429
    const bad401 = client({ ...env, ONSHAPE_SECRET_KEY: 'wrong' });
    r = await bad401.tool('list_dimensions', {}); assert.equal(r.isError, true); assert.match(r.text, /API keys \(401\)/); assert.ok(!r.text.includes('wrong')); bad401.close();
    const nokeys = client({ ...env, ONSHAPE_ACCESS_KEY: '', ONSHAPE_SECRET_KEY: '' });
    r = await nokeys.tool('list_dimensions', {}); assert.match(r.text, /ONSHAPE_ACCESS_KEY/); nokeys.close();
    r = await T('list_dimensions', { url: url('w', 'c'.repeat(24)) }); assert.equal(r.isError, true); assert.match(r.text, /403.*permission/s);
    r = await T('list_dimensions', { url: url('w', 'f'.repeat(24)) }); assert.equal(r.isError, true); assert.match(r.text, /429.*7 seconds/s);
    console.log('PASS 401, 403, 429 messages');

    // a value written with an exponent (1e+21) keeps its + inside the value, encoded, apart from the +unit separator
    assert.ok(!(await T('set_dimension', { name: 'Big', value: 1e24 })).isError);
    reqs.length = 0;
    r = await T('export_active_part', { put_url: `${feaBase}/u/ticket.big` }); assert.ok(!r.isError, r.text);
    const cfg = JSON.parse(reqs.find((q) => q.method === 'POST').body).configuration;
    assert.ok(cfg.split(';').includes('Big=1e%2B21+meter'), cfg);
    console.log(`PASS an exponent value is encoded in the configuration (${cfg})`);

    // keys never returned
    assert.ok(!all.some((t) => t.includes(SECRET) || t.includes(ACCESS)), 'API key leaked in a tool result');
    console.log('PASS API keys absent from all tool results');
  } catch (e) { failed = true; console.log('FAIL', e.stack); }
  finally { c.close(); onshape.close(); fea.close(); process.exit(failed ? 1 : 0); } // exit: a failed assert must not leave spawned bridges alive
})();
