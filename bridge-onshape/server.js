#!/usr/bin/env node
// Onshape bridge: a local MCP server (stdio, Node 18+ built-ins only) that sends an Onshape Part Studio as STEP to the
// local Ratchet MCP server and lets an AI client change its dimensions. Same four tools as the SOLIDWORKS bridge (../bridge).
// ponytail: Part Studios in a workspace/version URL only, no assemblies; HTTP Basic API-key auth (docs rate it lowest
// security, fine for keys on the user's own PC), upgrade to the HMAC signature if that matters; reads one-shot, no caching across tool calls.
//
// ENDPOINTS (base ONSHAPE_BASE_URL, default https://cad.onshape.com). V = path and fields confirmed in the page named, U = not confirmed there:
// ../tests/test_onshape.py checks each U on a real document. [spec] is Onshape's own OpenAPI file, https://cad.onshape.com/api/openapi (read 2026-12-21, v17);
// [docs] is https://onshape-public.github.io/docs/
//  Auth   Authorization: Basic base64(access:secret)                                         V [docs]auth/apikeys/
//  Limits annual call cap per plan, 402 when spent, 429 + Retry-After when rate limited        V [docs]auth/limits/ , api-adv/errors/
//  GET  /api/v9/partstudios/d/{d}/{w|v}/{id}/e/{e}/features                                    V [docs]api-adv/featureaccess/, [spec] BTFeatureListResponse-2457: features, featureStates {featureId: {featureStatus}}; takes ?configuration=
//  POST /api/v9/partstudios/d/{d}/w/{w}/e/{e}/features/featureid/{fid}                         V same page; body {btType:"BTFeatureDefinitionCall-1406", feature:{...}}, reply featureState.featureStatus OK|INFO|WARNING|ERROR|UNKNOWN
//  Variable = feature featureType "assignVariable", parameters "name" (string .value) and "value" (quantity .expression)
//                                                                                              U: the parameter types are in [spec] (BTMParameterString-149, BTMParameterQuantity-147), this feature's type and parameter names are not
//  GET  /api/v9/elements/d/{d}/{wvm}/{id}/e/{e}/configuration                                  V [spec] BTMConfigurationParameterQuantity-1826: parameterId, parameterName, rangeAndDefault (BTQuantityRange-181: units, defaultValue, minValue, maxValue)
//                                                                                              U: the words in units ("meter", "millimeter", ...) and that the numbers are in that unit
//  POST /api/v9/partstudios/d/{d}/{w|v}/{id}/e/{e}/export/step   body {storeInDocument:false}   V [docs]api-adv/translation/, [spec] BTBStepExportParams; it takes no configuration
//  POST /api/v9/partstudios/d/{d}/{w|v}/{id}/e/{e}/translations  body {formatName:"STEP", storeInDocument:false, configuration}   V same page, [spec] BTTranslateFormatParams; used when configuration values are set
//  configuration = <parameterId>=<value>;...   URL-encoded                                      V [docs]api-adv/configs/ for a list option; U for a quantity: <number>+<unit>
//  GET  /api/v9/translations/{id}   requestState ACTIVE|DONE|FAILED, resultExternalDataIds     V [spec] BTTranslationRequestInfo, also the reply of both export calls
//  GET  /api/v6/documents/d/{d}/externaldata/{fid}   download                                  V [docs]api-adv/translation/
//  GET  /api/v9/partstudios/d/{d}/{wvm}/{id}/e/{e}/massproperties   bodies["-all-"].mass[0], .volume[0]   V [docs]api-adv/partstudios/, [spec] BTMassPropertiesInfo; U: the units (kg, m^3 assumed)
//  GET  /api/v9/partstudios/d/{d}/{wvm}/{id}/e/{e}/boundingboxes   lowX..highZ                  V [spec] BTBoundingBoxInfo; U: the unit (metres assumed)
//  GET  /api/v9/parts/d/{d}/{wvm}/{id}/e/{e}  [].name   GET /api/v9/documents/{d}  .name   GET /api/v9/documents/d/{d}/{wvm}/{id}/elements?elementId={e}  [].name
//                                                                                              V [spec] BTPartMetadataInfo, BTDocumentInfo, BTDocumentElementInfo
'use strict';
const readline = require('node:readline');

const FEA = process.env.FEA_SERVER_URL || 'http://127.0.0.1:8081';
const BASE = (process.env.ONSHAPE_BASE_URL || 'https://cad.onshape.com').replace(/\/+$/, '');
const LOOPBACK = ['127.0.0.1', 'localhost', '[::1]', '::1'];
const baseBad = (() => { // the API keys go to BASE: never over plain http to another machine
  try { const u = new URL(BASE); return u.protocol === 'https:' || (u.protocol === 'http:' && LOOPBACK.includes(u.hostname)) ? null : `ONSHAPE_BASE_URL must be https (http only on this PC), not ${u.protocol}//${u.host}.`; } catch { return 'ONSHAPE_BASE_URL is not a valid URL.'; }
})();
const FAST_POLL = process.env.BRIDGE_TEST_FAST_POLL === '1'; // tests only
const POLL_MS = (FAST_POLL && Number(process.env.ONSHAPE_POLL_MS)) || 2000; // never faster than 2 s outside tests
const EXPORT_TIMEOUT_MS = (Number(process.env.ONSHAPE_EXPORT_TIMEOUT_S) || 180) * 1000;
const MAX_UPLOAD = 50 * 1024 * 1024;
const log = (...a) => process.stderr.write(a.join(' ') + '\n'); // stdout is the protocol: never log there; never log keys

const INSTRUCTIONS = `Local bridge to an Onshape Part Studio of the user's own Onshape account (their API keys stay on this PC).
Onshape has no "open part": the Part Studio comes from the user's ONSHAPE_URL setting or the optional url argument (https://cad.onshape.com/documents/<id>/w/<id>/e/<id>, workspace URL to edit).
Pairing with the local Ratchet server: call Ratchet's create_upload, pass its put_url to export_active_part (the part is exported as STEP and uploaded to Ratchet on this PC), then call Ratchet's inspect_part and continue as usual.
To iterate on the design: set_dimension (mm, degrees for angles), then export_active_part with a fresh create_upload, and re-run the analysis.
Use list_dimensions first to get exact names. Configuration parameters are held in memory and only used for the export (the document does not change). Variables are edited IN the Onshape workspace (Onshape has no unsaved state; the document history can restore the old value): tell the user when you change one.
get_active_part shows what the URL points at.`;

const URL_PROP = { url: { type: 'string', description: 'Onshape Part Studio URL (workspace: .../documents/<did>/w/<wid>/e/<eid>). Optional when ONSHAPE_URL is set.' } };
const TOOLS = [
  {
    name: 'export_active_part',
    description: "Export the Onshape Part Studio as STEP (asynchronous Onshape translation, takes some seconds) and upload it to the FEA server. Pass the put_url returned by the FEA server's create_upload (one-time link). Uses the configuration values set earlier with set_dimension. The document is not changed. Afterwards call the FEA server's inspect_part. Only the configured FEA server is accepted as upload target.",
    inputSchema: { type: 'object', properties: { put_url: { type: 'string', description: "put_url from the FEA server's create_upload" }, ...URL_PROP }, required: ['put_url'] },
  },
  {
    name: 'list_dimensions',
    description: 'List the dimensions of the Part Studio: name (exactly what set_dimension accepts), value in mm (degrees for angles), kind (configuration parameter or variable) and where it comes from. A name that exists as both is listed for both; set_dimension uses the configuration parameter.',
    inputSchema: { type: 'object', properties: URL_PROP },
  },
  {
    name: 'set_dimension',
    description: "Change one dimension; value in mm (degrees for angles). A configuration parameter is kept in this bridge's memory and applied to the next export only (the document does not change). A Part Studio variable is EDITED IN THE ONSHAPE WORKSPACE (Onshape has no unsaved state): tell the user, the document history can restore the old value. To re-analyse call export_active_part again with a new create_upload.",
    inputSchema: { type: 'object', properties: { name: { type: 'string', description: 'name from list_dimensions' }, value: { type: 'number', description: 'new value, mm (degrees for angles)' }, ...URL_PROP }, required: ['name', 'value'] },
  },
  {
    name: 'get_active_part',
    description: 'Document and element name, part names, bounding box (mm, approximate) and mass (kg) of the Onshape Part Studio, where the API gives them.',
    inputSchema: { type: 'object', properties: URL_PROP },
  },
];

class Msg extends Error {} // an expected, user-readable failure
const text = (s, isError = false) => ({ content: [{ type: 'text', text: typeof s === 'string' ? s : JSON.stringify(s, null, 1) }], isError });

// ---- Onshape REST
let calls = 0; // API calls of the current tool call; free plans have a yearly call cap
const FATAL = new Set([0, 401, 402, 403, 429]);
async function api(method, p, body, raw) {
  const ak = process.env.ONSHAPE_ACCESS_KEY, sk = process.env.ONSHAPE_SECRET_KEY;
  if (!ak || !sk) throw Object.assign(new Msg('ONSHAPE_ACCESS_KEY and ONSHAPE_SECRET_KEY are not set. Create API keys at https://dev-portal.onshape.com/keys and put them in the bridge settings.'), { status: 401 });
  if (baseBad) throw Object.assign(new Msg(baseBad), { status: 0 });
  calls++;
  let res;
  try {
    res = await fetch(BASE + p, {
      method, redirect: 'error', signal: AbortSignal.timeout(30000),
      headers: { authorization: 'Basic ' + Buffer.from(`${ak}:${sk}`).toString('base64'), accept: raw ? 'application/octet-stream' : 'application/json', ...(body ? { 'content-type': 'application/json' } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch (e) { throw Object.assign(new Msg(`Cannot reach Onshape at ${BASE}: ${e.message}. Check the internet connection and ONSHAPE_BASE_URL.`), { status: 0 }); }
  if (!res.ok) {
    const s = res.status, snippet = (await res.text().catch(() => '')).slice(0, 200);
    const m = {
      401: 'Onshape rejected the API keys (401). Check ONSHAPE_ACCESS_KEY / ONSHAPE_SECRET_KEY: copy them again from https://dev-portal.onshape.com/keys, and a key made for another Onshape server (ONSHAPE_BASE_URL) will not work here.',
      402: 'The Onshape API call limit of this account is used up (402). Free plans get a yearly cap; it counts successful calls only. Wait for the cycle to reset or use another account.',
      403: 'Onshape refused this request (403). The API key needs read and write permission (write is needed to change a variable), and your Onshape account needs access to the document (edit access to change it).',
      404: 'Onshape found nothing at this document/element (404). Check the URL and that this account can open the document.',
      429: `Onshape is rate limiting this key (429). Wait ${res.headers.get('retry-after') || 'a few'} seconds and retry. Calls are kept few on purpose.`,
    }[s] || `Onshape returned HTTP ${s}: ${snippet}`;
    throw Object.assign(new Msg(m), { status: s });
  }
  return raw ? Buffer.from(await res.arrayBuffer()) : res.json();
}
// optional data: any failure except auth, quota, rate limit or no connection becomes null
const opt = (p) => p.catch((e) => { if (FATAL.has(e.status)) throw e; return null; });

// ---- URL
function target(a) {
  const raw = a.url ?? process.env.ONSHAPE_URL;
  if (a.url !== undefined && typeof a.url !== 'string') throw new Msg('url must be a string.');
  if (!raw) throw new Msg('No Onshape Part Studio given. Pass url (https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>) or set ONSHAPE_URL.');
  let u;
  try { u = new URL(raw); } catch { throw new Msg('The Onshape URL is not a valid URL.'); }
  const m = /^\/documents\/([0-9a-f]{24})\/([wvm])\/([0-9a-f]{24})\/e\/([0-9a-f]{24})\/?$/i.exec(u.pathname);
  if (!m || !/^https?:$/.test(u.protocol)) throw new Msg('Not an Onshape element URL. Expected https://cad.onshape.com/documents/<24 hex>/w/<24 hex>/e/<24 hex> (open the Part Studio tab and copy the address bar).');
  const [, d, k, w, e] = m;
  return { d, k: k.toLowerCase(), w, e, el: `/d/${d}/${k.toLowerCase()}/${w}/e/${e}` };
}

// ---- units: factor to mm (lengths) or degrees (angles); the API itself is metric (metres)
const UNITS = { '': [1, ''], mm: [1, 'mm'], millimeter: [1, 'mm'], cm: [10, 'mm'], centimeter: [10, 'mm'], m: [1000, 'mm'], meter: [1000, 'mm'], in: [25.4, 'mm'], inch: [25.4, 'mm'], ft: [304.8, 'mm'], foot: [304.8, 'mm'], deg: [1, 'deg'], degree: [1, 'deg'], rad: [180 / Math.PI, 'deg'], radian: [180 / Math.PI, 'deg'] };
const unit = (u) => UNITS[String(u ?? '').toLowerCase()];
const round = (n) => Math.round(n * 1e6) / 1e6;
function parseExpr(s) { // "10 mm", "0.5in", "5": a plain number with an optional unit; anything else is a formula
  const m = /^\s*(-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*\*?\s*([a-z]*)\s*$/i.exec(s || '');
  return m && unit(m[2]) ? { n: Number(m[1]), tok: m[2] } : null;
}

// ---- reading the Part Studio (one request each, cached by the caller within one tool call)
async function getConfig(t) {
  const r = await opt(api('GET', `/api/v9/elements${t.el}/configuration`));
  return (r?.configurationParameters || []).filter((p) => /Quantity/.test(p.btType || '') && p.parameterId).map((p) => {
    const rd = p.rangeAndDefault || {}, f = unit(rd.units);
    return { id: p.parameterId, name: p.parameterName || p.parameterId, rawUnit: rd.units, f, out: f ? f[1] : rd.units, def: rd.defaultValue, min: rd.minValue, max: rd.maxValue };
  });
}
const getFeatures = (t, configuration) => api('GET', `/api/v9/partstudios${t.el}/features${configuration ? `?configuration=${encodeURIComponent(configuration)}` : ''}`);
const failed = (r) => (r.features || []).filter((f) => r.featureStates?.[f.featureId]?.featureStatus === 'ERROR').map((f) => f.name || f.featureId);
async function getVars(t, r) {
  r ??= await getFeatures(t);
  return (r.features || []).filter((f) => f.featureType === 'assignVariable').map((f) => {
    const pf = (id) => (f.parameters || []).find((p) => p.parameterId === id);
    return { feature: f, name: pf('name')?.value, valueParam: pf('value'), expr: pf('value')?.expression };
  }).filter((v) => typeof v.name === 'string' && v.valueParam);
}
const overrides = new Map(); // `${eid}:${parameterId}` -> { v (in the parameter's own unit), unit } ; ponytail: lost when the bridge restarts, fine for one session

async function listDimensions(a) {
  const t = target(a);
  const [cfg, vars] = await Promise.all([getConfig(t), getVars(t)]);
  const out = cfg.map((c) => {
    const o = overrides.get(`${t.e}:${c.id}`), v = o ? o.v : c.def, f = c.f ? c.f[0] : 1;
    return { name: c.name, kind: 'configuration', value: typeof v === 'number' ? round(v * f) : null, unit: c.out || '', from: o ? 'set earlier in this session, used by the next export only' : 'configuration parameter default', id: c.id, ...(c.min !== undefined && { min: round(c.min * f), max: round(c.max * f) }), ...(c.f ? {} : { note: `unit "${c.rawUnit}" is not converted; values are in that unit` }) };
  });
  const names = new Set(cfg.flatMap((c) => [c.name, c.id]));
  for (const v of vars) {
    const p = parseExpr(v.expr), u = p && unit(p.tok);
    out.push({ name: v.name, kind: 'variable', value: p ? round(p.n * u[0]) : null, unit: p ? u[1] : '', from: `Part Studio variable in feature "${v.feature.name}", expression ${v.expr}; changing it edits the workspace`, ...(p ? {} : { settable: false, note: 'expression is a formula, not a plain number' }), ...(names.has(v.name) && { shadowed_by_configuration: true }) });
  }
  return { dimensions: out.slice(0, 200), note: 'mm and degrees; Onshape itself works in metres', api_calls: calls };
}

async function setDimension(a) {
  const t = target(a);
  const cfg = await getConfig(t), c = cfg.find((x) => x.name === a.name || x.id === a.name);
  if (c) {
    const f = c.f ? c.f[0] : 1, v = a.value / f;
    if ((typeof c.min === 'number' && v < c.min) || (typeof c.max === 'number' && v > c.max)) throw new Msg(`${a.value} is outside the allowed range of "${c.name}": ${round(c.min * f)} to ${round(c.max * f)} ${c.out}.`);
    const key = `${t.e}:${c.id}`, old = overrides.get(key)?.v ?? c.def;
    overrides.set(key, { v, unit: c.rawUnit });
    return { name: c.name, kind: 'configuration', old: typeof old === 'number' ? round(old * f) : null, new: a.value, unit: c.out || '', document_changed: false, note: 'Kept in memory and applied to the next export_active_part only; the Onshape document is unchanged.', api_calls: calls };
  }
  if (t.k !== 'w') throw new Msg('Only workspace URLs (.../w/...) can be edited; this URL points at a version or microversion.');
  const before = await getFeatures(t), v = (await getVars(t, before)).find((x) => x.name === a.name);
  if (!v) throw new Msg(`No dimension named "${a.name}". Call list_dimensions for the exact names.`);
  const p = parseExpr(v.expr);
  if (!p) throw new Msg(`Variable "${a.name}" is defined by the formula ${v.expr}, not a plain number. Change the formula in Onshape instead.`);
  const u = unit(p.tok), expr = p.tok ? `${a.value / u[0]} ${p.tok}` : String(a.value);
  const write = (e) => { v.valueParam.expression = e; return api('POST', `/api/v9/partstudios/d/${t.d}/w/${t.w}/e/${t.e}/features/featureid/${encodeURIComponent(v.feature.featureId)}`, { btType: 'BTFeatureDefinitionCall-1406', feature: v.feature }); };
  const r = await write(expr);
  const status = r?.featureState?.featureStatus, was = failed(before); // the reply has the state of the variable only
  const broken = status === 'ERROR' ? [] : failed(await getFeatures(t)).filter((n) => !was.includes(n));
  if (broken.length || status === 'ERROR') {
    const back = await write(v.expr).then((b) => b?.featureState?.featureStatus !== 'ERROR', () => false);
    throw new Msg(`${broken.length ? `Onshape could not rebuild ${broken.join(', ')} (status ERROR)` : `Onshape rebuilt the Part Studio with status ERROR`} after the change. ${back ? `The old value (${v.expr}) is set again.` : `The old value could not be set again: the document history can restore it (${v.expr}).`}`);
  }
  return { name: v.name, kind: 'variable', old: round(p.n * u[0]), new: a.value, unit: u[1], expression: expr, document_changed: true, note: `The variable was changed IN the Onshape workspace (Onshape has no unsaved state). Tell the user; the document version history can restore the old value (${v.expr}).`, ...(status && { feature_status: status }), api_calls: calls };
}

async function getActivePart(a) {
  const t = target(a), P = '/api/v9';
  const [doc, els, parts, mass, bb] = await Promise.all([
    opt(api('GET', `${P}/documents/${t.d}`)), opt(api('GET', `${P}/documents/d/${t.d}/${t.k}/${t.w}/elements?elementId=${t.e}`)),
    opt(api('GET', `${P}/parts${t.el}`)), opt(api('GET', `${P}/partstudios${t.el}/massproperties`)), opt(api('GET', `${P}/partstudios${t.el}/boundingboxes`)),
  ]);
  const body = mass?.bodies && (mass.bodies['-all-'] || Object.values(mass.bodies)[0]);
  return {
    document: doc?.name ?? null, element: (Array.isArray(els) ? els.find((x) => x.id === t.e) || els[0] : null)?.name ?? null, workspace_url_editable: t.k === 'w',
    units: 'API values are metric (metres, kg); shown in mm', parts: Array.isArray(parts) ? parts.map((p) => p.name) : null,
    ...(body?.hasMass !== false && body?.mass ? { mass_kg: round(body.mass[0]) } : {}), ...(body?.volume ? { volume_mm3: round(body.volume[0] * 1e9) } : {}),
    bbox_mm: bb && typeof bb.highX === 'number' ? { min: [bb.lowX, bb.lowY, bb.lowZ].map((x) => round(x * 1000)), max: [bb.highX, bb.highY, bb.highZ].map((x) => round(x * 1000)), approximate: true } : null,
    api_calls: calls,
  };
}

// ---- upload target check: a prompt-injected URL must never receive the user's CAD
function checkTarget(raw) {
  let u, base;
  try { u = new URL(raw); base = new URL(FEA); } catch { return 'put_url (or FEA_SERVER_URL) is not a valid URL.'; }
  const local = LOOPBACK.includes(u.hostname);
  if (u.protocol !== 'https:' && !(u.protocol === 'http:' && local)) return 'Refused: uploads must use https (http only to a loopback FEA server).';
  if (u.origin !== base.origin) return `Refused: ${u.origin} is not the configured FEA server (${base.origin}). The bridge only uploads to FEA_SERVER_URL.`;
  return null;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function exportActivePart(a) {
  const bad = checkTarget(a.put_url);
  if (bad) throw new Msg(bad);
  const t = target(a);
  if (t.k === 'm') throw new Msg('The STEP export needs a workspace (/w/) or version (/v/) URL, not a microversion (/m/).');
  const applied = [...overrides].filter(([k]) => k.startsWith(t.e + ':')).map(([k, o]) => ({ id: k.slice(t.e.length + 1), ...o }));
  const configuration = applied.map((o) => `${encodeURIComponent(o.id)}=${encodeURIComponent(o.v)}+${encodeURIComponent(o.unit)}`).join(';');
  let broken = applied.length ? failed(await getFeatures(t, configuration)) : [];
  if (broken.length) { const was = failed(await getFeatures(t)); broken = broken.filter((n) => !was.includes(n)); }
  if (broken.length) throw new Msg(`Onshape could not rebuild ${broken.join(', ')} (status ERROR) with ${applied.map((o) => `${o.id} = ${o.v} ${o.unit}`).join(', ')}. Set another value.`);
  const at = `/api/v9/partstudios/d/${t.d}/${t.k}/${t.w}/e/${t.e}/`; // export/step has no field for a configuration, translations has
  let tr = applied.length
    ? await api('POST', at + 'translations', { formatName: 'STEP', storeInDocument: false, configuration })
    : await api('POST', at + 'export/step', { storeInDocument: false });
  if (!tr?.id) throw new Msg('Onshape did not start a STEP translation (no translation id in its reply).');
  const deadline = Date.now() + EXPORT_TIMEOUT_MS;
  while (!['DONE', 'FAILED'].includes(tr.requestState)) {
    if (Date.now() + POLL_MS > deadline) throw new Msg(`The Onshape STEP export did not finish within ${EXPORT_TIMEOUT_MS / 1000} s. Try again; a large Part Studio may need simplifying.`);
    await sleep(POLL_MS);
    tr = await api('GET', `/api/v9/translations/${encodeURIComponent(tr.id)}`);
  }
  const fid = tr.resultExternalDataIds?.[0];
  if (tr.requestState === 'FAILED' || !fid) throw new Msg(`Onshape could not export STEP: ${tr.failureReason || 'no result file'}. Check that the Part Studio has parts and rebuilds without errors.`);
  const buf = await api('GET', `/api/v6/documents/d/${t.d}/externaldata/${encodeURIComponent(fid)}`, null, true);
  if (!buf.subarray(0, 64).toString('latin1').includes('ISO-10303-21')) throw new Msg('Onshape returned a file that is not valid STEP (no ISO-10303-21 header).');
  if (buf.length > MAX_UPLOAD) throw new Msg(`The STEP file is ${(buf.length / 1048576).toFixed(1)} MB; the FEA server accepts 50 MB at most. Simplify the part and retry.`);
  let res;
  try { res = await fetch(a.put_url, { method: 'PUT', body: buf, headers: { 'content-type': 'application/octet-stream' }, redirect: 'error', signal: AbortSignal.timeout(60000) }); }
  catch (e) { throw new Msg(`Upload failed: ${e.message}. Check that Ratchet is running (pixi run start) and FEA_SERVER_URL, and ask Ratchet for a fresh create_upload (links are one-time).`); }
  const reply = (await res.text()).slice(0, 1000);
  if (!res.ok) throw new Msg(`The FEA server refused the upload (HTTP ${res.status}): ${reply}`);
  return { uploaded: true, document: t.d, element: t.e, step_bytes: buf.length, configuration_applied: applied.map((o) => `${o.id}=${o.v} ${o.unit}`), server_reply: reply, api_calls: calls, next: "Call the FEA server's inspect_part for this part." };
}

let tail = Promise.resolve(); // one Onshape tool call at a time (keeps the call counter and set/export order honest)
function callTool(name, a = {}) {
  const run = { export_active_part: exportActivePart, list_dimensions: listDimensions, set_dimension: setDimension, get_active_part: getActivePart }[name];
  if (!run) return null;
  if (a === null || typeof a !== 'object') return text('arguments must be an object.', true);
  if (name === 'export_active_part' && typeof a.put_url !== 'string') return text('put_url is required.', true);
  if (name === 'set_dimension' && (typeof a.name !== 'string' || !a.name || typeof a.value !== 'number' || !isFinite(a.value))) return text('name (string) and value (number) are required.', true);
  const job = tail.then(async () => {
    calls = 0;
    try { return text(await run(a)); } catch (e) { if (e instanceof Msg) return text(e.message, true); throw e; }
  });
  tail = job.catch(() => {});
  return job;
}

// ---- JSON-RPC 2.0 over stdio, newline-delimited
const send = (o) => process.stdout.write(JSON.stringify(o) + '\n');
async function handle(m) {
  const { id, method, params } = m;
  const reply = (result) => id !== undefined && send({ jsonrpc: '2.0', id, result });
  const error = (code, message) => id !== undefined && send({ jsonrpc: '2.0', id, error: { code, message } });
  switch (method) {
    case 'initialize': return reply({ protocolVersion: params?.protocolVersion || '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: 'onshape-bridge', version: '1.0.0' }, instructions: INSTRUCTIONS });
    case 'ping': return reply({});
    case 'tools/list': return reply({ tools: TOOLS });
    case 'tools/call': {
      try {
        const r = await callTool(params?.name, params?.arguments);
        return r ? reply(r) : error(-32602, `Unknown tool: ${params?.name}`);
      } catch (e) { log(e.stack); return reply(text(`Unexpected error: ${e.message}`, true)); }
    }
    default: return method?.startsWith('notifications/') ? undefined : error(-32601, `Method not found: ${method}`);
  }
}
readline.createInterface({ input: process.stdin }).on('line', (line) => {
  if (!line.trim()) return;
  let m;
  try { m = JSON.parse(line); } catch { return send({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } }); }
  if (m === null || typeof m !== 'object') return send({ jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } });
  handle(m).catch((e) => { log(e.stack); if (m.id !== undefined) send({ jsonrpc: '2.0', id: m.id, error: { code: -32603, message: e.message } }); });
});
