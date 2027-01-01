#!/usr/bin/env node
// CAD bridge: a local MCP server (stdio, Node stdlib only) that lets an AI client read the part open in
// SOLIDWORKS, upload it as STEP to the local Ratchet MCP server, and change dimensions.
// Every SOLIDWORKS call is a PowerShell script in ./ps that prints one JSON object.
// ponytail: SOLIDWORKS only (Fusion users: Autodesk's own local Fusion MCP); parts only, no assemblies; Windows only.
'use strict';
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const readline = require('node:readline');

const FEA = process.env.FEA_SERVER_URL || 'http://127.0.0.1:8081';
const MAX_UPLOAD = 50 * 1024 * 1024;
const log = (...a) => process.stderr.write(a.join(' ') + '\n'); // stdout is the protocol: never log there

const INSTRUCTIONS = `Local bridge to the SOLIDWORKS part the user has open on this PC (Windows, parts only).
Pairing with the local Ratchet server: call Ratchet's create_upload, pass its put_url to export_active_part (the part is uploaded as STEP), then call Ratchet's inspect_part and continue as usual.
To iterate on the design: set_dimension (mm, degrees for angles; never saves the file), then export_active_part with a fresh create_upload, and re-run the analysis.
Use list_dimensions first to get exact dimension names. get_active_part shows what is open.`;

const DOC = { document: { type: 'string', description: 'Optional: the part this call is meant for, its full path (or its name while it was never saved) as export_active_part returns it. The call is refused when another part is in front in SOLIDWORKS.' } };
const TOOLS = [
  {
    name: 'export_active_part',
    description: "Export the part open in SOLIDWORKS as STEP and upload it to the FEA server. Pass the put_url returned by the FEA server's create_upload (one-time link). The user's document is not changed or saved. Afterwards call the FEA server's inspect_part. Only the configured FEA server is accepted as upload target.",
    inputSchema: { type: 'object', properties: { put_url: { type: 'string', description: "put_url from the FEA server's create_upload" }, ...DOC }, required: ['put_url'] },
  },
  {
    name: 'list_dimensions',
    description: 'List the dimensions of the active SOLIDWORKS part: name (exactly what set_dimension accepts, like D1@Boss-Extrude1), value in mm (degrees for angles), owning feature, and whether it is driven (reference, cannot be set). Also lists equations / global variables. Capped at 200.',
    inputSchema: { type: 'object', properties: DOC },
  },
  {
    name: 'set_dimension',
    description: 'Change one dimension of the active SOLIDWORKS part and rebuild. name as from list_dimensions; value in mm (degrees for angular dimensions). The file is NOT saved: tell the user the change is unsaved and they decide whether to save. To re-analyse the changed part call export_active_part again with a new create_upload from the FEA server.',
    inputSchema: { type: 'object', properties: { name: { type: 'string', description: 'e.g. D1@Boss-Extrude1' }, value: { type: 'number', description: 'new value, mm (degrees for angles)' }, ...DOC }, required: ['name', 'value'] },
  },
  {
    name: 'get_active_part',
    description: 'Name, file path, units, material, mass (kg), volume, centre of mass and bounding box (mm) of the part open in SOLIDWORKS.',
    inputSchema: { type: 'object', properties: {} },
  },
];

// ---- SOLIDWORKS via Windows PowerShell 5.1
function sw(action, extra = [], timeout = 120000) {
  return new Promise((resolve) => {
    if (process.platform !== 'win32') return resolve({ error: 'The CAD bridge works on Windows only (SOLIDWORKS is driven through COM).' });
    const args = ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', path.join(__dirname, 'ps', 'sw.ps1'), '-Action', action, ...extra];
    const t0 = Date.now();
    const p = spawn('powershell.exe', args, { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '', err = '';
    const t = setTimeout(() => { p.kill(); resolve({ error: `SOLIDWORKS did not answer within ${timeout / 1000} s (a dialog may be open in SOLIDWORKS). Close it and retry.` }); }, timeout);
    const CAP = 2 * 1024 * 1024; // the helper prints one JSON object: a runaway output must not fill memory
    p.stdout.on('data', (d) => { if (out.length < CAP) out += d; });
    p.stderr.on('data', (d) => { if (err.length < CAP) err += d; });
    p.on('error', (e) => { clearTimeout(t); resolve({ error: `Could not start Windows PowerShell: ${e.message}` }); });
    p.on('close', () => {
      clearTimeout(t);
      try { const o = JSON.parse(out.trim().split(/\r?\n/).pop()); if (o && o.ms) o.ms.powershell_total = Date.now() - t0; resolve(o); } // ms: where the call's time went (the helper's own stages, and the whole PowerShell process)
      catch { resolve({ error: `SOLIDWORKS helper failed: ${(err || out).trim().slice(0, 500) || 'no output'}` }); }
    });
  });
}
let queue = Promise.resolve(); // one SOLIDWORKS call at a time
const swSerial = (...a) => (queue = queue.then(() => sw(...a), () => sw(...a)));

// ---- upload target check: a prompt-injected URL must never receive the user's CAD
function checkTarget(raw) {
  let u, base;
  try { u = new URL(raw); base = new URL(FEA); } catch { return 'put_url (or FEA_SERVER_URL) is not a valid URL.'; }
  const local = ['127.0.0.1', 'localhost', '[::1]', '::1'].includes(u.hostname);
  if (u.protocol !== 'https:' && !(u.protocol === 'http:' && local)) return 'Refused: uploads must use https (http only to a loopback FEA server).';
  if (u.origin !== base.origin) return `Refused: ${u.origin} is not the configured FEA server (${base.origin}). The bridge only uploads to FEA_SERVER_URL.`;
  return null;
}

const text = (s, isError = false) => ({ content: [{ type: 'text', text: typeof s === 'string' ? s : JSON.stringify(s, null, 1) }], isError });
const fail = (r) => text(r.error, true);

const only = (a) => (a.document ? ['-Document', a.document] : []);
// a value passed to PowerShell as an argument: a leading '-' would read as a parameter, NUL/CR/LF break the command line
const badArg = (what, v) => (v.length > 1024 || v.startsWith('-') || /[\0\r\n]/.test(v) ? `${what} must not start with '-', hold line breaks or be over 1024 characters.` : null);
async function exportActivePart({ put_url, ...a }) {
  const bad = checkTarget(put_url);
  if (bad) return text(bad, true);
  const tmp = path.join(os.tmpdir(), `cad-bridge-${crypto.randomBytes(6).toString('hex')}.step`);
  try {
    const r = await swSerial('export', ['-Path', tmp, ...only(a)], 300000);
    if (r.error) return fail(r);
    const t1 = Date.now();
    const buf = fs.readFileSync(tmp);
    const t2 = Date.now();
    if (!buf.subarray(0, 64).toString('latin1').includes('ISO-10303-21')) return text('SOLIDWORKS wrote a file that is not valid STEP (no ISO-10303-21 header).', true);
    if (buf.length > MAX_UPLOAD) return text(`The STEP file is ${(buf.length / 1048576).toFixed(1)} MB; the FEA server accepts 50 MB at most. Simplify the part (suppress cosmetic features) and retry.`, true);
    let res;
    try { res = await fetch(put_url, { method: 'PUT', body: buf, headers: { 'content-type': 'application/octet-stream' }, redirect: 'error', signal: AbortSignal.timeout(60000) }); }
    catch (e) { return text(`Upload failed: ${e.message}. Check that Ratchet is running (pixi run start) and FEA_SERVER_URL, and ask Ratchet for a fresh create_upload (links are one-time).`, true); }
    const reply = (await res.text()).slice(0, 1000);
    if (!res.ok) return text(`The FEA server refused the upload (HTTP ${res.status}): ${reply}`, true);
    return text({ uploaded: true, part: r.name, document: r.path || r.name, step_bytes: buf.length, shape: r.shape, server_reply: reply, ms: { ...r.ms, read_file: t2 - t1, upload: Date.now() - t2 }, next: "Call the FEA server's inspect_part for this part." });
  } finally { fs.rmSync(tmp, { force: true }); }
}

async function callTool(name, a = {}) {
  if (a === null || typeof a !== 'object') return text('arguments must be an object.', true);
  if (a.document !== undefined && typeof a.document !== 'string') return text('document must be a string.', true);
  const bad = (a.document && badArg('document', a.document)) || (name === 'set_dimension' && typeof a.name === 'string' && badArg('name', a.name));
  if (bad) return text(bad, true);
  switch (name) {
    case 'export_active_part': return typeof a.put_url === 'string' ? exportActivePart(a) : text('put_url is required.', true);
    case 'list_dimensions': { const r = await swSerial('list', only(a)); return r.error ? fail(r) : text(r); }
    case 'get_active_part': { const r = await swSerial('info'); return r.error ? fail(r) : text(r); }
    case 'set_dimension': {
      if (typeof a.name !== 'string' || typeof a.value !== 'number' || !isFinite(a.value)) return text('name (string) and value (number) are required.', true);
      const r = await swSerial('set', ['-Name', a.name, '-Value', String(a.value), ...only(a)]);
      return r.error ? fail(r) : text(r);
    }
    default: return null;
  }
}

// ---- JSON-RPC 2.0 over stdio, newline-delimited
const send = (o) => process.stdout.write(JSON.stringify(o) + '\n');
async function handle(m) {
  const { id, method, params } = m;
  const reply = (result) => id !== undefined && send({ jsonrpc: '2.0', id, result });
  const error = (code, message) => id !== undefined && send({ jsonrpc: '2.0', id, error: { code, message } });
  switch (method) {
    case 'initialize': return reply({ protocolVersion: params?.protocolVersion || '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: 'cad-bridge', version: '1.0.0' }, instructions: INSTRUCTIONS });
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
