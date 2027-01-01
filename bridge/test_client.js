// What the tests of both CAD bridges need: a stdio MCP client, and a stand-in for the FEA server that records PUT bodies.
'use strict';
const { spawn } = require('node:child_process');
const http = require('node:http');
const path = require('node:path');

const puts = [];
const hits = { other: 0 };
const fea = http.createServer((req, res) => {
  const chunks = [];
  req.on('data', (c) => chunks.push(c));
  req.on('end', () => {
    if (req.method === 'PUT' && req.url.startsWith('/u/')) { puts.push({ url: req.url, body: Buffer.concat(chunks) }); res.end(JSON.stringify({ ok: true })); }
    else { hits.other++; res.statusCode = 404; res.end('{}'); }
  });
});

const clientOf = (dir) => (env) => {
  const p = spawn('node', [path.join(dir, 'server.js')], { env: { ...process.env, ...env }, stdio: ['pipe', 'pipe', 'inherit'] });
  const waiting = new Map(); let n = 0, buf = '';
  p.stdout.on('data', (d) => {
    buf += d; let i;
    while ((i = buf.indexOf('\n')) >= 0) { const line = buf.slice(0, i); buf = buf.slice(i + 1); if (!line.trim()) continue; const m = JSON.parse(line); waiting.get(m.id)?.(m); }
  });
  const call = (method, params) => new Promise((res) => { const id = ++n; waiting.set(id, res); p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n'); });
  const tool = async (name, args) => { const r = (await call('tools/call', { name, arguments: args })).result; return { ...r, text: r.content[0].text, json: () => JSON.parse(r.content[0].text) }; };
  return { call, tool, notify: (method) => p.stdin.write(JSON.stringify({ jsonrpc: '2.0', method }) + '\n'), close: () => p.kill() };
};

module.exports = { puts, hits, fea, clientOf };
