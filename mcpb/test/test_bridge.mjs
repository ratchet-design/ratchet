// Drives the bridge over stdio. Without Ratchet (port with nothing on it): initialize, tools/list, tools/call error.
// With a fake upstream HTTP MCP server: calls are forwarded. Run: node test/test_bridge.mjs
import { spawn } from "node:child_process";
import http from "node:http";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import path from "node:path";
const entry = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "server", "index.js");

function session(env) {
  const p = spawn(process.execPath, [entry], { env: { ...process.env, ...env }, stdio: ["pipe", "pipe", "inherit"] });
  let buf = ""; const waiters = new Map();
  p.stdout.on("data", (d) => {
    buf += d; let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i); buf = buf.slice(i + 1);
      const m = JSON.parse(line); const w = waiters.get(m.id); if (w) { waiters.delete(m.id); w(m); }
    }
  });
  let n = 0;
  const call = (method, params) => new Promise((res) => { const id = ++n; waiters.set(id, res); p.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n"); });
  const note = (method) => p.stdin.write(JSON.stringify({ jsonrpc: "2.0", method }) + "\n");
  return { call, note, close: () => p.stdin.end() };
}

// 1. nothing listening
{
  const s = session({ RATCHET_MCP_PORT: "59999" });
  const init = await s.call("initialize", { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "t", version: "1" } });
  assert.equal(init.result.protocolVersion, "2025-06-18");
  assert.equal(init.result.serverInfo.name, "ratchet");
  assert.ok(init.result.capabilities.tools);
  assert.ok(init.result.capabilities.prompts);
  assert.ok(init.result.capabilities.resources);
  s.note("notifications/initialized");
  const list = await s.call("tools/list");
  assert.equal(list.result.tools.length, 38);
  assert.ok(list.result.tools.every((t) => t.name && t.inputSchema));
  const call = await s.call("tools/call", { name: "status", arguments: {} });
  assert.equal(call.result.isError, true);
  const text = call.result.content[0].text;
  assert.match(text, /not running/); assert.match(text, /ratchetdesign\.com/); assert.match(text, /pixi run start/);
  assert.deepEqual((await s.call("ping")).result, {});
  assert.deepEqual((await s.call("prompts/list")).result, { prompts: [] });
  assert.equal((await s.call("nope/nothing")).error.code, -32603);
  assert.equal((await s.call("initialize", { protocolVersion: "1999-01-01" })).result.protocolVersion, "2025-06-18");
  s.close();
}
// 2. fake upstream (JSON and SSE replies)
{
  const seen = [];
  const srv = http.createServer((req, res) => {
    let b = ""; req.on("data", (d) => (b += d)); req.on("end", () => {
      const m = JSON.parse(b); seen.push(m.method);
      if (!m.id) { res.writeHead(202); return res.end(); }
      if (m.method === "initialize") { res.writeHead(200, { "content-type": "application/json", "mcp-session-id": "S1" }); return res.end(JSON.stringify({ jsonrpc: "2.0", id: m.id, result: {} })); }
      assert.equal(req.headers["mcp-session-id"], "S1");
      res.writeHead(200, { "content-type": "text/event-stream" });
      const result = m.method === "tools/list" ? { tools: [{ name: "live_tool", inputSchema: { type: "object" } }] } : { content: [{ type: "text", text: "live " + m.params.name }] };
      res.end(`event: message\ndata: ${JSON.stringify({ jsonrpc: "2.0", id: m.id, result })}\n\n`);
    });
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const s = session({ RATCHET_MCP_URL: `http://127.0.0.1:${srv.address().port}/mcp` });
  await s.call("initialize", { protocolVersion: "2025-06-18" });
  assert.equal((await s.call("tools/list")).result.tools[0].name, "live_tool");
  assert.equal((await s.call("tools/call", { name: "status", arguments: {} })).result.content[0].text, "live status");
  assert.deepEqual(seen.filter((x) => x === "initialize"), ["initialize"]);
  s.close(); srv.close();
}
console.log("bridge tests passed");
