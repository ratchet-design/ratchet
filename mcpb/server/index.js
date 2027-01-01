#!/usr/bin/env node
// Ratchet MCP bridge (stdio -> the local Ratchet app at http://127.0.0.1:8081/mcp).
// Dependency-free. Newline-delimited JSON-RPC on stdin/stdout; nothing else is printed there.
// If Ratchet is not running it still answers initialize and tools/list (from tools.json),
// and a tool call returns a clear tool error with the install and start steps.
"use strict";
const fs = require("fs");
const path = require("path");
const readline = require("readline");

const VERSION = "1.0.1";
const PORT = /^\d+$/.test(String(process.env.RATCHET_MCP_PORT || "").trim()) ? String(process.env.RATCHET_MCP_PORT).trim() : "8081";
const URL_ = process.env.RATCHET_MCP_URL || `http://127.0.0.1:${PORT}/mcp`;
const SUPPORTED = ["2025-06-18", "2025-03-26", "2024-11-05"];
const STATIC_TOOLS = JSON.parse(fs.readFileSync(path.join(__dirname, "tools.json"), "utf8"));

const INSTRUCTIONS =
  "Ratchet is a free FEA app that runs on the user's own PC. This extension only connects to it: " +
  "Ratchet must be installed and running (start Ratchet from its menu entry, or pixi run start in a source folder; see https://ratchetdesign.com). " +
  "When it is running, call get_workflow first. Results are screening estimates, not a certified analysis.";

function notRunningText(why) {
  return [
    `Ratchet is not running on this PC (could not reach ${URL_}${why ? ": " + why : ""}).`,
    "This extension is only a connector. It needs the free Ratchet app installed and started locally; nothing runs in the cloud.",
    "Install: get the Windows or Linux installer from https://github.com/ratchet-design/ratchet/releases/latest . The steps, also from source: https://ratchetdesign.com .",
    "Start: open Ratchet from the Start menu or applications menu and leave it open. From source: run `pixi run start` in the ratchet folder (MCP server on port 8081, page at http://localhost:8080).",
    "Then call this tool again. If you changed the MCP port, set it in this extension's settings.",
  ].join("\n");
}

let sessionId = null;
let initPromise = null;
let nextId = 1;

function parseBody(text, id) {
  const t = text.trim();
  if (!t) return null;
  if (t[0] === "{") return JSON.parse(t);
  let found = null;
  for (const line of t.split(/\r?\n/)) {
    if (!line.startsWith("data:")) continue;
    const s = line.slice(5).trim();
    if (!s) continue;
    let m;
    try { m = JSON.parse(s); } catch { continue; }
    if (m && m.id === id) found = m;
  }
  return found;
}

async function post(body, withSession) {
  const headers = { "content-type": "application/json", accept: "application/json, text/event-stream" };
  if (withSession && sessionId) headers["mcp-session-id"] = sessionId;
  return fetch(URL_, { method: "POST", headers, body: JSON.stringify(body) });
}

async function upstreamInit() {
  const id = nextId++;
  const res = await post({
    jsonrpc: "2.0", id, method: "initialize",
    params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "ratchet-mcpb-bridge", version: VERSION } },
  }, false);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  sessionId = res.headers.get("mcp-session-id");
  await res.text();
  const n = await post({ jsonrpc: "2.0", method: "notifications/initialized" }, true);
  await n.text();
}

function ensureInit() {
  if (!initPromise) initPromise = upstreamInit().catch((e) => { initPromise = null; sessionId = null; throw e; });
  return initPromise;
}

// Forward one request upstream. Throws on connection failure; returns the JSON-RPC response object.
async function forward(msg, retried) {
  await ensureInit();
  const id = nextId++;
  const res = await post({ ...msg, id }, true);
  if ((res.status === 404 || res.status === 400) && !retried) {
    await res.text();
    initPromise = null; sessionId = null;
    return forward(msg, true);
  }
  const text = await res.text();
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const out = parseBody(text, id);
  if (!out) throw new Error("empty reply");
  return { ...out, id: msg.id };
}

function reply(id, result) { send({ jsonrpc: "2.0", id, result }); }
function fail(id, code, message) { send({ jsonrpc: "2.0", id, error: { code, message } }); }
function send(obj) { process.stdout.write(JSON.stringify(obj) + "\n"); }

async function handle(msg) {
  const { id, method } = msg;
  const isRequest = id !== undefined && id !== null;
  if (!method) return; // a response from the client: nothing to do
  if (!isRequest) return; // notifications (initialized, cancelled): swallow
  if (method === "initialize") {
    const asked = msg.params && msg.params.protocolVersion;
    return reply(id, {
      protocolVersion: SUPPORTED.includes(asked) ? asked : SUPPORTED[0],
      capabilities: { tools: { listChanged: false }, prompts: { listChanged: false }, resources: { subscribe: false, listChanged: false } },
      serverInfo: { name: "ratchet", title: "Ratchet", version: VERSION },
      instructions: INSTRUCTIONS,
    });
  }
  if (method === "ping") return reply(id, {});
  try {
    const out = await forward(msg);
    return send(out);
  } catch (e) {
    const why = e && e.cause && e.cause.code ? e.cause.code : e && e.message;
    if (method === "tools/list") return reply(id, { tools: STATIC_TOOLS });
    if (method === "tools/call") return reply(id, { isError: true, content: [{ type: "text", text: notRunningText(why) }] });
    if (method === "resources/list") return reply(id, { resources: [] });
    if (method === "resources/templates/list") return reply(id, { resourceTemplates: [] });
    if (method === "prompts/list") return reply(id, { prompts: [] });
    return fail(id, -32603, notRunningText(why));
  }
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let msg;
  try { msg = JSON.parse(line); } catch { return fail(null, -32700, "Parse error"); }
  if (msg === null || typeof msg !== "object") return fail(null, -32600, "Invalid Request");
  handle(msg).catch((e) => { if (msg.id != null) fail(msg.id, -32603, String(e && e.message || e)); });
});
