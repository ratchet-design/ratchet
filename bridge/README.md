# CAD bridge (SOLIDWORKS)

A small local MCP server for Windows. It lets your AI read and change the part open in SOLIDWORKS and send it to Ratchet:

- `export_active_part(put_url)`: save the open part as STEP (a copy, your file is untouched) and upload it to Ratchet. Takes the `put_url` from Ratchet's `create_upload`. Uploads only to the configured server.
- `list_dimensions()`: dimensions (mm, degrees for angles), their features, driven or not, plus equations.
- `set_dimension(name, value)`: change one dimension and rebuild. Never saves; you decide.
- `get_active_part()`: name, path, units, material, mass, bounding box.

Ratchet's page uses the same tools and needs none of the steps below: **From CAD** in the parts list opens the part as a new one. For a part that is already there: **⋯**, **Take the shape from a CAD program**. The page passes the optional `document`, so a tool refuses when another part is in front.

Needs: Windows, SOLIDWORKS running with a part open (no assemblies), Node 18+ (Claude Desktop has it). No packages to install. For Fusion, use Autodesk's own local Fusion MCP.

`FEA_SERVER_URL` is the address of Ratchet's MCP server, `http://127.0.0.1:8081` by default. Set it only if you changed `MCP_PORT`. The bridge uploads to no other host, and uses plain `http` only to a loopback address. Start Ratchet first, so the address answers.

## Claude Desktop
Double-click `cad-bridge.mcpb` (build it with `npx -y @anthropic-ai/mcpb pack bridge`, or take `dist/cad-bridge.mcpb`), click Install. Leave the server URL at `http://127.0.0.1:8081`.

## Claude Code
```
claude mcp add cad-bridge -e FEA_SERVER_URL=http://127.0.0.1:8081 -- node C:/path/to/ratchet/bridge/server.js
```

## Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.cad-bridge]
command = "node"
args = ["C:/path/to/ratchet/bridge/server.js"]
env = { FEA_SERVER_URL = "http://127.0.0.1:8081" }
```

## Antigravity (`mcp_config.json`)
```json
{ "mcpServers": { "cad-bridge": { "command": "node", "args": ["C:/path/to/ratchet/bridge/server.js"], "env": { "FEA_SERVER_URL": "http://127.0.0.1:8081" } } } }
```

## Use
Say "analyse the part I have open". The AI calls Ratchet's `create_upload`, passes its `put_url` to `export_active_part`, then `inspect_part`. To iterate: `set_dimension`, export again, re-run.

Test: `node test_bridge.js` (drives SOLIDWORKS on a temp copy of a sample part).
