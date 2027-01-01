# CAD bridge (Onshape)

A small local MCP server (Windows, macOS or Linux). It lets your AI read and change a Part Studio in your own Onshape account and send it to Ratchet. Free Onshape is enough, but a free account can make documents public.

**Never run against real Onshape yet.** It was written from Onshape's docs and its OpenAPI file and tested only against a fake Onshape server (`node test_bridge.js`). The header of `server.js` lists every endpoint; five shapes marked `U` are not in the docs: the parameter ids of a variable, the unit words of a configuration, a quantity in `configuration`, and the units of mass properties and bounding box. `pixi run python tests/test_onshape.py` checks each of them on documents it makes and deletes itself.

- `export_active_part(put_url)`: export the Part Studio as STEP (Onshape translates it in the cloud, a few seconds) and upload it to Ratchet. Takes the `put_url` from Ratchet's `create_upload`. Uploads only to the configured server.
- `list_dimensions()`: configuration parameters and Part Studio variables, in mm (degrees for angles), and where each comes from.
- `set_dimension(name, value)`: change one dimension.
  - Configuration parameter: held in this bridge's memory and used by the next export only. Your document does not change.
  - Variable: **edited in your Onshape workspace**, because Onshape has no unsaved state. The document history restores the old value. If a name exists as both, the configuration parameter is used.
- `get_active_part()`: document and element name, part names, bounding box (approximate) and mass, where the API gives them.

Onshape has no "open part": the Part Studio comes from `ONSHAPE_URL` or a `url` argument, `https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>`. Only workspace (`w`) URLs can be edited. No assemblies.

Ratchet's page uses the same tools: **From CAD** in the parts list, or **⋯**, **Take the shape from a CAD program**. For the page, set `ONSHAPE_ACCESS_KEY` and `ONSHAPE_SECRET_KEY` as environment variables, then start Ratchet again.

Needs: Node 18+ (Claude Desktop has it), an Onshape account, API keys. No packages to install.

`FEA_SERVER_URL` defaults to `http://127.0.0.1:8081`, Ratchet's MCP server. Set it only if you changed `MCP_PORT`. The bridge uploads only to that server. Start Ratchet first, so the address answers.

## API keys
1. Sign in, open https://dev-portal.onshape.com/keys, click Create new API key.
2. Tick read and write (write is needed to change a variable). For `tests/test_onshape.py` tick delete too.
3. Copy the access key and the secret key now; the secret is shown once. They stay on your PC and are only sent to Onshape.

## Claude Desktop
Double-click `onshape-bridge.mcpb` (build it with `npx -y @anthropic-ai/mcpb pack bridge-onshape`), click Install, enter the Part Studio URL and both keys. Leave the server URL at `http://127.0.0.1:8081`.

## Claude Code
```
claude mcp add onshape-bridge -e FEA_SERVER_URL=http://127.0.0.1:8081 -e ONSHAPE_URL=https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid> -e ONSHAPE_ACCESS_KEY=... -e ONSHAPE_SECRET_KEY=... -- node C:/path/to/ratchet/bridge-onshape/server.js
```

## Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.onshape-bridge]
command = "node"
args = ["C:/path/to/ratchet/bridge-onshape/server.js"]
env = { FEA_SERVER_URL = "http://127.0.0.1:8081", ONSHAPE_URL = "https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>", ONSHAPE_ACCESS_KEY = "...", ONSHAPE_SECRET_KEY = "..." }
```

## Antigravity (`mcp_config.json`)
```json
{ "mcpServers": { "onshape-bridge": { "command": "node", "args": ["C:/path/to/ratchet/bridge-onshape/server.js"], "env": { "FEA_SERVER_URL": "http://127.0.0.1:8081", "ONSHAPE_URL": "https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>", "ONSHAPE_ACCESS_KEY": "...", "ONSHAPE_SECRET_KEY": "..." } } } }
```
`ONSHAPE_BASE_URL` defaults to `https://cad.onshape.com`.

## Use
Say "analyse my Onshape part". The AI calls Ratchet's `create_upload`, passes its `put_url` to `export_active_part`, then `inspect_part`. To iterate: `list_dimensions`, `set_dimension`, export again with a fresh `create_upload`, re-run.

## Call limit
Free Onshape plans get **2,500 API calls per year** (Professional 5,000 per user; only successful calls count; when it is spent Onshape answers 402). The bridge keeps calls few: `list_dimensions` 2, `set_dimension` 1 to 6, `get_active_part` 5, an export about 4 to 8 (one per 2 s poll). Every result says `api_calls`. Onshape may also answer 429 (slow down); the message says how long to wait.

## Test
`node test_bridge.js`: fully offline. It starts a fake Onshape and a fake upload target on localhost and drives all four tools of `server.js` over stdio, with their errors. Not a test of real Onshape.
