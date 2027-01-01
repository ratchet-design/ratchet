# Connecting your AI to Ratchet

The AI client you already use calls Ratchet's tools on your own PC. No account with Ratchet, no API key: the AI runs under your own plan, and your PC solves. Results are a screening estimate, not a certification, and not for safety-critical parts.

| Client | Fastest way | By hand | State |
|---|---|---|---|
| [Claude Desktop](#claude-desktop) | **Connect your AI to Ratchet**, or `ratchet.mcpb` | `claude_desktop_config.json` | supported |
| [Claude Code](#claude-code) | **Connect your AI to Ratchet**, or one command | `.mcp.json` | supported |
| [Codex](#codex) | **Connect your AI to Ratchet**, or one command | `~/.codex/config.toml` | from its documentation, not tried |
| [Antigravity](#antigravity) | **Connect your AI to Ratchet** | `mcp_config.json` | from its documentation, not tried |
| [Cursor, now Grok Build](#cursor) | **Connect your AI to Ratchet** | `~/.cursor/mcp.json` | from its documentation, not tried |
| [VS Code, GitHub Copilot](#vs-code-and-github-copilot) | **Connect your AI to Ratchet** | `~/.copilot/mcp-config.json` | from its documentation, not tried |
| [Windsurf (now Devin Desktop), Cline, others](#windsurf-cline-and-other-clients) | the HTTP address | the same | from their documentation, not tried |

"Not tried" means the entry follows the client's own documentation (read on 2026-12-29) but was not run in the real program. Claude.ai custom connectors and ChatGPT on the web cannot reach a server on your PC.

What to ask once it is connected: [docs/workflows.md](docs/workflows.md).

## Built-in Ratchet AI (Coming Soon)

Not in 1.0. You bring your own AI over MCP, as this page describes.

## Installed app: one click

Start **Connect your AI to Ratchet** (Start menu on Windows, applications menu on Linux) and click Claude Desktop, Claude Code, Codex, Cursor, VS Code or Antigravity. It adds one `ratchet` entry to that client's settings, keeps the others and saves a copy of the file first. Restart the client. For any other MCP app, **Copy settings** gives the entry to paste.

The client then starts Ratchet's MCP server by itself, so Ratchet need not be open. Open it when you want to see the part.

The page can also run Claude Code or Codex itself: open a part, then **Your AI**, **Run in terminal**. This works only in Ratchet's own window. The commands and the first message for your client are in **Settings**, **Your AI**.

From source, the same tool works in a terminal, in the Ratchet folder:

    pixi run python connect_ai.py                       # the window
    pixi run python connect_ai.py list                  # connected, other, off or missing for each client
    pixi run python connect_ai.py add claude-code       # or claude-desktop, codex, cursor, vscode, antigravity, --all
    pixi run python connect_ai.py remove claude-code
    pixi run python connect_ai.py show                  # the entry to paste into any other MCP app

`other` means a `ratchet` entry exists but points to something else than this copy. `missing` means the client was not found.

## Two ways to connect by hand

| Transport | Entry | Who starts the server |
|---|---|---|
| Streamable HTTP | `http://127.0.0.1:8081/mcp` | you: open Ratchet first and keep it open |
| stdio | a program and its arguments | the client |

HTTP is the shorter entry and is the same on every PC. Use stdio when the client takes no address, or when you do not want to open Ratchet first. Both use the same parts.

From source, `pixi run start` opens the page and the HTTP server, and `pixi run python mcp_server.py` the HTTP server alone. `MCP_PORT` changes the port 8081 and `PORT` the page's 8080, as a variable or in `.env` ([settings](docs/reference.md#where-data-lives)).

### The stdio command

There is no `ratchet` command on the PATH. Use full paths, and replace `<you>` with your user name:

| Ratchet from | `command` | `args` |
|---|---|---|
| Windows installer | `C:/Users/<you>/AppData/Local/Programs/Ratchet/app/.pixi/envs/default/python.exe` | `C:/Users/<you>/AppData/Local/Programs/Ratchet/app/mcp_server.py`, `--stdio` |
| Linux installer | `/home/<you>/.local/share/ratchet/current/env/.pixi/envs/default/bin/python` | `/home/<you>/.local/share/ratchet/current/app/mcp_server.py`, `--stdio` |
| source | `pixi` | `run`, `--manifest-path`, `<path to ratchet>/pixi.toml`, `mcp-stdio` |

In JSON write `/` or `\\` in Windows paths, never a single `\`. If the client cannot find `pixi`, put its full path in `command`.

## Claude Desktop

**With the bundle.** Download `ratchet.mcpb` from the [latest release](https://github.com/ratchet-design/ratchet/releases/latest) and open it with Claude Desktop. The bundle is only a connector to `http://127.0.0.1:8081/mcp`: Ratchet must be installed and open. When it is not, each call returns the install and start steps. If you changed the port, set **Ratchet MCP port** in the extension's settings.

**With the config file.** Settings > Developer > Edit Config opens it:

- Windows: `%APPDATA%\Claude\claude_desktop_config.json`. The Microsoft Store build keeps it in `%LOCALAPPDATA%\Packages\Claude_*\LocalCache\Roaming\Claude\`.
- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Linux: `~/.config/Claude/claude_desktop_config.json`

Installed on Windows:

```json
{
  "mcpServers": {
    "ratchet": {
      "command": "C:/Users/<you>/AppData/Local/Programs/Ratchet/app/.pixi/envs/default/python.exe",
      "args": ["C:/Users/<you>/AppData/Local/Programs/Ratchet/app/mcp_server.py", "--stdio"]
    }
  }
}
```

From source, on any system:

```json
{
  "mcpServers": {
    "ratchet": {
      "command": "pixi",
      "args": ["run", "--manifest-path", "C:/path/to/ratchet/pixi.toml", "mcp-stdio"]
    }
  }
}
```

Quit Claude Desktop completely and start it again. Use the bundle or the config file, not both, or every tool is there twice.

## Claude Code

With Ratchet open:

    claude mcp add --scope user --transport http ratchet http://127.0.0.1:8081/mcp

`--scope user` makes it available in every folder. For one project, put this in `.mcp.json` in the project's top folder, or run the command with `--scope project`, which writes it:

```json
{
  "mcpServers": {
    "ratchet": { "type": "http", "url": "http://127.0.0.1:8081/mcp" }
  }
}
```

Claude Code asks once before it uses a server from a project's `.mcp.json`. Check with `claude mcp get ratchet`, or `/mcp` inside Claude Code.

## Codex

With Ratchet open:

    codex mcp add ratchet --url http://127.0.0.1:8081/mcp

or in `~/.codex/config.toml`, which the Codex command line, its editor extension and the ChatGPT desktop app share:

```toml
[mcp_servers.ratchet]
url = "http://127.0.0.1:8081/mcp"
```

With stdio, give the server more than the 10 seconds Codex waits by default; the first start can take longer:

```toml
[mcp_servers.ratchet]
command = "pixi"
args = ["run", "--manifest-path", "C:/path/to/ratchet/pixi.toml", "mcp-stdio"]
startup_timeout_sec = 60
```

Check with `codex mcp list`, or `/mcp` inside Codex.

## Cursor

Cursor is now called Grok Build. **Connect your AI to Ratchet** writes the stdio entry to `~/.cursor/mcp.json`. By hand, with Ratchet open, in `.cursor/mcp.json` of a project, or in `~/.cursor/mcp.json` for all projects:

```json
{
  "mcpServers": {
    "ratchet": { "url": "http://127.0.0.1:8081/mcp" }
  }
}
```

Then open **Customize** in the sidebar: `ratchet` must be there and switched on.

The Ratchet folder is also a Cursor plugin (`.cursor-plugin/plugin.json`, which loads `mcp.json` with the same address). To use it that way, copy `.cursor-plugin/` and `mcp.json` into `~/.cursor/plugins/local/ratchet/` and reload the window. Use one of the two ways, not both.

## VS Code and GitHub Copilot

**Connect your AI to Ratchet** writes the stdio entry to `~/.copilot/mcp-config.json`. VS Code and the Copilot command line both read it, in every workspace. By hand, with Ratchet open, in the same file:

```json
{
  "mcpServers": {
    "ratchet": { "type": "http", "url": "http://127.0.0.1:8081/mcp", "tools": ["*"] }
  }
}
```

For one project only, put the same entry in `.mcp.json` in its top folder. Older versions of VS Code read `.vscode/mcp.json` instead, where the top key is `servers`, not `mcpServers`:

```json
{
  "servers": {
    "ratchet": { "type": "http", "url": "http://127.0.0.1:8081/mcp" }
  }
}
```

Check with **MCP: List Servers** in the Command Palette.

## Antigravity

With Ratchet open, in `~/.gemini/config/mcp_config.json` for all projects, or `.agents/mcp_config.json` in one. The key is `serverUrl`:

```json
{
  "mcpServers": {
    "ratchet": { "serverUrl": "http://127.0.0.1:8081/mcp" }
  }
}
```

Check with `agy mcp list`, or `/mcp` inside the Antigravity command line.

## Windsurf, Cline and other clients

**Windsurf** is now called Devin Desktop. With Ratchet open:

    devin mcp add -s user ratchet http://127.0.0.1:8081/mcp

or in `%APPDATA%\devin\mcp_config.json` (Linux: `~/.config/devin/mcp_config.json`):

```json
{
  "mcpServers": {
    "ratchet": { "url": "http://127.0.0.1:8081/mcp", "transport": "http" }
  }
}
```

**Cline.** MCP Servers > Configure > Configure MCP Servers, or `~/.cline/data/settings/cline_mcp_settings.json` for its command line. Keep `type`: without it Cline uses the older SSE transport, which Ratchet does not have.

```json
{
  "mcpServers": {
    "ratchet": { "type": "streamableHttp", "url": "http://127.0.0.1:8081/mcp" }
  }
}
```

**Any other client.** Give it one of these:

- **HTTP:** transport "Streamable HTTP", address `http://127.0.0.1:8081/mcp`, no sign-in, no headers. Use `127.0.0.1` as written: the server refuses a foreign `Host` or `Origin` header.
- **stdio:** the program and arguments from [the table above](#the-stdio-command), or the text that `pixi run python connect_ai.py show` prints.

The client must run on the same PC as Ratchet. One in a remote container or in the cloud cannot reach it.

## Check that it works

1. **Ratchet itself.** From source: `pixi run check` prints `imports ok`, and `pixi run python ratchet.py --check` starts both servers on free ports, tests them and ends with `Ratchet starts.` Installed: open Ratchet and see the page.
2. **The entry.** `pixi run python connect_ai.py list`, or the check named under your client.
3. **The tools.** Ask your AI:

   > Call Ratchet's `status` tool and tell me the version and the parts folder.

   It answers with both. The client lists 38 tools, among them `get_workflow`, `import_step` and `submit_job`.
4. **A first part.** Ask with your own path to the Ratchet folder:

   > Analyse the sample part at `<path to Ratchet>/console/static/sample-block.step`. Material 6061-T6. Hold the end face at x = 0 (face 1) fixed. Put a 100 N load pointing down (-z) on the other end face, at x = 200 (face 2). I need a safety factor of 2.0 or better.

| What you see | What to do |
|---|---|
| Connection refused, or `ratchet` is red | With an HTTP entry Ratchet must be open before the client starts. Open it, then reconnect or restart the client |
| No `ratchet` in the client | Restart the client completely. Check that the file is valid JSON: a missing comma hides every server |
| `Port 8081 is already in use` (or 8080) | Another Ratchet or another program has it. Close it, or set `MCP_PORT` or `PORT`, and use the new port in the entry |
| The server is not found over stdio | Use full paths, with `/` on Windows. Run the same command in a terminal: it must wait without an error |
| The server takes too long over stdio | Raise the client's start time limit, or use HTTP |
| Other parts than on the page | A client passes on few of your variables. Put `RATCHET_HOME` or `PARTS_DIR` into the entry's `env`, or `RATCHET_HOME` into `.env` |
| Every tool twice | Two entries, for example the bundle and the config file. Remove one |
| "Refused: this server only answers requests from this computer." | Use `http://127.0.0.1:8081/mcp` exactly |

More: [troubleshooting](docs/reference.md#troubleshooting).

## What leaves your PC

The server listens on 127.0.0.1 only. Your STEP files and results stay on your PC. What the AI reads through Ratchet (face list, pictures, setup, results) goes to its provider, as anything in your chat does.

## Use it

Say **analyse my bracket** and give the STEP or IGES file.

1. **Rules.** The AI calls `get_workflow` for the steps and the setup format. For anything but a plain static analysis it reads that chapter too.
2. **File.** `import_step(path)` reads it from your disk and lists its faces at once. `create_upload` gives a link that works once, for 1 hour and up to 50 MB; the CAD bridges use it.
3. **Faces.** `inspect_part` lists them with ids and areas and returns a labelled picture.
4. **Setup.** The AI proposes material, supports, loads and mesh size and asks you in the chat. Your answers are kept as Questions; while the part's page is open you answer there with a click. To change your mind, say so: `record_answer` with `replace=true` reopens the newest answer.
5. **Check.** `submit_job` starts it, `job_status` reports it, `cancel_job` stops it. A new job replaces the part's earlier result, and is refused while one is queued or running. One analysis per part: a static and a vibration check of the same shape are separate parts.
6. **Results.** `job_results` returns the safety factor, convergence, equilibrium check, pictures and a link to the part's page.

Prompts to copy for design loops, assemblies, heat, vibration and more: [docs/workflows.md](docs/workflows.md).

## Who may change what

- **Dimensions and direct edits** (`update_part`, `edit_step`): the AI does not ask first. You see each change with its reason and can undo it.
- **CAD scripts:** a script is a program that runs on your PC with your rights. Ratchet refuses scripts that import anything but build123d and math modules or that read, write or start something, but this is a check of the text, not a locked room. The first script of a part therefore waits for your yes, on the open page or in the chat. Later versions for the same part run without asking.
- **Loads, supports, material and limits** (such as the needed safety factor)**:** a change of a saved setup waits for you. With the part's page open, only your click there counts. With no page open, the AI asks in the chat and sends the change again with `confirm`; the log marks it as confirmed in the chat.
- Every tool reply about a part ends with what you changed on it since the AI's last call.

## More than one body, and other work

- **Several bodies:** put all solids in one STEP file, or add up to 5 files with `add_mating_part(part_id, NAME)` (NAME in capitals). Export each in place, in the same frame as the part, or the faces will not line up.
- **Joints between them** (`connections`): `bonded` is glued, `contact` presses but can open and slide, `bolt` is preloaded and clamps, `pin` goes through aligned holes and carries shear. For vibration and motion over time a `preload` step closes contact, bolts and pins first; buckling takes none of them. Each body can have its own `criteria`, and then gets its own safety factor.
- **Bolts and fillet welds that hold the part** (`"bolts"`, `"welds"` in a static setup): load on the bolt, tension and shear together, separation, slip, and stress in the weld throat. The formulas and assumptions are in the result. Bearing at the hole, thread stripping, prying and fatigue are not checked.
- **Lighter part,** after a finished static job: `optimize_size` changes the dimensions. `optimize_topology` removes material, rebuilds a part that can be made, solves it again, checks it for the process and exports it.
- **Making it:** `check_dfm` checks the shape against a process. `export_part` writes STEP, IGES, STL, 3MF, BREP, a drawing (PDF, DXF) and rebuild scripts for Fusion, Onshape, SOLIDWORKS and FreeCAD. `manufacturing_options` lists processes and vendors with the [referral disclosure](README.md#manufacturing-referrals).
- **Materials:** `"material": {"name": "6061-T6"}` fills the numbers from the library; numbers you give win. Some values are marked not fully verified, and printed values change with printer and settings. `save_material` and `delete_material` first show what they would do and act only with `confirmed=true`. Parts that use a material keep the numbers they were given. A brittle one (`"brittle": true` with `Sut_MPa` and `Suc_MPa`, or cast iron from the library) is judged by its largest tension and compression, not by yield.
- **3D-printed parts:** `"fdm": {"build_dir": [0, 0, 1], "sf_required": 1.5}` in a static setup adds the safety factor across the layers and the strongest print direction.
- **Thin sheet:** `"shell": {"faces": [...], "thickness_mm": t}`, for static, natural frequencies and buckling.
- **Tube frames and trusses:** `create_upload(name)` gives a part_id, then `solve_frame(name, setup, part_id=part_id)`. Beam theory only: joints, welds and local tube-wall buckling are not checked.
- **All other analyses:** ask for them by name. [docs/analyses.md](docs/analyses.md) says what each one takes, gives and leaves out; [CONTRACT.md](CONTRACT.md) has the setup keys. Setup strings that start with `=` are refused over MCP.

## Tools

- **Setup:** `get_workflow` (and `get_workflow("heat")` or 15 other chapters), `status`, `list_parts`, `get_setup`, `create_upload`, `import_step`, `add_mating_part`, `inspect_part`, `get_dimensions`, `list_materials`, `save_material`, `delete_material`
- **Shape:** `edit_step` (move a flat face, change a round hole or the radius of a rounded edge), `create_part` (a new part from a build123d script), `rebuild_part` (an uploaded part as a script; taken only when volume, bounding box and faces match), `update_part` (a new dimension or STEP file, with a stress preview in seconds)
- **Checks:** `submit_job`, `job_status`, `job_results`, `cancel_job`, `solve_frame`, `hand_calc`, `optimize_size`, `optimize_topology`, `split_assembly` (each part of a solved assembly becomes a part of its own that keeps the joint forces, ready to be optimized alone)
- **Making and files:** `get_dfm_rules`, `check_dfm`, `export_part`, `export_results` (solver input, ParaView file, CSV tables), `manufacturing_options`
- **Talking to you:** `ask_question`, `record_answer`, `get_answers`, `get_notes`, `reply_to_note`, `mark_face`, `set_status`, `show_concepts` (1 to 8 sketches, SVG up to 200 KB each)
- **Prompts:** `design_part(description, process, material)`, `analyse_part(part_id, goal)`, `dfm_audit(part_id, process)`, `assembly_check(part_id, goal)`, `topology_optimization(part_id, process, volume_fraction)`, `multiphysics_check(part_id, concern)`, `design_iteration(part_id, target)`
- **Resources:** `ratchet://guide/{chapter}` (one chapter of the setup guide, as `get_workflow` gives it), `ratchet://dfm/index`, `ratchet://dfm/{process}`, `ratchet://workflow/design-loop`, `ratchet://examples/index`, `ratchet://examples/{name}` (4 checked `setup.json` templates)

## CAD bridges

They let the AI read and change the part open in your CAD program.

- [bridge/README.md](bridge/README.md): SOLIDWORKS on Windows, tried on SOLIDWORKS 2026.
- [bridge-onshape/README.md](bridge-onshape/README.md): Onshape, built, not tried on a real account. Your API keys stay on your PC; a free Onshape account can make documents public.

## MCP Registry and the .mcpb bundle

Ratchet is in the official MCP Registry as `io.github.ratchet-design/ratchet` (`server.json`). The listed package is `ratchet.mcpb`, the bundle for [Claude Desktop](#claude-desktop) (source in `mcpb/`).

Rebuild it with `npx @anthropic-ai/mcpb pack mcpb ratchet.mcpb`, then put the file's sha256 in `server.json` (`fileSha256`). Test it with `node mcpb/test/test_bridge.mjs`.
