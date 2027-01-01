# Reference: settings, programs, troubleshooting

For a source install and for special setups. Start at the [README](../README.md).

## Start from source

[Install pixi](https://pixi.sh):

    winget install prefix-dev.pixi                  # Windows
    brew install pixi                               # macOS
    curl -fsSL https://pixi.sh/install.sh | bash    # Linux and macOS

Clone and install as in the [README](../README.md#from-source). Platforms in `pixi.toml`: win-64, linux-64, osx-64, osx-arm64. The tests run on Windows and Linux; macOS is not tested. Linux needs glibc 2.34 or newer and the desktop's OpenGL driver for the 3D view.

    pixi run start                        # the page and the MCP server; closing the window or Ctrl+C stops both
    pixi run start --browser              # the page in your web browser
    pixi run python console/server.py     # the page alone
    pixi run python mcp_server.py         # the MCP server alone, over HTTP
    pixi run mcp-stdio                    # the MCP server over stdio, for clients that start it

Run the engine on one part folder by hand, on a copy so the repository stays clean:

    pixi run python engine.py <part_dir> [full|faces|coarse|check]

## Ratchet Solver and Ratchet Mesher

The installer brings both. From source, `pixi run native` builds them into `native/`. Ratchet uses them by itself and takes CalculiX or Gmsh for what they cannot do; the report says which program ran, and why. It looks for each in this order: the variable `RATCHET_EXTERNAL_SOLVER` or `RATCHET_EXTERNAL_MESHER`, a manifest in the solver folder (a build of your own), then `native/`.

Speed of the Ratchet Solver against CalculiX with Intel MKL PARDISO, measured on 2026-12-24 on a cloud computer with 4 processors. Solver time only: a whole check also meshes, draws pictures and writes the report, so it gains less. Most models had 32,000 to 50,000 nodes. In two more examples CalculiX stopped with an error.

| Analysis | Examples | Ratchet Solver | CalculiX | Times faster | Middle value |
|---|---|---|---|---|---|
| Static | 16 | 0.08 to 0.36 s | 5 to 18 s | 40 to 131 | 58 |
| Contact, friction, bolts, bonded | 13 | 0.10 to 21 s | 5 to 1,820 s | 41 to 477 | 131 |
| Yielding, large movement, rubber, motion | 10 | 0.48 to 2.4 s | 37 to 774 s | 44 to 500 | 235 |
| Heat | 5 | 0.07 to 1.1 s | 3 to 182 s | 36 to 169 | 51 |
| Frequencies, vibration, buckling | 14 | 0.30 to 1.7 s | 5 to 26 s | 12 to 29 | 22 |
| Thin sheets | 4 | 0.85 to 2.0 s | 12 to 20 s | 7 to 14 | 12 |

**Faster CalculiX** (Windows and Linux on x86-64). `pixi run fast-solver` builds CalculiX with Intel MKL PARDISO on your own PC, once. It downloads the compiler and MKL and needs no admin rights ([solver/mkl/README.md](../solver/mkl/README.md)). It is not shipped, because of Intel's license. Ratchet then uses it wherever CalculiX runs: on one test part it solved about 2.4x faster (measured on Windows), with results matching to the last digits.

## Where data lives

Your data is in `~/RatchetDesign`, the parts in its `parts` folder. The `parts/` folder inside the program holds test parts, which the app does not read. Cores, memory limit, time limit and more are on the page under **⋯**, **Settings**. Variables:

| Variable | Default | Purpose |
|---|---|---|
| `RATCHET_HOME` * | `~/RatchetDesign` | Data folder |
| `PARTS_DIR` | `<data home>/parts` | Parts folder |
| `PORT` * | 8080 | Port of the page |
| `MCP_PORT` * | 8081 | MCP server port |
| `RUN_TIME_LIMIT_MIN` * | 60 | Wall-clock limit for one run, in minutes |
| `RATCHET_CORES` * | the physical cores | Processor cores a run may use |
| `RATCHET_MEMORY_GB` * | all | Memory a run may use, in GB |
| `RATCHET_NOTIFY` * | on | Message when a check over 30 seconds is done (`off` stops it) |
| `MAX_NODES` | 0 (no cap) | Node cap for the mesh |
| `RATCHET_NO_UPDATE_CHECK` | unset | `1` skips the update check |
| `RATCHET_CCX` * | your MKL build if built, else `ccx` on PATH | Another CalculiX binary |
| `RATCHET_SOLVER_DIR` | `<data home>/solver` | Solver folder: your own builds (CalculiX with MKL, or a manifest of a solver or mesher) |
| `RATCHET_EXTERNAL_SOLVER` * | `<solver folder>/external.json`, then `native/external.json` | Manifest of the solver program ([CONTRACT.md](../CONTRACT.md), Solvers), or `off` to always use CalculiX |
| `RATCHET_GPU` | the switch on the Settings page: `off`, or `auto` when it is on | The GPU program of that solver (experimental), when it has one: `auto` (large models: linear static, buckling, large deflection, heat, vibration), `force` (these at any size) or `off` |
| `RATCHET_GPU_MIN_DOF` * | by analysis: `2500000` linear static and heat, `1000000` buckling, `900000` large deflection, `600000` vibration | From how many unknowns (3 for each mesh node, 1 for heat) `auto` uses the GPU; a value here holds for every analysis |
| `RATCHET_EXTERNAL_MESHER` * | `<solver folder>/external-mesher.json`, then `native/external-mesher.json` | Manifest of the mesher program (CONTRACT.md, Meshers), or `off` to always use Gmsh |
| `RATCHET_GO_BASE` | `https://ratchetdesign.com/go` | Base of the vendor links |
| `ENGINE_LOCK` | `<data home>/engine.lock` | Engine lock file (a `.run` file sits beside it) |
| `CONSOLE_PORT` | the page's `PORT` | Port of the page in the links the MCP server returns |
| `CONSOLE_URL` | `http://127.0.0.1:<CONSOLE_PORT>` | Address of the page in those links (set by `ratchet.py`) |
| `MCP_URL` | `http://127.0.0.1:<MCP_PORT>` | MCP server address the page shows (set by `ratchet.py`) |

Those with * can also stand in a `.env` file next to `ratchet.py` (copy `.env.example`). Every Ratchet program reads it; a real environment variable wins. Both servers listen on 127.0.0.1 only; the address cannot be changed.

## Update a source install

**Update Ratchet to** in the **⋯** menu fetches the release tags from `origin` and checks out `v<latest>`. It refuses while a check or AI run is going, when the folder is not a git checkout, or when you changed Ratchet's files. Afterwards both servers start again by themselves. If `pixi.lock` changed, close Ratchet and run `pixi run start` again. Restart your AI client if it starts Ratchet over stdio.

## Troubleshooting

- **A missing `.so` file** (for example `libGL.so.1`): run `pixi install` again, or the installer for an installed copy. The 3D view also needs the desktop's OpenGL driver (`libgl1-mesa-dri` on Debian and Ubuntu, `mesa-dri-drivers` on Fedora).
- **`Port 8080 is already in use`, or 8081:** another program uses it. Stop it, or set `PORT` or `MCP_PORT` to a free port.
- **Your AI client cannot connect to `http://127.0.0.1:8081/mcp`:** start Ratchet first and keep it running, then start the client. A client connected with **Connect your AI to Ratchet** starts its own server and does not need this.
- **Claude.ai custom connectors or ChatGPT cannot connect:** they cannot reach a server on 127.0.0.1. Use a client on your PC.
- **"Refused: this server only answers requests from this computer."**: the `Host` or `Origin` header was not `localhost`, `127.0.0.1` or `[::1]` on the server's port. Use `http://127.0.0.1:8081/mcp` as given.
- **"a job is already ... for this part (one at a time)":** wait for the job, or stop it with `cancel_job`.
- **The update answers 409 or 502:** 409 names what is in the way, see [Update a source install](#update-a-source-install). 502 means `git fetch` or the checkout failed; the message holds git's last error line.
- **The engine exits with 5:** `setup.json` is invalid or `cad/part.py` is missing. Fix the setup, then run again.

## Uninstall a source install

1. Close Ratchet.
2. Remove the MCP entry from your AI client. Claude Code: `claude mcp remove ratchet`. Claude Desktop and Antigravity: delete the `ratchet` entry under `mcpServers` in the file named in [MCP.md](../MCP.md). Codex: delete the `[mcp_servers.ratchet]` block in `~/.codex/config.toml`. Remove the `ratchet.mcpb` extension in Claude Desktop if you installed it.
3. Delete the clone folder (`ratchet/`). The environment (`.pixi/`) and your `.env` are inside it.
4. **This deletes your parts, results and reports, so copy out what you want to keep first.** Delete `~/RatchetDesign`, or the folders that `RATCHET_HOME` and `PARTS_DIR` point to.
5. Remove pixi too if you use it for nothing else: [pixi.sh](https://pixi.sh).

## Files

| File | Role | Run |
|---|---|---|
| `engine.py` | CAD, mesh, solve on two meshes, probes, checks, safety factor, `results.json`, `report.md` | `python engine.py <part_dir> [full\|faces\|coarse\|check]` |
| `record.py` | The calculation record in `report.md` | used by the engine |
| `viz.py` | 3D view data for the page (`viz/<tag>.json`), after each mesh level; a failure is logged, never fatal | `python viz.py <part_dir> [tag] [--step name]` |
| `pics.py` | Report pictures (`pics/fine-<field>.png`) from `viz/fine.json` | `python pics.py <part_dir> [tag]` |
| `console/server.py` | Ratchet Studio: the local web server for the pages | `python console/server.py` |
| `mcp_server.py` | MCP server (streamable HTTP on loopback, or `--stdio`) | `python mcp_server.py [--stdio]` |
| `vibration.py` | Preload step, harmonic, random and shock response | used by the engine |
| `thermal.py` | Heat and thermal stress | used by the engine |
| `nonlinear.py` | Plasticity, large deflection, rubber, orthotropic materials, motion over time | used by the engine |
| `fatigue.py` | Fatigue checks against the static results | used by the engine |
| `margin.py` | The rule for a part that is safe, or too weak, by a wide margin although its highest stress has not settled | used by the engine |
| `connections.py` | Joints between bodies: `bonded`, `contact`, `bolt`, `pin` | used by setups with `mating_parts` |
| `joints.py` | Bolts and fillet welds by hand formulas | `submit_job`, `job_results` |
| `strength.py` | Failure rules of brittle and of fibre materials in place of yield | `submit_job` |
| `fdm.py` | 3D-printed parts: safety factor across the layers, strongest print direction | used by static setups with `fdm` |
| `frame.py` | Tube frames and trusses (beam theory, member forces, buckling) | used by `solve_frame` |
| `size.py` | Size optimizer: searches `cad/params.json` on coarse runs, then confirms with a full run (`optimize/size.json`) | `python size.py <part_dir>` |
| `topo.py` | Topology optimizer (BESO, compliance at a target volume fraction) | `python topo.py <part_dir>` |
| `recon.py` | Rebuilds the topology result as a parametric `cad/part.py` that can be made | `python recon.py <part_dir>` |
| `dfm.py` | Manufacturing process, its limits and the geometry check (`dfm.json`, `report.md`) | `python dfm.py <part_dir>` |
| `export.py` | CAD exports (STEP, IGES, STL, 3MF, BREP, DXF) to `export/`. Rebuild scripts are written when you name the targets | `python export.py <part_dir> [targets...]` |
| `materials.py` | Material library with the source of each number | `list_materials` |
| `mymaterials.py` | Your own materials (`materials.json` in the data folder) | `save_material`, `delete_material` |
| `changes.py` | Says in words what changed between two setups | used by the history and undo |
| `referrals.py` | Vendor links and the referral disclosure | used by the page and `manufacturing_options` |
| `solvers.py`, `meshers.py` | Choose and run the Ratchet Solver or CalculiX, the Ratchet Mesher or Gmsh | used by the engine |
| `contract.py` | Data folder, parts folder, version and shared constants | imported by all |
| `oskit.py` | Engine lock and process helpers | imported by the engine |

## Exit codes

- Engine: 0 pass; 1 a check, the safety factor or convergence failed; 2 tool failure (CAD script, gmsh, ccx, parse); 5 invalid `setup.json` or missing `cad/part.py`.
- Size: 0 confirmed; 1 nothing confirmed; 2 tool failure; 5 invalid `optimize` block. Topology: 0 converged; 1 stopped at max_iter (outputs written); 2 tool failure; 5 invalid `topology` block.
- Recon: 0 ok; 2 tool failure; 5 missing or invalid topo input. DFM: 0 clean; 1 Hard Rule violation; 2 tool failure; 5 invalid input. Export: 0 ok; 1 IR rebuild mismatch (no native scripts written); 2 tool or re-import failure; 5 invalid input or IR.
- `tests/test_engine.py`: 0 all pass, 1 any failure.
- Page server (`console/server.py`): 75 after an applied update, so `ratchet.py` starts both servers again (any other exit stops Ratchet).
