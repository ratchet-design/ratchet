# Ratchet Design
[![tests](https://github.com/ratchet-design/ratchet/actions/workflows/test.yml/badge.svg)](https://github.com/ratchet-design/ratchet/actions/workflows/test.yml)
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-boettchergarron-ship-it-ratchet-1dc30b9d/badge.svg)](https://www.tensorblock.co/mcp/servers/github-boettchergarron-ship-it-ratchet-1dc30b9d)

Ratchet is a free, open-source FEA program for your PC, with its own solver and mesher. It shows where a part is stressed and helps you make it lighter. Give it a STEP or IGES file, a material, supports and loads. It returns a safety factor, stress pictures and a report: Pass, Fail or Not proven.

1. [Install it](#install) on Windows or Linux.
2. Press **Open the example**, or **Open file** for your own part.
3. Click the faces that are held and loaded, then **Check**. Your own AI can do these steps too, over MCP.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/page-results-dark.png">
  <img src="docs/page-results-light.png" alt="Ratchet Studio, Results: the example rocker arm coloured by von Mises stress, peak 268 MPa, safety factor 1.62, Pass">
</picture>

No account, no cloud, no API key. [Website](https://ratchetdesign.com) · [60-second video](https://www.youtube.com/watch?v=FcLouZ_PkVA) (older screens) · [Changelog](CHANGELOG.md)

**A screening estimate, not a certified analysis or an engineer's sign-off.** Not for safety-critical parts: brakes, steering, climbing, lifting, pressure vessels, medical, aircraft. See [Limits and disclaimer](#limits-and-disclaimer).

## Install

Get the installer from the [latest release](https://github.com/ratchet-design/ratchet/releases/latest). The Ratchet Solver and the Ratchet Mesher are in it (93 MB on Windows, 185 MB on Linux). It downloads the other packages once: about 500 MB on Windows, 630 MB on Linux. Both need an x86-64 processor.

**Windows.** Run `Ratchet-Setup-<version>.exe`. It needs no administrator rights and takes about 2.1 GB in `%LOCALAPPDATA%\Programs\Ratchet`. The setup is not signed, so Windows shows "Windows protected your PC": click **More info**, then **Run anyway**. A PC with Smart App Control turned on blocks it.

**Linux.** Needs glibc 2.34 or newer (Ubuntu 22.04, Debian 12, Fedora 35, RHEL 9 or later) and 4 GB free. Extract `Ratchet-<version>-linux-x86_64.tar.gz`, right-click **Install Ratchet**, choose **Run as a Program**. No root; it takes about 2.7 GB in `~/.local/share/ratchet`. If its own window cannot open, Ratchet opens in your web browser. Tried on Ubuntu 24.04 (Xfce, virtual screen) and Fedora 45 (container). Not tried: Wayland, a real Linux PC.

**Update.** The list of parts and the **⋯** menu of a part's page show a newer version. Download the new installer and run it over the old one. Your parts and settings stay.

**Uninstall.** Windows: Settings, Apps, **Ratchet**. Linux: **Uninstall Ratchet** in the applications menu. Your parts in `~/RatchetDesign` stay. Remove the `ratchet` entry from your AI client yourself if it is still there.

### From source

For development, or to try macOS (untested). Install [pixi](https://pixi.sh) 0.85 or newer (`pixi self-update` updates an older one), then:

    git clone https://github.com/ratchet-design/ratchet
    cd ratchet
    pixi install
    pixi run native    # builds the Ratchet Solver and the Ratchet Mesher into native/
    pixi run check     # prints "imports ok"
    pixi run start     # the page on http://localhost:8080, the MCP server on http://127.0.0.1:8081/mcp

You can leave out `pixi run native`: CalculiX and Gmsh then do all the work, only slower. It fetches its own compiler.

`pixi run start --browser` uses your web browser instead of the Ratchet window. Settings, single programs, troubleshooting and removal: [docs/reference.md](docs/reference.md).

## The page

- **Setup.** Click a face to add a support, load, joint or bolt. For static stress, live numbers follow while you drag; a `~` marks one that is not checked yet. **Check** solves two meshes and gives the verdict. **All examples** has small parts with their textbook answers.
- **Results.** Stress, safety factor and deflection on the part.
  - **Section** shows the stress inside, and the force, shear, bending and twist through the cut. Bolts and pins are not counted.
  - **Probe** reads a point, a whole face (highest, mean, lowest) or the curve along an edge or a line between two points, with a CSV file.
  - **Colours** takes your own ends of the scale, shows only what lies above a value, and labels the lowest value.
  - **Compare** puts two steps of the history side by side.
- **Make.** Manufacturing check, STEP file, drawing, shop files, report, and shops that make the part.

You can change the shape without a CAD program: move a flat face, change a round hole or the radius of a rounded edge. Under **Optimize**, **Make it lighter** searches the sizes and **Topology optimization** cuts material away. **Find any setting** (Ctrl+K) finds the rest.

## Connect your AI

An AI is optional. You bring your own: your AI client calls Ratchet's tools under your plan, and your PC solves.

- **Installed:** start **Connect your AI to Ratchet** and click Claude Desktop, Claude Code, Codex, Cursor, VS Code or Antigravity. It adds one entry to that client's settings and saves a copy of the file first. From source: `pixi run python connect_ai.py`; with `show` it prints the entry for any other MCP app.
- **Any other client, from source, or by hand:** [MCP.md](MCP.md) has the entry to copy for Claude Desktop (also as a one-click bundle), Claude Code, Codex, Cursor (now Grok Build), VS Code with GitHub Copilot, Antigravity, Windsurf (now Devin Desktop) and Cline, and a check that it works. Only the Claude entries have been tried with the real programs; the others follow their documentation.
- **On a part's page:** **Your AI** at the right runs Claude Code or Codex in a terminal, only in Ratchet's own window ([how it is secured](docs/terminal-security.md)). [What the AI may change](MCP.md#who-may-change-what).

With Ratchet open, Claude Code needs one command:

    claude mcp add --scope user --transport http ratchet http://127.0.0.1:8081/mcp

Claude.ai custom connectors and ChatGPT on the web cannot reach a server on your PC.

Then say "analyse my bracket" and give the STEP file, the material and the loads. To try it without a file of your own, paste this with your path:

> Analyse the sample part at `<path to Ratchet>/console/static/sample-block.step`. Material 6061-T6. Hold the end face at x = 0 (face 1) fixed. Put a 100 N load pointing down (-z) on the other end face, at x = 200 (face 2). I need a safety factor of 2.0 or better.

**Without a window.** Ratchet need not be open. An AI, or a program of your own, can start `mcp_server.py --stdio` itself ([the command](MCP.md#the-stdio-command)). It then imports the part, runs the check and gets the numbers, the report and the stress pictures as PNG files, with no window and no browser. The pictures come from fixed viewpoints.

More prompts to copy, for lighter parts, assemblies, manufacturing checks, heat, vibration and CAD loops: [docs/workflows.md](docs/workflows.md). Clients that show MCP prompts also list seven of Ratchet's own: `design_part`, `analyse_part`, `dfm_audit`, `assembly_check`, `topology_optimization`, `multiphysics_check` and `design_iteration`. The setup guide is there as the resource `ratchet://guide/{chapter}`.

### Built-in Ratchet AI (Coming Soon)

Not in 1.0. Connect your own AI as above, or use Ratchet without one.

## Analyses

The Ratchet Solver does most of them, CalculiX the rest; the report says which one ran. [docs/analyses.md](docs/analyses.md) says what each one takes, gives and leaves out. A setup that asks for something that is not built is refused with the reason.

| Analysis | Textbook cases | Largest difference |
|---|---|---|
| Static: loads and supports | 17 | 0.85 % |
| Contact (flat blocks, Hertz) | 3 | 1.57 % |
| Friction | 3 | 0.51 % |
| Preloaded bolts | 3 | 0.16 % |
| Natural frequencies | 6 | 1.31 % |
| Frequencies of a preloaded part | 4 | 0.54 % |
| Buckling | 5 | 1.44 % |
| Harmonic response | 4 | 0.48 % |
| Random vibration | 3 | 0.35 % |
| Shock spectrum | 4 | 0.47 % |
| Heat, steady and over time | 8 | 0.46 % |
| Thermal stress | 4 | 0.23 % |
| Properties that change with temperature | 4 | 0.89 % |
| Plasticity | 4 | 6.82 % |
| Reversing loads with plasticity | 3 | 2.88 % |
| Large deflection | 4 | 0.73 % |
| Rubber | 12 | 0.01 % |
| Orthotropic material | 6 | 0.54 % |
| Motion over time | 4 | 0.77 % |
| Thin shells | 3 | 0.84 % |
| Tube frames | 3 | 0.41 % |
| Fatigue | none | not validated |
| Topology optimization | none | no textbook figure |

From one run of all 107 cases with CalculiX on 2026-12-25; [every value and its source](docs/textbook-cases.md). A second set, [BENCH.md](BENCH.md), has 50 cases with NAFEMS among them: 94 checks, all within tolerance, worst error 2.32 % (2026-12-25). These are simple shapes with known answers. They show that the program computes them, not that your setup is right.

## CAD programs

| CAD | What works | State |
|---|---|---|
| SOLIDWORKS (Windows) | take the open part, change its dimensions from Ratchet; rebuild script | tried on SOLIDWORKS 2026 |
| FreeCAD | rebuild script | tried in FreeCAD 26.3 |
| Onshape | take a Part Studio, change its dimensions; rebuild script | built, not tried on a real account |
| Fusion 360 | rebuild script | untested |

On the page: **From CAD** in the parts list. For your AI: [bridge/](bridge/README.md) (SOLIDWORKS) and [bridge-onshape/](bridge-onshape/README.md). Onshape needs your own API keys, and a free Onshape account can make documents public.

## Worked example

The aluminium (7075-T6) bell-crank on [ratchetdesign.com](https://ratchetdesign.com): 2,500 N and 3,167 N on two bores, a fixed pivot ring, safety factor 2.0 or better.

| Part | Mass | Safety factor | CNC rule violations |
|---|---|---|---|
| Original | 297 g | 7.43 | |
| After the size optimizer | 150 g | | 15 |
| Pockets redesigned by the AI, Ratchet 0.1.0 | 211 g | 2.01; Ratchet 1.0 finds 1.98, a Fail | |
| Final, web 2.1 mm and rib 2.7 mm | 214 g (28 % lighter) | 2.09 | 0 |

The final part peaks at 229 MPa against 480 MPa yield. From the coarse to the fine mesh (69,408 nodes) the peak stress changed 3.5 % and the deflection 0.6 %; the limit set for this part is 5 % for both (without a setting it is 2 % for the stress). One demo part, not a guarantee for yours.

## Questions

**Is it really free?** Yes, all of it: the app, the solver and the mesher. GPL-3.0-or-later, no sign-up, no run limit. It earns from optional [manufacturing referrals](#manufacturing-referrals), which do not change your price or results.

**What can it not do?** No fluid flow, no radiation, no crash or explicit dynamics, no creep, no crack growth, no cyclic symmetry, no sheet-metal forming, no fatigue you can rely on without testing. Results are only as good as the loads, material and supports you give. Printed parts are not isotropic.

**How does it compare with commercial FEA?** There is no side-by-side comparison yet.

**What does my PC need?** Windows or Linux on x86-64, CPU only. Big meshes need memory and time. STEP and IGES files may be in mm or inches.

**What leaves my PC?** Parts, meshes, results and reports stay in `~/RatchetDesign`. Both servers listen on 127.0.0.1 only, and there are no analytics. These things go out:

- What your AI reads through Ratchet (face list, pictures, setup, results) goes to its provider, under your plan and its terms.
- The update check fetches a version number from `https://ratchetdesign.com/version.json` and sends no part data. `RATCHET_NO_UPDATE_CHECK=1` turns it off.
- A click on a vendor link goes through `ratchetdesign.com/go` with the vendor and the process name.
- The installer downloads the packages from their publishers. From source, **Update Ratchet** fetches from GitHub.
- The Onshape link talks to Onshape with your keys.

**Where do I ask or report a bug?** [GitHub Issues](https://github.com/ratchet-design/ratchet/issues), as [CONTRIBUTING.md](CONTRIBUTING.md#report-a-bug) says. Security problems: [privately](https://github.com/ratchet-design/ratchet/security/advisories/new), not in an issue. More answers: [ratchetdesign.com/faq](https://ratchetdesign.com/faq.html).

## Manufacturing referrals

Affiliate disclosure: Ratchet earns its keep from manufacturing referrals. Vendor links on the page and in the MCP server go through `https://ratchetdesign.com/go/<vendor>?process=<slug>` (`referrals.py`), which redirects to the vendor and may earn a referral fee. The link carries only the vendor and the short process name. The site counts those clicks by vendor, process and month, with no cookies and no personal data ([disclosures](https://ratchetdesign.com/disclosures.html)). The vendors are OSH Cut, SendCutSend, Xometry, Craftcloud, eMachineShop, JLC3DP, PCBWay and Ponoko. Every list shows this disclosure:

> Ratchet may earn a referral fee if you order through these links. Your order, price and contract are with the manufacturer.

The vendors are not endorsements, and you can order from any manufacturer. `RATCHET_GO_BASE` only points the links elsewhere; there is no switch that turns them off.

## Limits and disclaimer

Ratchet gives unverified screening estimates for engineering use, with no warranty (GPL-3.0 sections 15 and 16). It is not a substitute for a qualified engineer or for any analysis that a code, a standard or a contract requires. You are responsible for the loads, supports and material data, and for reviewing every setup an AI assistant writes. Each analysis has the limits listed in [docs/analyses.md](docs/analyses.md). The textbook cases show that it matches known answers on simple shapes; that is not a certification.

## For developers

| Folder | What |
|---|---|
| top folder | the app: engine, MCP server, CAD with build123d |
| `console/` | Ratchet Studio, the local web page |
| `fastsolve/` | the Ratchet Solver, C++ ([README](fastsolve/README.md)) |
| `fastmesh/` | the Ratchet Mesher, C++ and Python ([README](fastmesh/README.md)) |
| `native/` | both, built by `pixi run native` or brought by the installer; not in git |
| `docs/`, `guide/` | the manual, and the chapters your AI reads |
| `bridge/`, `bridge-onshape/` | links to SOLIDWORKS and Onshape |
| `examples/`, `tests/` | small parts with textbook answers, and the tests |

CalculiX and Gmsh take over what the Ratchet Solver and the Ratchet Mesher cannot do, and the results are compared with them. The programs share only the part folder, as [CONTRACT.md](CONTRACT.md) specifies. Files, settings and exit codes: [docs/reference.md](docs/reference.md). Tests and pull requests: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Copyright (C) 2026 Garron Boettcher. The app, the Ratchet Solver and the Ratchet Mesher are free software under the GNU General Public License, version 3 or later (GPL-3.0-or-later); see [LICENSE](LICENSE). Software of others: [THIRD-PARTY.md](THIRD-PARTY.md).
