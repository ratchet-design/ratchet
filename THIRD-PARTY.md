# Third-party software

Ratchet, the Ratchet Solver and the Ratchet Mesher are free software under GPL-3.0-or-later ([LICENSE](LICENSE)). They use the work of others, each under its own licence. All of these licences allow use together with GPL-3.0 code.

## Files of others in this repository

| What | Where | Licence | Text |
|---|---|---|---|
| three.js | `console/static/` | MIT | [three-LICENSE.txt](console/static/three-LICENSE.txt) |
| xterm.js, also its part that fits the window | `console/static/` | MIT | [xterm-LICENSE.txt](console/static/xterm-LICENSE.txt) |
| Barlow (font) | `console/static/`, `fonts/` | OFL-1.1 | [OFL-barlow.txt](fonts/OFL-barlow.txt) |
| Roboto Mono (font) | `console/static/` | OFL-1.1 | [OFL-roboto-mono.txt](console/static/OFL-roboto-mono.txt) |
| AMGCL | `fastsolve/third_party/amgcl/` | MIT | [LICENSE.md](fastsolve/third_party/amgcl/LICENSE.md) |

## Programs the app installs

pixi or the installer fetches these from their publishers. `pixi.lock` has every package with its exact version.

| What | Licence | Source |
|---|---|---|
| CalculiX | GPL-2.0-or-later | https://www.dhondt.de |
| Gmsh | GPL-2.0-or-later | https://gmsh.info |
| Open CASCADE Technology | LGPL-2.1 with exception | https://dev.opencascade.org |
| OCP (cadquery-ocp) | Apache-2.0 | https://github.com/CadQuery/OCP |
| build123d | Apache-2.0 | https://github.com/gumyr/build123d |
| Python | PSF-2.0 | https://www.python.org |
| NumPy | BSD-3-Clause | https://numpy.org |
| SciPy | BSD-3-Clause | https://scipy.org |
| Matplotlib | Matplotlib licence (PSF-based) | https://matplotlib.org |
| Shapely | BSD-3-Clause | https://github.com/shapely/shapely |
| psutil | BSD-3-Clause | https://github.com/giampaolo/psutil |
| Pillow | MIT-CMU | https://github.com/python-pillow/Pillow |
| MCP Python SDK | MIT | https://github.com/modelcontextprotocol/python-sdk |
| pywebview | BSD-3-Clause | https://github.com/r0x0r/pywebview |
| resvg-py | MIT | https://github.com/baseplate-admin/resvg-py |

The page shows this list with the versions you have under **⋯**, **Settings**, About.

## Solver and mesher

What goes into the two built programs (Eigen, the Boost headers, AMGCL, the GCC runtime, Open CASCADE and others) is listed in [fastsolve/THIRD_PARTY.md](fastsolve/THIRD_PARTY.md) and [fastmesh/THIRD_PARTY.md](fastmesh/THIRD_PARTY.md). An installed copy has the same notices in `native/THIRD-PARTY-NOTICES.txt` and the licence texts in `native/licenses/`.

`pixi run fast-solver` builds CalculiX with Intel MKL on your own PC. Intel's licence does not fit the GPL, so do not pass that build on.
