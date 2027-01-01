# Workflow cookbook

What to ask your AI, what to give it and what comes back. Connect it first: [MCP.md](../MCP.md). To work without an AI, go to [recipe 8](#8-without-an-ai-the-page-and-the-command-line).

| You want to | Recipe |
|---|---|
| Know if a part holds | [1. Sanity check](#1-sanity-check-of-a-step-iges-or-brep-file) |
| Make it lighter by changing dimensions | [2. Design loop](#2-design-loop-mass-against-safety-factor-and-deflection) |
| Find problems before you ask for a quote | [3. Manufacturing check](#3-manufacturing-check-before-a-quote) |
| Check bolted or touching parts | [4. Assembly](#4-assembly-bolts-contact-and-one-part-out-of-many) |
| Take material out where no load runs | [5. Topology optimization](#5-topology-optimization) |
| Check heat, vibration, buckling or yielding | [6. More physics](#6-heat-vibration-buckling-yielding) |
| Go back and forth with your CAD program | [7. CAD loops](#7-cad-loops) |

## Rules for every recipe

- **Give numbers:** material, what holds the part, each load with size and direction, and the safety factor you need. What you leave out, your AI asks.
- **Name faces by position:** "the end face at x = 200" or "the two 9 mm holes" is clear. Your AI lists the faces with ids and a labelled picture, so you can also say "face 12".
- **Give an absolute path** to the file. Units are mm, N, MPa, seconds and degrees C.
- **One analysis per part.** Ask for a second part from the same file when you want strength and vibration.
- **You confirm** a change of saved loads, supports, material or limits. [Who may change what](../MCP.md#who-may-change-what).
- **Read the verdict:** pass, fail, or not proven. Not proven means that the numbers still moved too much between the coarse and the fine mesh. Ask for a finer mesh before you trust them.

Results are a screening estimate, not a certification, and not for safety-critical parts.

The JSON below is the part of `setup.json` that matters for the recipe. Your AI writes it; it is here so that you can check it or write it yourself. All keys: [CONTRACT.md](../CONTRACT.md).

## 1. Sanity check of a STEP, IGES or BREP file

> Analyse `C:/work/bracket.step`. Material 6061-T6. The two 9 mm holes are fixed. 800 N pushes down (-z) on the top face. I need a safety factor of 2 against yield. Tell me the lowest safety factor, where it is, and how far the top face moves.

**What happens:** `import_step` reads the file and lists the faces, your AI asks what is missing, `submit_job` starts the check and `job_results` returns the answer.

**You get:** the safety factor and its place, the displacement, the change between two meshes, the support forces against the loads, pictures and a link to the part's page.

To try it without a part of your own, use `console/static/sample-block.step` in the Ratchet folder: 6061-T6, face 1 (x = 0) fixed, 100 N down on face 2 (x = 200), safety factor 2.

**Good second questions**

> Is the peak at a real corner or only at the clamped edge? Show me the stress without the area next to the support.

> Compare the result with a hand calculation of a cantilever.

> Which load would bring the safety factor to exactly 2?

A clamped edge or a sharp inside corner gives a stress that keeps rising as the mesh gets finer. Leave such a zone out only when you can say why; the report lists what was left out.

## 2. Design loop: mass against safety factor and deflection

You need a part with dimensions. There are three ways to one:

- **From a description:** your AI writes a build123d script with `create_part`.
- **From your STEP file:** `rebuild_part` redraws it as a script. It is accepted only when volume, bounding box and faces match the file.
- **From your CAD program:** see [recipe 7](#7-cad-loops).

> Design an L-bracket: 60 mm wide, both legs 80 mm long, two M8 clearance holes in the vertical leg. 1,200 N pulls down on the horizontal leg. Material 6061-T6, milled. Make the leg thickness and the inside radius dimensions that I can change. Then find the lightest version with a safety factor of at least 2 and at most 0.5 mm deflection at the tip.

The first script of a part waits for your yes, because it is a program that runs on your PC.

**Quick tries.** "Make the leg 6 mm thick" goes through `update_part` and gives a stress preview in seconds. The preview uses a coarse mesh: good for a comparison, never the final answer.

**The search.** `optimize_size` tries sizes on a coarse mesh, then runs the full check on the best one:

```json
{
  "params": { "t": [3, 8], "w": [30, 50] },
  "round": { "t": [3, 4, 5, 6, 8], "w": 0.5 },
  "objective": "mass",
  "runs": 12,
  "confirm": 2,
  "limits": [{ "probe": "tip_uz", "min": -0.5 }]
}
```

`round` keeps `t` to stock thicknesses and `w` to steps of 0.5 mm. `limits` holds a probe, here the tip moving down by at most 0.5 mm. The safety factor comes from the setup's `criteria`.

**You get:** the lightest dimensions that keep every limit, confirmed on the full mesh, the mass before and after, and each try.

**One change on a plain STEP file:** `edit_step` moves a flat face, changes a round hole or changes the radius of a rounded edge.

> Make the hole on face 7 10 mm wide and move face 3 inward by 2 mm. Check again.

## 3. Manufacturing check before a quote

> Check this part for 3-axis milling in 6061-T6. List each broken rule with the value, the limit, the place and the smallest change that fixes it. Do not change anything yet.

`check_dfm` takes seconds and needs no loads.

| You make it by | Process name | Say also |
|---|---|---|
| Milling | `cnc_3axis` | material |
| Turning, or turning with milling | `turning`, `mill_turn` | the axis of the part |
| Laser or waterjet | `profile_2d` | thickness |
| Bent sheet | `sheet_metal` | thickness, material |
| Filament printing | `am_fdm` | build direction, supports or not |
| Resin, powder or metal printing | `am_sla`, `am_sls`, `am_metal` | build direction |

> I print this in PETG, layers stacked along z, without supports. Which faces are a problem, and is another direction better?

**Strength across the layers.** A filament print is weaker between its layers. In a static setup this adds a safety factor for it, and the strongest print direction:

```json
{ "fdm": { "build_dir": [0, 0, 1], "sf_required": 1.5 } }
```

**Injection molding is not checked.** Ratchet has no rules for draft, sink marks, gates or even wall thickness. Use it for the strength of the molded shape, and let the molder check the rest:

> This part will be molded in ABS. Check its strength only: 50 N on the clip, safety factor 2. List what the molder must still check.

**Files for the quote**

> Export the STEP file and a drawing. General tolerance ISO 2768-m, finish Ra 3.2, the 5 mm holes are tapped M6. Then show me where it can be made.

`export_part` writes them and `manufacturing_options` lists vendors, with the [referral disclosure](../README.md#manufacturing-referrals). Read the drawing before you send it: it is an overview, and the STEP file is the master.

## 4. Assembly: bolts, contact, and one part out of many

**Give the bodies.** Best is one STEP file with all solids. Or import the main part and add up to 5 more with `add_mating_part`. Export every body in place, in the assembly's coordinates, or the faces will not line up.

> `C:/work/clamp.step` holds two steel plates and nothing else. They touch at z = 10 with friction 0.15. One M8 bolt goes through both, preloaded to 15,000 N, head on top, nut at the bottom. The lower plate is fixed at its left end. 2,000 N pulls the upper plate to the right. Does it slip or open, and what load does the bolt see?

| Joint | Use it for |
|---|---|
| `bonded` | glued or welded faces, or bodies you treat as one |
| `contact` | faces that press, slide and open |
| `bolt` | a preloaded bolt; it clamps and carries load along its axis only |
| `pin` | a pin through aligned holes that carries shear |

```json
{
  "connections": [
    { "name": "PLATES", "type": "contact", "a": "LOW", "b": "UP", "friction": 0.15 },
    { "name": "M8", "type": "bolt", "head": "HEAD", "thread": "NUT", "d_mm": 8, "preload_N": 15000 }
  ]
}
```

**You get:** stress and safety factor for each body, the force in each joint, and for a bolt its load, the pressure under the head, and whether the plates slip or come apart.

A bolt does not carry shear by itself. If the plates slip, raise the preload, or use a `pin`. For the bolt itself, name its size and class ("M8, class 8.8"): Ratchet then checks its proof load. Bearing at the hole, thread stripping, prying and bolt fatigue are not checked.

**Make one part of it lighter**

> The assembly holds. Split it and make the upper plate lighter with the forces it sees there.

`split_assembly` makes each body a part of its own that keeps its joint forces. Then use recipe 2 or 5. The forces are those of the old shape, so put the new shape back into the assembly and check once more.

To see a finished one, open the example `bolted-joint` on the page: 2,500 N preload and 2,000 N pull.

## 5. Topology optimization

Start from a full block that fills the allowed space, not from a finished bracket. Run a normal static check on it first; the optimizer uses the same loads.

> The block passed. Keep 40 % of the volume. The bolt bosses and the pad under the load stay solid. It will be waterjet cut from plate, so the shape must go straight through in z.

```json
{ "volume_fraction": 0.4, "keep": ["BOSSES", "PAD"], "extrude": "z" }
```

`optimize_topology` takes this and the process. The names in `keep` are regions of your setup.

| Process | What to know |
|---|---|
| `profile_2d` | one outline through the plate |
| `cnc_3axis`, `turning`, `mill_turn`, `sheet_metal` | must also have `extrude` |
| `am_fdm`, `am_sla`, `am_sls`, `am_metal` | free shape |

**You get**, from one job: the load paths, a smooth solid rebuilt from them, a new stress check of that solid, a manufacturing check, and the CAD files. Trust the new check, not the optimizer's own picture.

It works with static loads on solids. It does not take own weight, spinning loads, thin shells, plasticity or large deflection.

> Show the block and the new part side by side: mass, safety factor, deflection. Which rule did it break, if any?

## 6. Heat, vibration, buckling, yielding

Limits of each analysis: [analyses.md](analyses.md).

### Temperature

> The base of this heat sink takes 40 W. Air at 25 °C cools all fins, 25 W/m²K. Material 6061-T6. How hot does the base get? The limit is 85 °C.

```json
{
  "analysis": "thermal",
  "loads": [
    { "type": "heat_power", "region": "BASE", "power_W": 40 },
    { "type": "film", "region": "FINS", "h_W_m2K": 25, "sink_C": 25 }
  ],
  "criteria": { "T_max_C": 85 }
}
```

You choose the film value: still air is about 5 to 25 W/m²K. There is no radiation. To see it warm up, say how long; that adds `"time": {"end_s": 600, "dt_s": 5, "outputs": 20}` and `"thermal": {"initial_C": 25}`.

### Heat and stress together

> Same part, now held at both ends. It is free of stress at 20 °C. Does it yield when the base is at 85 °C?

This is the analysis `thermal_stress`. It takes heat and force loads in one run and needs the material's expansion. `"thermal": {"reference_C": 20}` is the temperature without stress. Modelled bolts are refused here.

### Natural frequencies

> A motor at 2,900 rpm sits on this bracket. Is any natural frequency within 20 % of its speed?

2,900 / 60 = 48.33 Hz, so:

```json
{
  "analysis": "modal",
  "modes": 6,
  "criteria": { "keep_away": [{ "hz": 48.33, "pct": 20 }] }
}
```

### Shaking and shock

| Say | Analysis | You get |
|---|---|---|
| "Shake the base with 1 g from 20 to 2,000 Hz, 2 % damping" | `harmonic` | the largest stress and motion over the range |
| "Random vibration with this spectrum: 20 Hz 0.01, 80 Hz 0.04, 350 Hz 0.04, 2,000 Hz 0.007 g²/Hz, along z" | `random` | RMS values, and the safety factor at 3 times the RMS stress |
| "Shock spectrum: 10 Hz 5 g, 100 Hz 50 g, 2,000 Hz 50 g, along z" | `shock` | combined peak values |

If the run warns that the modes hold less than 90 % of the mass, ask for more modes.

### Buckling

> This strut takes 5 kN in compression. How far is it from buckling? I need a factor of 3.

```json
{ "analysis": "buckle", "buckle": 4, "criteria": { "buckle_required": 3 } }
```

This is linear buckling of a perfect shape. A real part buckles earlier, so ask for a high factor. Contact, bolts, pins and remote loads are refused.

**Nonlinear.** For a slender or bent part, run a static check with large deflection and, if the metal can yield, plasticity:

> Run it as a static check with large deflection and plasticity, with a sideways load of 1 % on the middle. How much of the 5 kN does it carry?

If the part gives way, the run stops and says at which share of the load. It does not follow the part after that point: there is no arc-length method.

### Yielding and permanent bend

> Load the lever with 3 kN, then take the load off. How far does it stay bent? At most 2 % plastic strain.

```json
{
  "nonlinear": { "plasticity": true, "large_deflection": true },
  "steps": [
    { "name": "load", "loads": [{ "type": "force", "region": "TIP", "vector": [0, 0, -3000] }] },
    { "name": "off", "loads": [] }
  ],
  "criteria": { "plastic_strain_max": 0.02 }
}
```

The material needs a stress and strain curve; many metals in the library have one. These runs take much longer than a linear check.

## 7. CAD loops

There are three ways to loop, from any program:

1. **Your CAD program keeps the dimensions.** Change the model, save the STEP file again, and say: "New version at `C:/work/bracket.step`, check again." `update_part` takes the file and keeps loads and supports on the same faces. If it cannot match a face, it stops and says which.
2. **Ratchet keeps the dimensions.** Let your AI rebuild the STEP file as a script ([recipe 2](#2-design-loop-mass-against-safety-factor-and-deflection)), then take the finished part home with `export_part`.
3. **A bridge changes the dimensions in your CAD program.** SOLIDWORKS and Onshape only.

| Program | Into Ratchet | Back from Ratchet | State |
|---|---|---|---|
| SOLIDWORKS | the [bridge](../bridge/README.md), or save as STEP AP214 | STEP, or `solidworks` rebuild script | bridge tried on SOLIDWORKS 2026 |
| Onshape | the [bridge](../bridge-onshape/README.md), or export the part as STEP | STEP, or `onshape` rebuild script | bridge not tried on a real account |
| Fusion 360 | export as STEP | STEP, or `fusion` rebuild script | script untested |
| FreeCAD | select the body, export as STEP | STEP, or `freecad` rebuild script | script tried in FreeCAD 26.3 |
| CadQuery | `cq.exporters.export(part, "bracket.step")` | STEP | |
| build123d | `export_step(part, "bracket.step")`, or give the script itself | STEP, or the script | |

Rebuild scripts are only written for parts that have a feature model, such as the result of a topology optimization. The STEP file always works.

### SOLIDWORKS: change a dimension, check, repeat

With the bridge connected and the part open:

> Take the part that is open in SOLIDWORKS and check it: 6061-T6, the four holes fixed, 500 N on the boss along -y. Then try 4, 5 and 6 mm for the rib thickness and give me a table with mass, safety factor and deflection. Do not save the file.

Your AI reads the dimensions with `list_dimensions`, sets one with `set_dimension`, sends the shape with `export_active_part` and checks it. The bridge takes parts, not assemblies, and never saves your file.

### Onshape

The bridge uses your own Onshape API keys, which stay on your PC. A free Onshape account can make documents public. Set it up with [its guide](../bridge-onshape/README.md).

### Fusion 360 and FreeCAD

Export the body as STEP to the same path each time, then:

> I saved a new version at `C:/work/bracket.step`. Update the part, keep loads and supports, and compare with the last run.

### CadQuery

```python
import cadquery as cq

def bracket(t):
    return cq.Workplane("XY").box(80, 40, t).faces(">Z").workplane().hole(9)

for t in (4, 5, 6):
    cq.exporters.export(bracket(t), f"C:/work/bracket-{t}.step")
```

> Check `C:/work/bracket-4.step`: 6061-T6, end face at x = -40 fixed, 200 N down on the end face at x = 40. Then update it with the 5 and 6 mm files and compare. Run the full check on the lightest one that has a safety factor of 2.

### build123d

Ratchet runs build123d scripts itself. Sizes come from `P`, the script sets `part`:

```python
from build123d import *

part = Box(P["L"], 40, P["t"]) - Cylinder(P["d"] / 2, P["t"])
```

> Make a part from this script with L = 80, t = 5 and d = 9 as dimensions. Let me drag t from 3 to 8.

A script may import only build123d, `math`, `numpy`, `itertools` and `functools`, and may not read or write files.

## 8. Without an AI: the page and the command line

### The page

1. **Open file** (STEP, IGES or BREP), or **Open the example**.
2. **Setup:** choose the material, click the faces that are held, click the faces with a load, set the safety factor.
3. **Check:** starts the run. The page shows the coarse result first, then the fine one.
4. **Results:** **Section** cuts the part open, **Probe** reads a value where you click, **Compare** puts two results next to each other.
5. **Make:** manufacturing check, files, drawing and report.

Ctrl+K finds every command. **All examples** has finished setups for most analyses.

### The command line

From source, in the Ratchet folder. Each part is a folder with `setup.json` and `cad/`. Work on a copy: the commands write into the folder.

    cp -r parts/cantilever-01 parts/my-test
    pixi run python engine.py parts/my-test

| Command | Does | Exit code |
|---|---|---|
| `engine.py <part>` | the full check: `results.json`, `report.md`, pictures | 0 pass, 1 a check failed or not converged, 2 a tool failed, 5 wrong setup |
| `engine.py <part> check < setup.json` | reads a setup and lists its mistakes, solves nothing | 0 good, 5 wrong setup |
| `engine.py <part> faces` | writes the STEP file and lists the faces | as above |
| `engine.py <part> coarse` | the coarse mesh only | as above |
| `size.py <part>` | dimension search with the `optimize` block of the setup | 0 confirmed, 1 nothing confirmed, 2, 5 |
| `topo.py <part>` | topology optimization with the `topology` block; `check` at the end only checks it | 0 converged, 1 stopped at the last try, 2, 5 |
| `dfm.py <part>` | manufacturing check for the process in `brief.json`; run `faces` first | 0 clean, 1 a rule is broken, 2, 5 |
| `export.py <part>` | STEP, IGES, STL, 3MF and BREP; the drawing comes from the page or your AI | 0 done, 1, 2, 5 |

**A loop in a script.** The exit code and `results.json` are enough:

```python
import json, pathlib, subprocess, sys

part = pathlib.Path("parts/my-test")
setup = json.loads((part / "setup.json").read_text())
for load in (400, 500, 600):
    setup["loads"][0]["vector"] = [0, 0, -load]
    (part / "setup.json").write_text(json.dumps(setup, indent=2))
    code = subprocess.run([sys.executable, "engine.py", str(part)], capture_output=True).returncode
    if code in (2, 5):
        sys.exit(f"{load} N: no result, exit code {code}")
    sf = json.loads((part / "results.json").read_text())["sf"]
    print(f"{load} N: safety factor {sf['value']:.2f}, {'pass' if sf['pass'] else 'fail'}")
```

Save it in the Ratchet folder as `loads.py` and start it with `pixi run python loads.py`.

**Your own program as the client.** Anything that speaks MCP can use the same tools as your AI, at `http://127.0.0.1:8081/mcp` or [over stdio](../MCP.md#the-stdio-command). Over stdio it runs without a window or a browser, also on a PC without a screen, and returns the stress pictures as PNG files.
