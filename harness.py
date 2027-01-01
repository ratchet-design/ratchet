"""MCP harness content for Ratchet: upfront DFM playbook formatter, Design Loop methodology & prompts, and 4 validated gold examples.
Kept separate from mcp_server.py so tool plumbing stays concise."""
import json
import dfm

# --- 1. Upfront DFM playbook (reads single source of truth from dfm.py) ---

PROCESS_DESC = {
    "profile_2d": "2D profile cutting (waterjet, laser, plasma) on flat plate, optionally with CNC edge finishing.",
    "cnc_3axis": "3-axis CNC milling from billet/plate/bar across up to 6 axis-aligned setups.",
    "turning": "2-axis CNC lathe turning (surfaces of revolution about one spindle axis).",
    "mill_turn": "CNC lathe with live tooling (turned features plus milled flats/holes/slots).",
    "sheet_metal": "Flat sheet laser/turret cutting plus press-brake bending (uniform thickness).",
    "am_fdm": "Fused Deposition Modeling (filament extrusion: PLA, PETG, ABS, ASA, PA12, PA-CF).",
    "am_sla": "Stereolithography / mSLA / DLP photopolymer resin printing.",
    "am_sls": "Selective Laser Sintering / MJF powder-bed polymer printing (self-supporting powder bed).",
    "am_metal": "Metal laser powder-bed fusion (DMLS / SLM / LPBF: 316L, AlSi10Mg, Ti-6Al-4V, 17-4PH).",
}


def dfm_index() -> str:
    """Markdown index of every manufacturing process Ratchet supports."""
    lines = [
        "# Ratchet Upfront DFM Playbook Index",
        "",
        "Call `get_dfm_rules(process, material, thickness_mm, supports)` **before** proposing Concepts or building CAD so you design within Hard Rules from step 1.",
        "",
        "| Process key | Resource URI | Description |",
        "|---|---|---|",
    ]
    for p in dfm.PROCESSES:
        lines.append(f"| `{p}` | `ratchet://dfm/{p}` | {PROCESS_DESC[p]} |")
    lines += [
        "",
        "Once a STEP exists (`inspect_part`), run `check_dfm(part_id, process)` to verify the actual 3D geometry against these Hard Rules.",
    ]
    return "\n".join(lines)


def dfm_playbook(process: str, material: str = "", thickness_mm: float | None = None, supports: bool | None = None) -> str:
    """Formatted upfront DFM Hard Rules + Advisory Notes for one process, directly from dfm.limits() and dfm.ADVISORIES."""
    if process not in dfm.PROCESSES:
        raise ValueError(f"process must be one of {', '.join(dfm.PROCESSES)}")
    if thickness_mm is not None and (isinstance(thickness_mm, bool) or not isinstance(thickness_mm, (int, float)) or thickness_mm <= 0):
        raise ValueError("thickness_mm must be a positive number")
    if supports is not None and not process.startswith("am_"):
        raise ValueError("supports applies to 3D printing (am_*) processes only")
    brief = {"process_key": process}
    if material:
        brief["material"] = material
    if supports is not None:
        brief["dfm"] = {"supports": bool(supports)}
    L = dfm.limits(brief, thickness_mm=thickness_mm)
    nk = "am" if process.startswith("am_") else process  # the groups of dfm.check_part
    adv, nc = dfm.ADVISORIES["cnc" if process in ("cnc_3axis", "turning", "mill_turn") else nk], dfm.NOT_CHECKED[nk]
    lines = [
        f"# DFM Playbook: `{process}`",
        PROCESS_DESC[process],
        "",
        f"- Material context: `{material or 'default (metal / typical)'}`",
        f"- Plate/sheet thickness: `{f'{thickness_mm:g} mm' if thickness_mm is not None else 'not specified (pass thickness_mm for thickness-scaled rules)'}`",
    ]
    if process.startswith("am_"):
        lines.append(f"- Supports allowed: `{bool(L.get('supports'))}` | default build direction (layer stack axis): `{L.get('build_dir')}`")
    lines += ["", "## Hard Rules (blocking in `check_dfm`)", "| Rule / Limit | Value |", "|---|---|"]
    skip = {"process", "material", "thickness_mm", "build_dir_source"}
    for k, v in L.items():
        if k in skip:
            continue
        if isinstance(v, float):
            fv = f"{v:.4g}"
        elif v is None:
            fv = "none (no limit)" if k in ("max_overhang_deg", "max_bridge_mm") else "needs thickness_mm"
        else:
            fv = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
        lines.append(f"| `{k}` | `{fv}` |")
    lines += ["", "## Advisory Notes (cost, quality, strength — design for these upfront)"]
    lines += [f"- {note}" for note in adv]
    lines += ["", f"## Not Automatically Checked by `check_dfm`", nc, "",
              "Next: check Concepts against these Hard Rules before CAD, then run `check_dfm(part_id, process)` right after `inspect_part`."]
    return "\n".join(lines)


# --- 2. Design Loop methodology & MCP prompts ---

DESIGN_LOOP_MD = """# Ratchet Design Loop Methodology

Governing principle: **never spend CAD or FEA time on a question a hand calculation can answer.** Classical equations select Concepts and set their initial dimensions; FEA confirms the one Concept the user approved and catches 3D effects (stress concentrations, load-path sharing, contact, buckling, layer-bond stress) that closed-form formulas simplify away.

## The 9-Gate Loop
```
1. Brief (grilling) -> 2. Upfront DFM + Concepts -> 3. Hand Calcs -> 4. Concept Approval Gate
   -> 5. CAD + CAD Review + check_dfm -> 6. Screening & Converged FEA (submit_job)
      --fail--> Geometry Fix (CAD defect / singularity) OR Resize Retry (once/Concept) --fail--> back to 2
   -> 7. Optimization (optimize_size / calibrated hand calc OR optimize_topology)
   -> 8. Final Report & Approval Gate -> 9. Export & Manufacturing Options
```

### Hard Stop & Gate Rules
- **Ask, never guess** loads, supports, material, process, or required safety factors. Record every key decision with `ask_question`, wait for the user's reply in chat, then store it with `record_answer` and confirm with `get_answers`.
- **Explicit yes on what the user has seen:** never treat an instruction given before a sketch or CAD existed as approval of it.
- **3-Concept stop rule:** after **3 Concepts fail in a row**, STOP and ask the user how to proceed — repeated failure usually means a contradictory or overly tight requirement.
- **Check `get_notes` and `get_answers`** before every `submit_job` and after every `job_results`; apply or reject each console Note with `reply_to_note`.

### 1. Grilling (Requirements Brief)
Ask only what is missing, in concise rounds with a recommended default:
- Material (`list_materials`) and manufacturing process (`get_dfm_rules`).
- **Functional vs inherited features:** separate geometry that mates with another part (prove it from assembly/drawings) from legacy geometry carried over from an old part. Ask which features are negotiable — freezing inherited bulk hides the biggest mass savings.
- Seals & fits: function is fixed, seal type/position (face vs bore O-ring) is often negotiable.
- Loads (magnitude, direction, point/area of application, load ratio R / cycle count for fatigue), supports, mating parts (`add_mating_part`), required SF, stiffness/deflection limits, buckling/modal/thermal/appearance requirements.

### 2. Upfront DFM & Concepts
- Call `get_dfm_rules(process, material, thickness_mm)` **before** sketching Concepts.
- Propose **2-4 genuinely different Concepts** (different load paths or topologies, not one shape at different thicknesses).
- Screen every Concept against DFM Hard Rules (blocking) and note Advisory Notes (cost drivers).
- Draw each Concept as an SVG sketch and call `show_concepts(part_id, concepts)` so the user sees PNG pictures in chat.

### 3. Classical Hand Calcs (`hand_calc`)
- Size every surviving Concept with `hand_calc` (`calc="list"` shows all calculators: sections, beams, torsion, `bolt_lug`, `euler_johnson`, `plate_buckling`, `kt_shoulder_fillet`, `kt_plate_hole_tension`, `steel_fatigue`, `sn_fatigue`, `planar_frame`, `cantilever_f1`).
- Include stress concentration (`Kt`/`Kf`) where estimable; otherwise apply a **1.3 knockdown** and state it explicitly.
- Never transfer an `FEA / Hand Calc` calibration ratio from one Concept to a different Concept.
- Present a comparison table: dimensions, predicted stress, SF, deflection/buckling/fatigue, estimated mass, DFM status.

### 4. Concept Approval Gate
- Call `ask_question(part_id, ..., gate="concepts")` with your recommended Concept and recommended Optimization path:
  - **Parametric sizing (`optimize_size` / calibrated hand calc)** when the load path matches beam/plate/shaft/shell theory.
  - **Topology optimization (`optimize_topology`)** for 3D load paths or multi-case brackets (always ask the user for `volume_fraction` — never invent it).
- Do not build CAD or submit FEA before approval.

### 5. CAD, Inspection & Early DFM Check
- Import (`import_step`) or upload (`create_upload`), then run `inspect_part(part_id)` and `check_dfm(part_id, process)` immediately.
- Verify single solid body, volume vs Hand Calc estimate, Mounting Interface positions, and zero Hard Rule violations (slivers, knife edges, thin walls, sharp inside corners, unprintable overhangs). Fixing geometry here saves a full FEA cycle.

### 6. Screening & Converged FEA (`submit_job`)
- Build `setup.json` using exact face ids / coordinates from `inspect_part` (see `ratchet://examples/index` for verified templates).
- Always include `checks` comparing FEA probes against your Hand Calc predictions, plus `convergence.probes` including the governing stress probe.
- Let `mesh.auto_passes` (default 2) run to completion before manually tuning `mesh.size_mm` or `mesh.local`.
- Call `job_status(part_id, wait=50)` until it is done and report percent + phase; then inspect `job_results`.
- Log the measured `FEA / Hand Calc` ratio and the exact feature where the peak stress sits.

### 7. Failure Triage: Geometry Fix vs Resize Retry
Always inspect **where** the peak sits before changing dimensions:
1. **Geometry Fix:** peak sits on a CAD defect (knife edge, hole breakout, sliver, unfilleted sharp step) or a growing support/connection singularity. Fix the CAD (or get explicit user approval to exclude a verified support/connection singularity in `criteria.exclude`). A Geometry Fix does **not** consume the Resize Retry; after **2 Geometry Fixes** on one Concept, pause and consult the user.
2. **Resize Retry (once per Concept):** converged peak sits on a real structural wall, web, leg, or known fillet. Calibrate the Hand Calc using this Concept's measured `FEA / Hand Calc` ratio on that feature, re-size, update CAD, and re-run.
3. If the Resize Retry still fails, return to Step 2 with what was learned. Stop after 3 failed Concepts.

### 8. Optimization
- **Parametric sizing (`optimize_size`):** requires a parametric `cad/part.py` reading `cad/params.json` and an `optimize` block (`params`, `limits`, `runs`, `confirm`). Runs coarse surrogate search + fine confirming solve automatically.
- **Topology (`optimize_topology`):** requires a finished static solve, user-chosen `volume_fraction`, `keep` zones for interfaces, and `extrude` axis for machined/sheet processes.

### 9. Report, Export & Manufacturing
- Present **open items and caveats first** (Unconverged flags, Accepted Singularities, FDM anisotropy/infill assumptions, unverified material properties).
- Show Brief summary, Concepts & why the winner won, Hand Calc vs FEA table with ratios, every criterion vs required value, DFM advisories, and the 3D console viewer link.
- Get acceptance at `ask_question(gate="report")`, then call `export_part(part_id)` and `manufacturing_options(part_id)` (always include the referral disclosure).
"""


def prompt_design_part(description: str = "", process: str = "", material: str = "") -> str:
    """Prompt guiding an AI client through the complete Ratchet Design Loop for a new or redesigned part."""
    ctx = []
    if description:
        ctx.append(f"- Part / goal: {description}")
    if process:
        ctx.append(f"- Target process: {process}")
    if material:
        ctx.append(f"- Target material: {material}")
    header = "Design this mechanical part end to end using the Ratchet Design Loop:\n" + ("\n".join(ctx) + "\n\n" if ctx else "\n")
    return (
        header
        + "Start by calling `get_workflow`, `list_materials`, and `get_dfm_rules` for the target process (or ask the user if process/material are unknown), and read `ratchet://workflow/design-loop` and relevant `ratchet://examples/{name}` templates as needed.\n\n"
        + "Follow these strict rules:\n"
        + "1. **Grill before designing:** ask only for missing requirements (`ask_question` -> wait -> `record_answer` -> `get_answers`). Split the Mounting Interface into functional vs inherited features before freezing dimensions. Never invent loads, supports, or topology `volume_fraction`.\n"
        + "2. **DFM + Hand Calcs before CAD:** check 2-4 genuinely different Concepts against `get_dfm_rules` Hard Rules, size them with `hand_calc`, draw SVGs via `show_concepts`, and get explicit user approval at `gate=\"concepts\"` before any CAD.\n"
        + "3. **CAD review + early DFM:** after `import_step` / `create_upload`, call `inspect_part` and `check_dfm` before FEA.\n"
        + "4. **Converged FEA + triage:** include Hand Calc `checks` and stress probe in `convergence.probes` in `submit_job`; let `mesh.auto_passes` finish; distinguish Geometry Fixes (defects/singularities) from Resize Retries (1 per Concept, calibrated by FEA/Hand Calc ratio); obey the 3-Concept stop rule.\n"
        + "5. **Optimize & close:** use `optimize_size` or `optimize_topology` when requested, report open items/caveats first, confirm at `gate=\"report\"`, then call `export_part` and `manufacturing_options` (with referral disclosure)."
    )


def prompt_analyse_part(part_id: str = "", goal: str = "") -> str:
    """Prompt guiding an AI client to analyse an existing uploaded or local STEP part cleanly."""
    ctx = []
    if part_id:
        ctx.append(f"- Existing part_id: `{part_id}`")
    if goal:
        ctx.append(f"- Analysis goal: {goal}")
    header = "Analyse this mechanical part with Ratchet FEA:\n" + ("\n".join(ctx) + "\n\n" if ctx else "\n")
    return (
        header
        + "Execute in order:\n"
        + "1. Call `get_workflow`, and `get_workflow(chapter)` for any analysis but a plain static one (and read `ratchet://examples/index` if you need a verified `setup.json` template).\n"
        + "2. Acquire geometry: if `part_id` was given, call `create_upload(part_id=...)` to read the brief; else call `import_step(path)` (local STEP) or `create_upload(name)` (browser drop / bridge). For tube frames, use `create_upload(name, frame=true)` and `solve_frame`.\n"
        + "3. Call `inspect_part(part_id)` (and `check_dfm(part_id, process)` if manufacturing process is known) to read exact face ids, bounding box, and cylinder axes.\n"
        + "4. Grill for any missing inputs (material via `list_materials`, supports, load magnitudes/directions, required SF, print build_dir for FDM, mating parts via `add_mating_part`), record decisions at `gate=\"setup\"` with `ask_question` / `record_answer`, and run a quick `hand_calc` sanity prediction to put in `setup.checks`.\n"
        + "5. Check `get_notes` / `get_answers`, then call `submit_job(part_id, setup)` with `criteria` and stress probe in `convergence.probes`. Call `job_status(part_id, wait=50)` until it is done, reporting percent & phase, then call `job_results`.\n"
        + "6. Triage any failure (Geometry Fix vs singularity exclusion vs Sizing), explain convergence & caveats honestly (never call an unproven run PASS), record user acceptance at `gate=\"report\"`, and on PASS call `manufacturing_options(part_id)` with its disclosure."
    )


# --- 3. Four validated gold examples (all setup.json payloads verified by engine.py check / frame.py check) ---

GOLD_EXAMPLES = {
    "cantilever-bracket": {
        "title": "Cantilever Bracket (6061-T6, static + hand-calc checks + size optimization)",
        "process": "cnc_3axis",
        "material": "6061-T6",
        "summary": "100 x 20 x 10 mm aluminium cantilever bar fixed at x=0 with a 500 N downward tip load at x=100. Demonstrates plane/box/and regions, hand-calc checks, support exclusion, and parametric size optimization.",
        "hand_calc_calls": [
            {"calc": "rect", "params": {"b_mm": 20, "h_mm": 10}},
            {"calc": "cantilever_point", "params": {"F_N": 500, "L_mm": 100, "E_MPa": 68900, "I_mm4": 1666.6667, "c_mm": 5}},
            {"calc": "safety_factor", "params": {"yield_MPa": 276, "stress_MPa": 150}},
        ],
        "expected_hand_calc": {
            "I_mm4": 1666.67,
            "tip_deflection_mm": -1.451,
            "sigma_mid_MPa": 75.0,
            "sigma_root_MPa": 150.0,
            "sf_root": 1.84,
        },
        "setup": {
            "analysis": "static",
            "material": {"name": "6061-T6", "E_MPa": 68900, "nu": 0.33, "yield_MPa": 276, "Sut_MPa": 310, "density_t_mm3": 2.7e-9},
            "mesh": {"size_mm": 2.5, "refine": 1.5, "curvature_pts": 0},
            "regions": {
                "ROOT": {"plane": {"axis": "x", "at": 0}},
                "TIP": {"plane": {"axis": "x", "at": 100}},
                "TOP": {"plane": {"axis": "z", "at": 10}},
                "BAND": {"box": {"x": [47.5, 52.5]}},
                "MIDTOP": {"and": ["TOP", "BAND"]},
            },
            "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}],
            "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -500]}],
            "probes": {
                "tip_uz": {"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean"},
                "sig_mid": {"region": "MIDTOP", "field": "S", "comp": "sxx", "reduce": "mean"},
                "vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"},
            },
            "convergence": {"probes": ["tip_uz", "sig_mid", "vm_max"], "tol_pct": 3},
            "checks": [
                {"probe": "tip_uz", "target": -1.451, "tol_pct": 5, "source": "FL^3/3EI", "scales": "load"},
                {"probe": "sig_mid", "target": 75.0, "tol_pct": 5, "source": "6F(L/2)/(bh^2)", "scales": "load"},
            ],
            "criteria": {"stress_probe": "vm_max", "sf_required": 1.5, "exclude": ["ROOT"]},
            "optimize": {
                "params": {"h": [8, 16], "b": [14, 28]},
                "objective": "mass",
                "limits": [{"probe": "tip_uz", "min": -1.5}],
                "runs": 12,
                "confirm": 2,
            },
        },
        "notes": [
            "Exclude ROOT (fixed face) from criteria so the clamped-edge corner singularity does not mask the real bending stress.",
            "Include vm_max in convergence.probes so the safety factor is mesh-verified.",
            "For optimize_size, cad/part.py must read h and b from cad/params.json; keep regions whose coordinates depend on params updated or use face ids.",
        ],
    },
    "cnc-bell-crank": {
        "title": "CNC 3-Axis Bell-Crank (7075-T6, multi-step bearing load, cylindrical pivot, S-N fatigue)",
        "process": "cnc_3axis",
        "material": "7075-T6",
        "summary": "Machined 7075-T6 bell-crank pivoted on a central bore (cylindrical radial+axial restraint), reacted at an input pin bore, and loaded in push/pull cycles via a bearing load on the output pin bore with non-ferrous S-N fatigue.",
        "hand_calc_calls": [
            {"calc": "kt_shoulder_fillet", "params": {"r_mm": 4.0, "d_mm": 16.0, "loading": "bending"}},
            {"calc": "bolt_lug", "params": {"F_N": 2500, "d_mm": 10, "t_mm": 12, "w_mm": 28, "e_mm": 16, "yield_MPa": 503}},
            {"calc": "sn_fatigue", "params": {"Sut_MPa": 572, "S_1e3_MPa": 497.6, "S_ref_MPa": 122.0, "R": -1.0, "N_target": 1000000}},
        ],
        "setup": {
            "analysis": "static",
            "material": {"name": "7075-T6", "E_MPa": 71700, "nu": 0.33, "yield_MPa": 503, "Sut_MPa": 572, "density_t_mm3": 2.81e-9},
            "mesh": {"size_mm": 3.0, "refine": 1.5, "curvature_pts": 24},
            "regions": {
                "PIVOT": {"cylinder": {"center": [0, 0, 0], "axis": "z", "radius": 8.0}},
                "PIVOT_ZONE": {"cylinder": {"center": [0, 0, 0], "axis": "z", "radius": 10.5, "inside": True}},
                "INPUT_PIN": {"cylinder": {"center": [60, 0, 0], "axis": "z", "radius": 5.0}},
                "OUTPUT_PIN": {"cylinder": {"center": [0, 60, 0], "axis": "z", "radius": 5.0}},
            },
            "bcs": [
                {"name": "pivot_bearing", "region": "PIVOT", "dofs": [1, 3], "cyl": {"axis": "z", "center": [0, 0, 0]}},
                {"name": "input_link", "region": "INPUT_PIN", "dofs": [2], "coupling": "distributing", "at": [60, 0, 6]},
            ],
            "steps": [
                {"name": "push", "loads": [{"type": "bearing", "name": "out_push", "region": "OUTPUT_PIN", "force": [2500, 0, 0]}]},
                {"name": "pull", "loads": [{"type": "bearing", "name": "out_pull", "region": "OUTPUT_PIN", "force": [-2500, 0, 0]}]},
            ],
            "probes": {
                "out_ux_push": {"region": "OUTPUT_PIN", "field": "U", "comp": "ux", "reduce": "mean", "step": "push"},
                "out_ux_pull": {"region": "OUTPUT_PIN", "field": "U", "comp": "ux", "reduce": "mean", "step": "pull"},
                "vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"},
            },
            "convergence": {"probes": ["out_ux_push", "vm_max"], "tol_pct": 5},
            "criteria": {"stress_probe": "vm_max", "sf_required": 2.0, "exclude": ["PIVOT_ZONE", "INPUT_PIN"]},
            "fatigue": {"steps": ["push", "pull"], "Sf_MPa": 190.0, "Sut_MPa": 572.0, "sf_required": 1.25},
        },
        "notes": [
            "Place cylinder regions on the axis_point reported by inspect_part, not the face area centroid.",
            "Bearing loads apply compressive traction only on the loaded half-cylinder (far more realistic than a rigid force on a pin bore).",
            "fatigue.Sf_MPa is the Marin-corrected fully reversed strength at design life computed by hand_calc('sn_fatigue').",
        ],
    },
    "fdm-mount": {
        "title": "3D-Printed FDM Sensor Mount (PETG-print, anisotropic Z-layer check + overhang DFM)",
        "process": "am_fdm",
        "material": "PETG-print",
        "summary": "FDM-printed PETG mounting bracket held at its base face with a distributed sensor load on the cantilevered shelf. Uses the fdm block to verify interlayer Z tensile/shear strength and compare x/y/z print orientations.",
        "hand_calc_calls": [
            {"calc": "rect", "params": {"b_mm": 30, "h_mm": 8}},
            {"calc": "cantilever_point", "params": {"F_N": 60, "L_mm": 55, "E_MPa": 1939, "I_mm4": 1280, "c_mm": 4}},
            {"calc": "safety_factor", "params": {"yield_MPa": 19.0, "stress_MPa": 10.31}},
        ],
        "setup": {
            "analysis": "static",
            "material": {"name": "PETG-print", "E_MPa": 1939, "nu": 0.37, "yield_MPa": 46.2, "Sut_MPa": 46.2, "density_t_mm3": 1.27e-9, "z_strength_MPa": 19.0},
            "mesh": {"size_mm": 2.5, "refine": 1.5, "curvature_pts": 16},
            "regions": {
                "BASE": {"plane": {"axis": "z", "at": 0}},
                "SHELF_TOP": {"and": [{"plane": {"axis": "z", "at": 40}}, {"box": {"x": [25, 65]}}]},
            },
            "bcs": [{"region": "BASE", "dofs": [1, 2, 3]}],
            "loads": [{"type": "distributed", "region": "SHELF_TOP", "vector": [0, 0, -60]}],
            "probes": {
                "shelf_uz": {"region": "SHELF_TOP", "field": "U", "comp": "uz", "reduce": "mean"},
                "vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"},
            },
            "convergence": {"probes": ["shelf_uz", "vm_max"], "tol_pct": 5},
            "criteria": {"stress_probe": "vm_max", "sf_required": 2.0, "exclude": ["BASE"]},
            "fdm": {"build_dir": [0, 0, 1], "z_strength_MPa": 19.0, "sf_required": 1.5},
        },
        "notes": [
            "Keep the main tensile bending path in the XY layer plane when possible; job_results reports fdm.by_axis (x, y, z) to compare print orientations.",
            "Run check_dfm(part_id, 'am_fdm', build_dir=[0, 0, 1], supports=False) before solving to verify overhangs <= 45 deg and structural walls >= 1.2 mm.",
            "Remind the user that FDM FEA assumes 100% solid isotropic stiffness; use 4+ perimeters or solid infill around loaded walls and bolt bosses.",
        ],
    },
    "tube-frame": {
        "title": "4130 Chromoly Welded Tube Frame (solve_frame: yield + global & member buckling + gravity)",
        "process": "cnc_3axis",
        "material": "4130",
        "summary": "3D braced equipment frame in 25.4 x 1.65 mm 4130 round tubing with gravity self-weight and combined vertical/lateral load steps. No STEP file needed — solved directly via solve_frame.",
        "hand_calc_calls": [
            {"calc": "tube", "params": {"od_mm": 25.4, "wall_mm": 1.65}},
            {"calc": "euler_johnson", "params": {"E_MPa": 205000, "yield_MPa": 435, "A_mm2": 123.11, "I_mm4": 8722.2, "L_mm": 800, "K": 1.0}},
        ],
        "setup": {
            "analysis": "frame",
            "material": {"name": "4130", "E_MPa": 205000, "nu": 0.29, "yield_MPa": 435, "density_t_mm3": 7.85e-9},
            "frame": {
                "nodes": {
                    "A": [0, 0, 0], "B": [800, 0, 0],
                    "C": [0, 0, 600], "D": [800, 0, 600],
                },
                "sections": {
                    "main": {"tube": {"od_mm": 25.4, "wall_mm": 1.65}},
                    "brace": {"tube": {"od_mm": 19.05, "wall_mm": 1.24}},
                },
                "members": [
                    {"name": "AC", "a": "A", "b": "C", "section": "main", "k": 1.0},
                    {"name": "BD", "a": "B", "b": "D", "section": "main", "k": 1.0},
                    {"name": "CD", "a": "C", "b": "D", "section": "main", "k": 1.0},
                    {"name": "AD", "a": "A", "b": "D", "section": "brace", "k": 1.0, "pin_a": True, "pin_b": True},
                ],
                "supports": [
                    {"node": "A", "dofs": [1, 2, 3, 4, 5, 6]},
                    {"node": "B", "dofs": [1, 2, 3, 4, 5, 6]},
                    {"node": "C", "dofs": [2]},
                    {"node": "D", "dofs": [2]},
                ],
                "steps": [
                    {"name": "vertical", "loads": [{"node": "C", "force": [0, 0, -2500]}, {"node": "D", "force": [0, 0, -2500]}]},
                    {"name": "lateral", "loads": [{"node": "C", "force": [1500, 0, -1500]}, {"node": "D", "force": [0, 0, -1500]}]},
                ],
                "gravity": [0, 0, -9810],
            },
            "criteria": {"sf_required": 2.0, "buckle_required": 2.5},
        },
        "notes": [
            "Call create_upload(name, frame=True) first to get a part_id for setup-gate Questions, then solve_frame(name, setup, part_id=part_id).",
            "Out-of-plane restraint (dofs: [2] at C and D) prevents a planar frame from swaying freely in Y unless it is a 3D spaceframe.",
            "Remember frame.py limits: beam theory only — joints, weld throat strength, and local tube-wall crippling are checked separately.",
        ],
    },
}


def examples_index() -> str:
    """Markdown index of the 4 validated gold examples."""
    lines = [
        "# Ratchet Gold Examples",
        "",
        "Read any example (`ratchet://examples/{name}`) for a verified `setup.json` schema, matching `hand_calc` calls, and modeling notes.",
        "",
        "| Name | Resource URI | Process | Material | Summary |",
        "|---|---|---|---|---|",
    ]
    for name, ex in GOLD_EXAMPLES.items():
        lines.append(f"| `{name}` | `ratchet://examples/{name}` | `{ex['process']}` | `{ex['material']}` | {ex['summary']} |")
    return "\n".join(lines)


def format_example(name: str) -> str:
    """Render one gold example as Markdown with runnable JSON blocks."""
    if name not in GOLD_EXAMPLES:
        raise ValueError(f"unknown example {name!r}; available: {', '.join(GOLD_EXAMPLES)}")
    ex = GOLD_EXAMPLES[name]
    lines = [
        f"# Example: {ex['title']}",
        "",
        ex["summary"],
        "",
        f"- Process: `{ex['process']}` (`get_dfm_rules(\"{ex['process']}\", \"{ex['material']}\")`)",
        f"- Material: `{ex['material']}`",
        "",
        "## Hand Calc Calls (`hand_calc`)",
        "```json",
        json.dumps(ex["hand_calc_calls"], indent=2),
        "```",
    ]
    if ex.get("expected_hand_calc"):
        lines += [
            "",
            "Expected Hand Calc values: `" + ", ".join(f"{k}={v}" for k, v in ex["expected_hand_calc"].items()) + "`",
        ]
    lines += [
        "",
        "## Validated `setup.json`",
        "```json",
        json.dumps(ex["setup"], indent=2),
        "```",
        "",
        "## Modeling Notes",
    ] + [f"- {n}" for n in ex["notes"]]
    return "\n".join(lines)
