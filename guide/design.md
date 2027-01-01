# Designing a part

1. **Rules and sizes first.** `get_dfm_rules(process, material, thickness_mm)` gives the rules of the manufacturing process. `hand_calc(calc, params)` sizes the part with classical formulas (`hand_calc("list")` lists all 24). The MCP prompts `design_part` and `analyse_part` and the resources `ratchet://workflow/design-loop`, `ratchet://dfm/{process}` and `ratchet://examples/{name}` hold the full method and tested setups.
2. **Concepts.** Draw two or three ideas as SVG sketches: `show_concepts(part_id, concepts=[{name, summary, svg}])`. It returns a picture of each with its path. Show every picture in your chat (a markdown image with the absolute PNG path), then `ask_question(part_id, ..., gate="concepts")` which one to build. Build only that one.
3. **CAD.** `create_part(name, script, dimensions)` makes a parametric part from a build123d script you write, with no CAD program; the user can then drag, type and optimise each dimension. Or build it in the user's CAD program and bring it in as STEP (`import_step` or `create_upload`). A part whose `cad/part.py` reads its dimensions from `cad/params.json` can be changed by numbers; the values in the script are the current design:
   ```python
   import json, os
   P = {"t": 5.0, "w": 40.0}
   if os.path.exists("params.json"): P.update(json.load(open("params.json")))
   ```
4. **`check_dfm(part_id, process)`** checks the geometry against the process and names each broken rule with place and fix. Then set up and solve (core text).
5. **Design changes.** `update_part(part_id, params)` or `update_part(part_id, step_path=...)` changes the geometry of a part that has a setup and returns a stress preview in seconds. Supports, loads and probes stay on the same faces, or it stops with an error and solves nothing. `get_dimensions` lists the dimensions and their limits. An uploaded STEP file has none: `edit_step(part_id, face, by)` moves a flat face, `edit_step(part_id, face, diameter)` changes a round hole, `edit_step(part_id, face, radius)` a rounded edge, and each edit becomes a dimension. `rebuild_part(part_id, script, dimensions)` turns the whole file into a parametric part; it is taken only when it matches the file. The first script of a part waits for the user's yes. The preview is one coarse mesh: use it to compare changes, then run submit_job on the design you keep. Only that result is checked.
6. **Done.** `export_part` writes the CAD files (targets ["neutral", "drawing"] adds a drawing for the order), `manufacturing_options` names who can make it.
