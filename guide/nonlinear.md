# Yielding metal, large deflection, rubber, layered materials

A plain static run is linear: stress grows with the load without end and the shape stays as drawn. Switch on what the part really does, with `"analysis": "static"`, `thermal_stress` or `transient`. These runs take several times longer than a linear one, so check the linear run first.

**Metal that yields**: `"nonlinear": {"plasticity": true}`. The load `steps` run in order, each from the yielded state of the last one; a last step with `"loads": []` shows what stays after unloading.
```json
{"analysis": "static", "nonlinear": {"plasticity": true},
 "material": {"name": "steel", "E_MPa": 200000, "nu": 0.26, "yield_MPa": 250, "plastic_curve": [[250, 0], [300, 0.02], [380, 0.15]]},
 "mesh": {"size_mm": 4},
 "regions": {"HELD": {"plane": {"axis": "x", "at": 0}}, "TIP": {"plane": {"axis": "x", "at": 100}}}, "bcs": [{"region": "HELD", "dofs": [1, 2, 3]}],
 "steps": [{"name": "pull", "loads": [{"type": "distributed", "region": "TIP", "vector": [30000, 0, 0]}]}, {"name": "released", "loads": []}],
 "probes": {"stays_bent": {"region": "TIP", "field": "U", "comp": "ux", "reduce": "mean", "step": "released"}, "pe": {"region": "ALL", "field": "PE", "comp": "peeq", "reduce": "max"}},
 "convergence": {"probes": ["stays_bent"], "tol_pct": 5}, "criteria": {"plastic_strain_max": 0.02, "exclude": ["HELD"]}}
```
- `plastic_curve`: rows of [true stress MPa, plastic strain]; the first row is [yield stress, 0]. The library brings a curve for many metals; ask the user for one it lacks. `"hardening": "kinematic"` in the material when the load reverses, else `isotropic` (default).
- A hot part (`thermal_stress` with `plasticity`): `by_temperature` rows of the material may carry a `plastic_curve` each, `"by_temperature": [{"T_C": 20, "plastic_curve": [[350, 0], [500, 0.1]]}, {"T_C": 300, "plastic_curve": [[200, 0], [300, 0.1]]}]`. Rows with only a `yield_MPa`, as the library brings them, scale the curve of 20 C with it. This is an assumption: the start of yielding is right, the hardening after it is assumed to weaken in the same ratio. For structural steel up to about 400 C that is on the safe side; for other metals and higher temperatures it is not proven, so give measured curves there. The report says so under the material when it was used.
- `criteria.plastic_strain_max` is the limit for the plastic strain, with or without a safety factor (which only says how far the stress is past yield).
- Probe fields: `PE` (`peeq`, plastic strain) and `E`, strain (`exx`, `eyy`, `ezz`, `exy`, `eyz`, `ezx`, `e1` largest, `e3` smallest). A probe without `step` shows the last step.
- A run that stops before the full load says at what share: usually the load the part can carry at most. Tell the user that number. When it says that it took all its increments, the part is not at its limit: set `"max_increments": 1000` in `nonlinear` (default 200) and run again.
- Where a contact presses into metal that yields, the largest plastic strain can come out about 6% low, because the run chooses its own load increments; stress, pressure and displacement are closer (about 2%). From 0.9 of `plastic_strain_max` up to the limit such a run is therefore `Not proven`: more load `steps` give a closer value, a little more thickness brings it clear of the limit.
- A `remote` load then holds its region rigid; the notes in the result say so. Set `"coupling": "distributing"` when nothing stiff is attached there. Not together with `fatigue`.

**Large deflection**: `"nonlinear": {"large_deflection": true}` follows the deformed shape: thin or slender parts that move more than about half their thickness, and parts that stiffen as they stretch. In modal, harmonic, random and shock it works on the `preload` step.

**Rubber**: the material gets `hyperelastic` in place of `E_MPa` and `nu`; large deflection is then always on.
`"material": {"name": "rubber 60A", "density_t_mm3": 1.1e-9, "hyperelastic": {"model": "mooney_rivlin", "constants": {"C10_MPa": 0.48, "C01_MPa": 0.12}}}`
Models and constants: `neo_hookean` (C10_MPa), `mooney_rivlin` (C10_MPa, C01_MPa), `yeoh` (C10_MPa, C20_MPa, C30_MPa), `ogden` (lists mu_MPa, alpha); optional D1_per_MPa (ogden: D_per_MPa). They come from a test or the maker's data sheet: ask, never invent them. Judge von Mises or a mean, not one stress component at one point.

**Layered, printed or wooden material**: `orthotropic` in place of `E_MPa` and `nu`, three numbers for the directions 1, 2, 3:
`"material": {"name": "ply", "orthotropic": {"E_MPa": [135000, 10000, 10000], "nu": [0.3, 0.3, 0.45], "G_MPa": [5000, 5000, 3500]}, "strength_MPa": {"1_tension": 1500, "1_compression": 1200, "2_tension": 50, "2_compression": 200, "12_shear": 70}, "direction": {"x": [1, 0, 0], "y": [0, 1, 0]}}`
`nu` is [12, 13, 23], `G_MPa` too. `direction`: `x` = direction 1 and `y` a second vector in the 1-2 plane, or `{"axis": "z", "center": [0, 0, 0]}` = radial, around, along. Left out: the global axes.
It breaks at another stress in every direction, so a safety factor needs `strength_MPa`: the five above for a `shell`, for a solid also `3_tension`, `3_compression`, `13_shear`, `23_shear`. `carbon-epoxy-AS4-8552` of the list has them; for others ask for the maker's data sheet, never invent them. The answer names the direction and the kind of failure that comes first; `yield_MPa` is not read. One direction per part: for a stack of plies give the stiffness and strengths of the whole stack. No safety factor with `large_deflection`, shaking or fatigue: leave `criteria` out there. Rubber takes no `criteria` at all: hold its stresses against the maker's strength data.

Rubber does not work with `shell`; none of this works with `topology`. Contact, bolts and all of the above cannot use `combinations`: give the combined load a step of its own.
