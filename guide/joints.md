# Bolts and fillet welds judged by hand formulas (joints)

`bolts` and `welds` in a static or thermal_stress setup judge fasteners with the forces the run finds. They change nothing in the model, and a new size, class or throat is judged without a new solve. Use them for every bolted or welded foot; model a bolt (chapter `assembly`) only when the joint may open or slide.

```json
"bolts": [{"name": "base bolts", "support": "foot", "at": [[-15, -15, 0], [15, -15, 0], [15, 15, 0], [-15, 15, 0]], "size": "M8", "class": "8.8", "grip_mm": 20, "friction": 0.2},
          {"name": "clamp", "connection": "M8_1", "contact": "PLATES", "size": "M8", "class": "8.8"}],
"welds": [{"name": "foot weld", "support": "foot", "leg_mm": 5, "electrode_MPa": 483, "lines": [[[20, 20, 0], [-20, 20, 0]], {"circle": {"center": [0, 0, 0], "axis": [0, 0, 1], "r": 12}}]}]
```
- **Where the force comes from**: `support` = the `name` of an entry in `bcs`, or a list of them that act as one group; for bolts also `connection` = a modelled `bolt` or `pin` (chapter `assembly`), or a list.
- **Bolts at a support**: `at` = their positions. The plate counts as rigid. Without `at`, a list of supports is one bolt in each. `axis` = the direction from the part into what it is bolted to; needed only when the held face has no single direction.
- `size`: `M1.6` to `M39` (fine pitch `M10x1.25`), `#4` to `1 1/2` (`3/8`, `3/8-24`). `class`: `4.6` to `12.9`, `A2-70`, `A4-80` and the like, `SAE 2`, `SAE 5`, `SAE 8`, or `{"tensile_MPa", "proof_MPa"}`.
- Optional for bolts: `preload_N` (default 75 % of the proof load, 0 = none; a `connection` brings its own), `preload_scatter` (default 0.35: the lowest preload is 35 % under it), `grip_mm` with `thread_in_grip_mm`, `member_E_MPa`, `bolt_E_MPa`, or `joint_constant` (the share of an outside pull the bolt takes; without any of these the whole pull counts on bolt and clamp), `friction` (slip is judged only when it is given), `shear_planes` (1 or 2), `threads_in_shear` (default true), `contact` (with `connection`: the contact the bolts press together).
- A bolt gets the lowest of four factors: bolt load, tension and shear, separation, slip.
- **Welds**: `lines` = polylines or circles, `throat_mm` or `leg_mm` (throat = 0.707 x leg), and one strength: `electrode_MPa`, `fu_MPa` of the joined steel with `beta_w`, or `strength_MPa` of the weld itself. For anything but steel the user must give it. No partial safety factor is included.
- `sf_required` in each block; default the one in `criteria`, else 1.5. A joint below it fails the run.
- **Ask the user** for size, class, positions, preload and electrode; do not assume them.
- **Not checked, say it**: the edge of the hole (bearing, tear-out), thread stripping, prying, bolt bending, fatigue, the parts beside a weld. A modelled `bolt` is also judged without these blocks: the pressure under head and nut (`seats`) and sliding or coming apart below the needed load (`grips`), and one that fails, fails the run. A moment about the one line all bolts lie on, or about a single straight weld, is "not judged".
