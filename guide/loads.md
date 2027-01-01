# Loads, supports, load cases

## Loads (static, and every other analysis that takes mechanical loads)
All vectors are in the part's x, y, z. An optional `name` labels a load in the results.

| `type` | Keys | What it is |
|---|---|---|
| `force` | `region`, `vector` [N] | total force; the region moves as one rigid block, as under a stiff bracket |
| `distributed` | `region`, `vector` [N] | total force spread by area; the face stays flexible. Use it where a rigid face would stiffen the part |
| `pressure` | `region`, `p_MPa` | positive pushes into the surface |
| `pressure` of a liquid | `region`, `depth` {`from`, `down`, `MPa_per_mm`}, optional `p_MPa` | grows with depth: `from` = a point on the free surface, `down` = direction of depth (default [0, 0, -1]), `MPa_per_mm` = density x g (water 9.81e-6); `p_MPa` acts on the free surface (default 0) |
| `bearing` | `region`, `force` [N] | a shaft, pin or race pushing on a bore or a seat: only the half facing the force is loaded |
| `remote` | `region`, `force` [N], `moment` [N mm], `at`, `coupling` | force and moment acting at the point `at` (default the region's centre): torque, chain pull, a lever arm. `coupling`: `distributing` (the face stays flexible) or `kinematic` (rigid) |
| `centrifugal` | `rpm` or `omega_rad_s`, `axis`, `center`, optional `body` | spin; no region; needs the density |
| `gravity` | `vector` [mm/s2], optional `body` | own weight; 1 g = [0, 0, -9810]; no region; needs the density of every body |
| `move` | `support` (the `name` of a bc), `vector` [mm] | a support that settles or is pushed. That bc must hold every direction it moves in; in a load case without it the support is back at 0 |

A pressure needs an area: a plane, a cylinder, CAD faces, or a circle or box on a face (at least one whole element face inside; its border is cut exactly), not an edge.

Which analysis takes which: static and thermal_stress all; buckle no `remote`, no `centrifugal` and no `coupling` support; harmonic force, distributed, pressure, bearing, remote; shells force, distributed, pressure, bearing, gravity, centrifugal, remote; transient: chapter `transient`. `move`: static, thermal_stress and a `preload` block.

## Supports
- `"dofs": [1, 2, 3]` holds x, y, z.
- **Cylinder**: `"cyl": {"axis": "x", "center": [x, y, z]}` makes 1 = radial, 2 = around, 3 = along the axis; `"dofs": [1]` then holds a pilot bore radially only. A mesh point can be in one such bc only.
- **Bearing or hinge**: `"coupling": "distributing"` holds only the mean movement of the region (`dofs` 1 to 3) and its mean rotation about `at` (`dofs` 4 to 6, default its centre), so the seat stays flexible. A shaft bearing = distributing on the seat, holding the radial directions. `"coupling": "kinematic"` holds it as a rigid block. Not together with `cyl`.
- **A support that gives way**: exactly one of `"stiffness_N_per_mm"` (the whole face) or `"stiffness_N_per_mm3"` (per mm2 of face: an elastic foundation), for the `dofs` listed (1 to 3). It counts as a support, so no other is needed. Not with `coupling`, `cyl`, shells or topology.
- **A load on a held face does nothing**: it goes straight into the support. A load whose every face a support holds in the load's direction is refused; when 5 % or more of a load is lost that way, job_results warns with the percentage (`held_pct`). Put the load on a face that can move, or free that direction of the support.
- Several rigid loads (`force`, or `remote` with `"coupling": "kinematic"`) may act on the same region: it moves as one rigid block. A force and a moment on one pad are one `remote`. A distributing coupling and a bonded face need mesh points of their own: do not put them on a region with a support or a rigid load.

## Several load cases
```json
"steps": [{"name": "dead", "loads": [{"type": "gravity", "vector": [0, 0, -9810]}]},
          {"name": "wind", "loads": [{"type": "pressure", "region": "SIDE", "p_MPa": 0.002}]}],
"combinations": [{"name": "ULS1", "factors": {"dead": 1.35, "wind": 1.5}}]
```
- `steps` replaces the top-level `loads`. In a linear part each step is the part under that step's loads alone. With contact, bolts, `plasticity`, `large_deflection` or rubber the steps follow each other, each starting where the last one ended.
- The verdict takes the worst stress of all steps and combinations.
- `combinations` are added up after the solve: factors may be negative, a step not named counts 0. They need no new solve and appear everywhere like a load case. Refused when the steps follow each other: give that combination a step of its own with all its loads.
- A probe without `"step"` counts in every case and shows the governing one (`max`, `maxabs`: the highest; `min`: the lowest; `mean`, `value`: the largest size). When a `checks` target belongs to one case, give its probe `"step": "<name>"`. In steps that follow each other it shows the last state.
- Loads that turn (a wheel, a sprocket): one step per direction.
