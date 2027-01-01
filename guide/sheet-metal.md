# Thin sheet metal (shell)

A sheet joined to other parts stays a solid (no `shell`): `size_mm` (times `mesh_scale`) at most 3 times its thickness, and `curvature_pts` 16 when it has a bend.

For a sheet of constant thickness (a bent bracket, a panel, a cover) shell elements need far fewer mesh points than a solid mesh. Add to a static, modal or buckle setup:

`"shell": {"faces": [6, 8, 11], "thickness_mm": 2}`

- `faces`: the CAD faces of ONE skin, the whole outside or the whole inside of the bent sheet with its bends, from inspect_part. Not both skins, not the thin edges. A STEP that is only a surface takes `"faces": "all"`, and its surface is then the middle of the sheet.
- Regions must lie on that skin: take faces or edges of it.
- `bcs`: `dofs` 1 to 3 hold the movement, 4 to 6 the rotations. A clamped edge needs [1, 2, 3, 4, 5, 6]; [1, 2, 3] alone is a hinge.
- `loads`: force, distributed, pressure, bearing, gravity, centrifugal, remote (on an edge or a face). Positive pressure pushes into the skin you picked; pressure and bearing not on a surface-only STEP. A remote load on a straight edge must be `distributing`.
- `U` is the movement of the middle of the sheet, `S` the stress on the surface where it is larger, so bending shows its outer-fibre stress. A brittle or fibre sheet is judged on both sides by its own rule.
- `steps`, `combinations`, `mesh.local`, `checks`, `criteria` and convergence work as in a solid.
- Refused: mating parts, `part_solid` and connections, fatigue, topology, optimize, supports with `coupling`, `cyl` or a stiffness, a remote load on a single point.
- Use a solid mesh when the thickness changes or the part is not thin (thickness over about a tenth of the width).
