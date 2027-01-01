# 3D-printed parts (FDM)

Layers hold less than the plastic in them. Ask the user which way the part is printed and add to a static setup:

`"fdm": {"build_dir": [0, 0, 1], "sf_required": 1.5}`

- `build_dir`: the direction the layers stack in.
- `z_strength_MPa`: the strength across the layers; a printed library material (`PLA-print` and others) brings it. `shear_strength_MPa`: default z_strength / sqrt(3), an assumption: give it when it is known.
- The engine checks pull and shear across the layers at every point and names the print direction (x, y or z) that is strongest: suggest a turn when another one is clearly better.
- The strength within a layer stays with `criteria`. The stiffness is taken as equal in all directions; real parts are softer across the layers, so deflections come out a little small.
- Printed values change with printer and settings: tell the user.
- `check_dfm(part_id, "am_fdm", build_dir=[...], supports=...)` checks overhangs, thin walls and holes for printing. Other processes: am_sla, am_sls, am_metal.
