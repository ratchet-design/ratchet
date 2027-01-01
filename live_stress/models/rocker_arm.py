import json, os
from build123d import Box, Cylinder, Pos, Rot, Align, Axis, fillet
# Bell-crank rocker, plate in the y-z plane, thickness T along x.
# Pivot P (y20,z20), pushrod hole PUSH along +y from it, damper hole DAMP along +z from it; arm width 30, r15 bosses.
# The dimensions (CONTRACT.md, "Dimensions"): "value" is the default, cad/params.json holds the values that differ. Lengths in mm.
DIMS = [
    {"name": "T", "symbol": "T", "label": "Plate thickness", "unit": "mm", "value": 8.0, "min": 4.0, "max": 16.0, "step": 0.5, "handle": {"faces": [14], "dir": [1, 0, 0]}},
    {"name": "PUSH", "label": "Pushrod arm length", "unit": "mm", "value": 60.0, "min": 54.0, "max": 75.0, "step": 0.5, "between": [12, 10], "handle": {"faces": [7], "dir": [0, 1, 0]}},
    {"name": "DAMP", "label": "Damper arm length", "unit": "mm", "value": 50.0, "min": 42.0, "max": 65.0, "step": 0.5, "between": [12, 13], "handle": {"faces": [4], "dir": [0, 0, 1]}},
    {"name": "R_IN", "kind": "radius", "label": "Inside corner radius", "unit": "mm", "value": 20.0, "min": 6.0, "max": 24.0, "step": 0.5, "handle": {"faces": [3], "dir": [0, 1, 1], "scale": 0.4142}},
    {"name": "R_LIGHT", "kind": "radius", "label": "Lightening hole radius", "unit": "mm", "value": 6.0, "min": 3.0, "max": 9.0, "step": 0.25, "handle": {"faces": [11, 14], "dir": [0, 1, 0]}},
]
P = {d["name"]: d["value"] for d in DIMS}
if os.path.exists("params.json"): P.update(json.load(open("params.json")))
T, PUSH, DAMP = P["T"], P["PUSH"], P["DAMP"]
A0 = (Align.MIN, Align.MIN, Align.MIN)
part = Pos(0, 20, 5) * Box(T, PUSH, 30, align=A0) + Pos(0, 5, 20) * Box(T, 30, DAMP, align=A0)
for y, z in [(20, 20), (20 + PUSH, 20), (20, 20 + DAMP)]:
    part = part + Pos(T / 2, y, z) * Rot(0, 90, 0) * Cylinder(15, T)
inner = part.edges().filter_by(Axis.X).filter_by(lambda e: abs(e.center().Y - 35) < 1e-3 and abs(e.center().Z - 35) < 1e-3)
part = fillet(inner, P["R_IN"])  # inside corner between the two arms
for y, z, r in [(20, 20, 8), (20 + PUSH, 20, 5), (20, 20 + DAMP, 5), (52, 20, P["R_LIGHT"])]:
    part = part - Pos(T / 2, y, z) * Rot(0, 90, 0) * Cylinder(r, 40)
