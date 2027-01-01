import json, os
from build123d import Box, Cylinder, Pos, Rot, Align, fillet
# The dimensions (CONTRACT.md, "Dimensions"): "value" is the default, cad/params.json holds the values that differ. Lengths in mm.
DIMS = [
    {"name": "T", "label": "Tab thickness", "unit": "mm", "value": 10.0, "min": 5.0, "max": 20.0, "step": 0.5, "kind": "linear", "handle": {"faces": [11], "dir": [1, 0, 0]}},
    {"name": "W", "label": "Tab width", "unit": "mm", "value": 40.0, "min": 30.0, "max": 42.0, "step": 1, "kind": "linear", "handle": {"faces": [8], "dir": [0, 1, 0], "scale": 0.5}},
    {"name": "H", "label": "Tab height above the tube axis", "unit": "mm", "value": 95.0, "min": 86.0, "max": 120.0, "step": 1, "kind": "linear", "handle": {"faces": [13], "dir": [0, 0, 1]}},
    {"name": "D", "label": "Pin hole diameter", "unit": "mm", "value": 14.0, "min": 6.0, "max": 20.0, "step": 0.5, "kind": "diameter", "handle": {"faces": [14], "dir": [0, 0, 1], "scale": 0.5}},
    {"name": "R", "label": "Weld fillet radius", "unit": "mm", "value": 10.0, "min": 3.0, "max": 12.0, "step": 0.5, "kind": "radius"},
]
P = {d["name"]: d["value"] for d in DIMS}
if os.path.exists("params.json"): P.update(json.load(open("params.json")))
T = P["T"]
A0 = (Align.MIN, Align.MIN, Align.MIN)
AZ = (Align.CENTER, Align.CENTER, Align.MIN)
# Hollow tube: outer r25, bore r20, length 100 along x, spanning x in [-50, 50]
part = Pos(-50, 0, 0) * Rot(0, 90, 0) * Cylinder(25, 100, align=AZ)
# Tab plate: x 0..T, y -W/2..W/2, z 10..H
part = part + Pos(0, -P["W"] / 2, 10) * Box(T, P["W"], P["H"] - 10, align=A0)
part = part - Pos(-50, 0, 0) * Rot(0, 90, 0) * Cylinder(20, 100, align=AZ)
# Pin hole at y0, z75
part = part - Pos(T / 2, 0, 75) * Rot(0, 90, 0) * Cylinder(P["D"] / 2, 40)
# Full-perimeter weld fillet: every edge where the tab meets the tube's outer surface (r = 25)
def weld(e):
    p = e.position_at(0.5)
    return -0.1 < p.X < T + 0.1 and abs((p.Y ** 2 + p.Z ** 2) ** 0.5 - 25) < 0.05 and p.Z > 10
edges = part.edges().filter_by(weld)
assert len(edges) == 4, len(edges)
part = fillet(edges, P["R"])
