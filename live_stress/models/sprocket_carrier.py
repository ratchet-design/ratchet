import json, os
from build123d import Box, Cylinder, Pos, Rot, Align, Axis, fillet
# The dimensions (CONTRACT.md, "Dimensions"): "value" is the default, cad/params.json holds the values that differ. Lengths in mm.
DIMS = [
    {"name": "T", "label": "Plate thickness", "unit": "mm", "value": 25.0, "min": 16.0, "max": 40.0, "step": 0.5, "kind": "linear", "handle": {"faces": [9], "dir": [1, 0, 0]}},
    {"name": "DEPTH", "label": "Pocket depth", "unit": "mm", "value": 10.0, "min": 3.0, "max": 14.0, "step": 0.5, "kind": "linear", "handle": {"faces": [18], "dir": [-1, 0, 0]}},
    {"name": "PL", "label": "Pocket length", "unit": "mm", "value": 34.0, "min": 18.0, "max": 46.0, "step": 1, "kind": "linear", "handle": {"faces": [11], "dir": [0, -1, 0], "scale": 0.5}},
    {"name": "D1", "label": "Large hole diameter", "unit": "mm", "value": 13.0, "min": 6.0, "max": 18.0, "step": 0.5, "kind": "diameter", "handle": {"faces": [6], "dir": [0, 0, 1], "scale": 0.5}},
    {"name": "D2", "label": "Small hole diameter", "unit": "mm", "value": 9.0, "min": 4.0, "max": 13.0, "step": 0.5, "kind": "diameter", "handle": {"faces": [7], "dir": [0, 0, 1], "scale": 0.5}},
]
P = {d["name"]: d["value"] for d in DIMS}
if os.path.exists("params.json"): P.update(json.load(open("params.json")))
T = P["T"]
part = Box(T, 95, 45, align=(Align.MIN, Align.MIN, Align.MIN))
pocket = Box(P["DEPTH"], P["PL"], 27, align=(Align.CENTER, Align.CENTER, Align.CENTER))
pocket = fillet(pocket.edges().filter_by(Axis.X), 5)  # r5 inside corners for a 10 mm end mill
part = part - Pos(T - P["DEPTH"] / 2, 45, 22.5) * pocket  # pocket from the x = T face
part = part - Pos(T / 2, 80, 22.5) * Rot(0, 90, 0) * Cylinder(P["D1"] / 2, 2 * T)
part = part - Pos(T / 2, 12, 9) * Rot(0, 90, 0) * Cylinder(P["D2"] / 2, 2 * T)
part = part - Pos(T / 2, 12, 36) * Rot(0, 90, 0) * Cylinder(P["D2"] / 2, 2 * T)
