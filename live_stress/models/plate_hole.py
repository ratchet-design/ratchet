import json, os
from build123d import Box, Cylinder, Pos, Align
# The dimensions (CONTRACT.md, "Dimensions"): "value" is the default, cad/params.json holds the values that differ. Lengths in mm.
DIMS = [
    {"name": "T", "label": "Plate thickness", "unit": "mm", "value": 5.0, "min": 2.0, "max": 15.0, "step": 0.5, "kind": "linear", "handle": {"faces": [3], "dir": [0, 0, 1]}},
    {"name": "L", "label": "Plate length", "unit": "mm", "value": 120.0, "min": 80.0, "max": 200.0, "step": 1, "kind": "linear", "handle": {"faces": [6], "dir": [1, 0, 0]}},
    {"name": "W", "label": "Plate width", "unit": "mm", "value": 40.0, "min": 25.0, "max": 80.0, "step": 1, "kind": "linear", "handle": {"faces": [4], "dir": [0, 1, 0]}},
    {"name": "D", "label": "Hole diameter", "unit": "mm", "value": 10.0, "min": 4.0, "max": 20.0, "step": 0.5, "kind": "diameter", "handle": {"faces": [7], "dir": [-1, 0, 0], "scale": 0.5}},
]
P = {d["name"]: d["value"] for d in DIMS}
if os.path.exists("params.json"): P.update(json.load(open("params.json")))
T = P["T"]
part = Box(P["L"], P["W"], T, align=(Align.MIN, Align.MIN, Align.MIN)) - Pos(P["L"] / 2, P["W"] / 2, T / 2) * Cylinder(P["D"] / 2, T)  # the hole stays in the middle
