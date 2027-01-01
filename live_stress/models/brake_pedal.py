import json, os
from build123d import Box, Cylinder, Pos, Rot, Align
# The dimensions (CONTRACT.md, "Dimensions"): "value" is the default, cad/params.json holds the values that differ. Lengths in mm.
DIMS = [
    {"name": "T", "label": "Pedal thickness", "unit": "mm", "value": 18.0, "min": 8.0, "max": 30.0, "step": 0.5, "kind": "linear", "handle": {"faces": [7], "dir": [1, 0, 0]}},
    {"name": "L", "label": "Pedal length", "unit": "mm", "value": 90.0, "min": 70.0, "max": 130.0, "step": 1, "kind": "linear", "handle": {"faces": [5], "dir": [0, 1, 0]}},
    {"name": "H", "label": "Pedal height", "unit": "mm", "value": 40.0, "min": 25.0, "max": 60.0, "step": 1, "kind": "linear", "handle": {"faces": [3], "dir": [0, 0, 1]}},
    {"name": "D", "label": "Pad hole diameter", "unit": "mm", "value": 10.0, "min": 5.0, "max": 16.0, "step": 0.5, "kind": "diameter", "handle": {"faces": [6], "dir": [0, 0, 1], "scale": 0.5}},
]
P = {d["name"]: d["value"] for d in DIMS}
if os.path.exists("params.json"): P.update(json.load(open("params.json")))
T = P["T"]
part = Box(T, P["L"], P["H"], align=(Align.MIN, Align.MIN, Align.MIN)) - Pos(T / 2, P["L"] - 14, P["H"] / 2) * Rot(0, 90, 0) * Cylinder(P["D"] / 2, 2 * T)  # the hole stays 14 mm from the end
