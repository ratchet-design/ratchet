"""Regression tests for round-13 findings F12-F15 (engine messages), run as a script: python tests/test_r13_messages.py.
engine.py imports build123d and gmsh, so the functions are cut out of its source and exec'd with stubs (as test_engine.py does)."""
import json, math, os, re, sys, textwrap
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  [{info}]"), flush=True)
    if not ok: fails.append(name)


def block(start, end):  # the source from one def to the next
    return src[src.index(start):src.index(end)]


# the node-limit refusal and the memory warning name one memory-safe size
os.environ.pop("MAX_NODES", None)
ns = {"os": os, "solvers": __import__("solvers"), "math": math, "json": json, "re": re, "np": np, "path": lambda *a: os.path.join(HERE, "__no_such_dir__", *a), "P": HERE}
exec(block("def fit_size(", "def cap_check("), ns)
ns["mem_total"] = lambda: 10.4e9
ns["NODES"] = {"coarse": 60000, "fine": 175882}  # the counts fit_size scales from (as engine.py keeps them per level)
ns["prev_fine"] = lambda: None
os.environ["MAX_NODES"] = "500000"
ms, rf = 1.2, 1.5
sc, sr = ns["sizes"](ms, rf)
check("F12: memsafe is the RAM size (sizes()[1]) or the current size", ns["memsafe"](ms, rf) == (sr or ms), (ns["memsafe"](ms, rf), sr))
mem = ns["memsafe"](ms, rf)
cw = ns["capwhy"](ms, rf)
if sc and sr and sr > sc:
    check("F12: the refusal's memory clause names memsafe, the warning's number", f"{mem:.1f} mm also keeps it within this server's memory estimate" in cw, cw)
else:
    check("F12: no RAM clause at this size (node cap size already covers memory)", "memory estimate" not in cw, cw)
# the refusal's advice is the larger of the node-cap size and memsafe
check("F12: suggest is max(node cap size, memsafe)", ns["suggest"](ms, rf) == max(x for x in (sc, mem) if x), (ns["suggest"](ms, rf), sc, mem))
# the memory warning and the refusal both take memsafe from engine.py
check("F12: the memory warning and the refusal both call memsafe", "sg = memsafe(ms, rf)" in src and "sr = memsafe(ms, rf)" not in src and "sr = memsafe" not in src and "memsafe(ms, rf)" in block("def capwhy(", "def cap_check("), "")
os.environ.pop("MAX_NODES", None)

# plausibility lists the inverted-element count from the mesh log line, above and below the 1% threshold
exec(block("def plausibility(", "def tri6("), ns)
pl = ns["plausibility"]
hi = pl(10.0, inv=(2000, 153969)); lo = pl(10.0, inv=(1500, 153969))
check("F13: fine level over 1% is flagged", any(f["code"] == "mesh_inverted" and "2000 of 153969" in f["msg"] for f in hi), hi)
check("F13: under 1% is not a plausibility warning (old r10 rule kept)", not [f for f in lo if f["code"] == "mesh_inverted"], lo)
check("F13: no inverted elements, no entry", not [f for f in pl(10.0, inv=(0, 153969)) if f["code"] == "mesh_inverted"], "")
check("F13: no inv given, no entry", not [f for f in pl(10.0) if f["code"] == "mesh_inverted"], "")

# an empty region says which condition is empty or where the material lies
body = textwrap.dedent(block("    def why_empty(", "    def nset("))
X = np.array([[0.0, 0.0, 0.0], [8.0, 50.0, 8.0], [4.0, 20.0, 4.0]])
counts = {}
def rm_stub(spec, body=None):  # nodes the stub says the spec selects (one bool per node)
    return np.ones(counts.get(json.dumps(spec, sort_keys=True), 0), bool)
ns15 = {"json": json, "X": X, "rm": rm_stub, "AX": {"x": 0, "y": 1, "z": 2}, "np": np, "SU": {}, "tol0": 1e-6}  # AX: engine.py module constant why_empty reads
exec(body, ns15)
y60 = {"plane": {"axis": "y", "at": 60}}; z80 = {"plane": {"axis": "z", "at": 80}}
counts[json.dumps(y60, sort_keys=True)] = 3; counts[json.dumps(z80, sort_keys=True)] = 0
w = ns15["why_empty"]({"and": [y60, z80]})
check("F15: and-region names the empty condition and the part's span", "z80" not in w and '{"plane": {"axis": "z", "at": 80}} holds 0 nodes' in w and "the part's nodes span x 0 to 8, y 0 to 50, z 0 to 8" in w and "no node meets every condition" in w, w)
counts[json.dumps(z80, sort_keys=True)] = 2
w2 = ns15["why_empty"]({"and": [y60, z80]})
check("F15: and-region with each condition non-empty says none meets all", "holds 3 nodes" in w2 and "holds 2 nodes" in w2 and "meets every condition" in w2, w2)
w3 = ns15["why_empty"]({"or": [y60, z80]})
check("F15: or-region says no node meets any condition", "meets any condition" in w3, w3)
w4 = ns15["why_empty"]({"plane": {"axis": "x", "at": 50}})
check("F15: a single plane gives the nearest node and the span", w4 == "the nearest node is 42 mm away at [8, 50, 8]; the part's nodes span x 0 to 8, y 0 to 50, z 0 to 8", w4)
check("F15: nset passes why_empty into the message", "has no nodes: {empty_words(spec)}" in src and "return why_empty(spec)" in src, "")

print(f"{len(fails)} FAIL" if fails else "ALL PASS", flush=True)
raise SystemExit(1 if fails else 0)
