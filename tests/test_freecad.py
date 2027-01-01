"""FreeCAD check: export.py's freecad/build_part.py is run in FreeCAD (no window) and rebuilt.step is compared with the analysed
body: volume within 0.1 %, bounding box, centre of mass, number of solids. Parts: every parts/* that has cad/features.json, plus
the small parts below, one per feature type the export knows. rebuilt.FCStd is then opened again and checked for a feature tree,
and on one part dimensions are changed by name, recomputed and compared with the part built at that size in build123d.
Skips when FreeCAD is not installed (set FREECAD_CMD to its FreeCADCmd if it is in an unusual place).
Usage (from the repository folder): pixi run python tests/test_freecad.py [part name ...]"""
import glob, json, os, shutil, subprocess, sys, tempfile
import testkit
import export


def find_freecad():
    """FreeCAD's command line program, or None."""
    env = os.environ.get("FREECAD_CMD")
    if env:
        return env if os.path.isfile(env) else None
    for name in ("freecadcmd", "FreeCADCmd", "freecad.cmd"):  # on PATH: Linux packages, snap
        if shutil.which(name):
            return shutil.which(name)
    home = os.path.expanduser("~")
    roots = [os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"), os.environ.get("ProgramFiles", "")]
    patterns = [os.path.join(r, "FreeCAD*", "bin", "freecadcmd.exe") for r in roots if r]
    patterns += ["/usr/lib/freecad/bin/FreeCADCmd", "/usr/lib/freecad-daily/bin/FreeCADCmd", "/usr/lib64/freecad/bin/FreeCADCmd",
                 "/opt/freecad*/bin/FreeCADCmd", "/Applications/FreeCAD*.app/Contents/Resources/bin/freecadcmd",
                 os.path.join(home, "Applications", "FreeCAD*.app/Contents/Resources/bin/freecadcmd")]
    found = sorted(p for pat in patterns for p in glob.glob(pat))
    return found[-1] if found else None


FREECAD = find_freecad()


def freecad(script, *env_pairs):
    r = subprocess.run([FREECAD, script], capture_output=True, text=True, errors="replace", timeout=600, stdin=subprocess.DEVNULL,
                       env={**os.environ, **dict(env_pairs)})
    return r.returncode, r.stdout + r.stderr


# ---------- small parts, one per feature type ----------
XY = {"origin": [0, 0, 0], "x_dir": [1, 0, 0], "normal": [0, 0, 1]}
XZ = {"origin": [0, 0, 0], "x_dir": [1, 0, 0], "normal": [0, -1, 0]}  # sketch v = global z


def top(z):
    return {"origin": [0, 0, z], "x_dir": [1, 0, 0], "normal": [0, 0, 1]}


def down(z):
    return {"origin": [0, 0, z], "x_dir": [1, 0, 0], "normal": [0, 0, -1]}


def poly(*pts):
    return [{"kind": "line", "p0": list(a), "p1": list(b)} for a, b in zip(pts, pts[1:] + pts[:1])]


def rect(x0, y0, x1, y1):
    return poly((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def circle(x, y, r):
    return [{"kind": "circle", "center": [x, y], "r": r}]


def slot(x0, x1, y, r):  # two lines and two tangent arcs, the first clockwise
    return [{"kind": "arc", "p0": [x0, y - r], "p1": [x0, y + r], "center": [x0, y], "ccw": False},
            {"kind": "line", "p0": [x0, y + r], "p1": [x1, y + r]},
            {"kind": "arc", "p0": [x1, y + r], "p1": [x1, y - r], "center": [x1, y], "ccw": False},
            {"kind": "line", "p0": [x1, y - r], "p1": [x0, y - r]}]


def sketch(i, plane, *loops):
    return {"id": i, "type": "sketch", "plane": plane, "loops": list(loops)}


def extrude(i, sk, op="new", depth=None, both=False):
    nd = {"id": i, "type": "extrude", "sketch": sk, "op": op, "end": "blind" if depth else "through_all"}
    if depth: nd["depth"] = depth
    if both: nd["both"] = True
    return nd


def revolve(i, sk, op, origin=(0, 0, 0), direction=(0, 0, 1)):
    return {"id": i, "type": "revolve", "sketch": sk, "op": op, "axis": {"origin": list(origin), "dir": list(direction)}}


def polar(i, seed, n):
    return {"id": i, "type": "circular_pattern", "seed": seed, "axis": {"origin": [0, 0, 0], "dir": [0, 0, 1]}, "n": n}


def mirror(i, seed, normal):
    return {"id": i, "type": "mirror", "seed": seed, "plane": {"origin": [0, 0, 0], "normal": list(normal)}}


def plate(w=60, h=40, t=10):
    return [sketch("sk_base", XY, rect(0, 0, w, h)), extrude("base", "sk_base", depth=t)]


def disc(t=8, r=40):
    return [sketch("sk_base", XY, circle(0, 0, r)), extrude("base", "sk_base", depth=t)]


SPLINE = [{"kind": "spline", "closed": True, "points": [[15, 20], [22, 27], [32, 22], [40, 28], [44, 18], [30, 12]]}]

OWN = {
    "own-extrude-add": plate() + [sketch("sk_boss", top(10), circle(30, 20, 8)), extrude("boss", "sk_boss", "add", 6)],
    "own-cut-blind": plate() + [sketch("sk_pocket", XY, slot(20, 40, 20, 6)), extrude("pocket", "sk_pocket", "cut", 4)],
    "own-hole": plate() + [sketch("sk_hole", down(10), circle(20, -20, 5)), extrude("hole", "sk_hole", "cut", 6)],  # down from the top face
    "own-through-all": plate() + [sketch("sk_hole", XY, circle(30, 20, 6), circle(45, 10, 3)), extrude("hole", "sk_hole", "cut")],
    "own-through-all-both": plate(t=20) + [sketch("sk_hole", top(12), circle(30, 20, 6)), extrude("hole", "sk_hole", "cut", None, True)],
    "own-nested-loops": [sketch("sk_base", XY, rect(0, 0, 60, 40), rect(10, 10, 50, 30), rect(20, 15, 40, 25)),
                         extrude("base", "sk_base", depth=5)],
    "own-two-solids": [sketch("sk_base", XY, rect(0, 0, 20, 20), rect(30, 0, 50, 20)), extrude("base", "sk_base", depth=5),
                       sketch("sk_hole", XY, circle(10, 10, 4), circle(40, 10, 4)), extrude("hole", "sk_hole", "cut")],
    "own-extrude-both": [sketch("sk_base", XY, rect(0, 0, 30, 20)), extrude("base", "sk_base", depth=12, both=True)],
    "own-revolve": [sketch("sk_base", XZ, poly((5, 0), (20, 0), (20, 6), (12, 6), (12, 25), (5, 25))), revolve("base", "sk_base", "new"),
                    sketch("sk_flange", XZ, rect(11, 14, 16, 18)), revolve("collar", "sk_flange", "add"),
                    sketch("sk_groove", XZ, rect(18, 2, 24, 4)), revolve("groove", "sk_groove", "cut")],
    "own-fillet": plate() + [{"id": "round", "type": "fillet", "r": 4, "edges": [[0, 0, 5], [60, 0, 5], [60, 40, 5], [0, 40, 5]]}],
    "own-chamfer": plate() + [{"id": "bevel", "type": "chamfer", "d": 2, "edges": [[30, 0, 10], [30, 40, 10]]}],
    "own-circular-pattern": disc() + [sketch("sk_hole", XY, circle(28, 0, 4)), extrude("hole", "sk_hole", "cut"),
                                      polar("holes", "hole", 6)],
    "own-mirror": disc() + [sketch("sk_hole", XY, circle(25, 10, 4)), extrude("hole", "sk_hole", "cut"),
                            mirror("other", "hole", (1, 0, 0))],
    "own-mirror-of-pattern": disc() + [sketch("sk_hole", XY, circle(28, 8, 3)), extrude("hole", "sk_hole", "cut"),
                                       polar("holes", "hole", 3), mirror("other", "holes", (0, 1, 0))],
    "own-pattern-of-mirror": disc() + [sketch("sk_hole", XY, circle(28, 6, 3)), extrude("hole", "sk_hole", "cut"),
                                       mirror("pair", "hole", (0, 1, 0)), polar("holes", "pair", 4)],
    "own-pattern-add": disc() + [sketch("sk_pin", top(8), circle(28, 0, 3)), extrude("pin", "sk_pin", "add", 5), polar("pins", "pin", 5)],
    "own-spline": plate() + [sketch("sk_cut", XY, SPLINE), extrude("cut", "sk_cut", "cut")],
    "own-import-base": [{"id": "stock", "type": "import", "step": "cad/base.step"},
                        sketch("sk_hole", XY, circle(20, 20, 5)), extrude("hole", "sk_hole", "cut"),
                        {"id": "round", "type": "fillet", "r": 3, "edges": [[0, 0, 5]]}],
    "own-import-fillet-first": [{"id": "stock", "type": "import", "step": "cad/base.step"},
                                {"id": "round", "type": "fillet", "r": 3, "edges": [[0, 0, 5]]}],
    "own-import-only": [{"id": "stock", "type": "import", "step": "cad/base.step"}],
}
SHELL = plate() + [{"id": "hollow", "type": "shell", "t": 2}]


def make_own(name, nodes, root):
    """A part folder holding cad/features.json and cad/part.step (that IR built by export.rebuild, the analysed body)."""
    from build123d import Box, Pos, export_step
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "cad"))
    if nodes[0]["type"] == "import":
        export_step(Pos(30, 20, 5) * Box(60, 40, 10), os.path.join(d, "cad", "base.step"))
    ir = {"version": 1, "units": "mm", "nodes": nodes}
    json.dump(ir, open(os.path.join(d, "cad", "features.json"), "w"))
    export_step(export.rebuild(ir, d), os.path.join(d, "cad", "part.step"))
    return d


# ---------- comparison ----------
def measure(step):
    import numpy as np
    from build123d import import_step
    shape = import_step(step)
    t = export.tris_of(shape.wrapped)
    v = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
    com = (v[:, None] * t.sum(1) / 4).sum(0) / v.sum()
    return export.mesh_props(t), com, len(shape.solids())


def differences(got, ref):
    """(volume difference %, problems) of rebuilt.step against the analysed body."""
    (pg, cg, ng), (pr, cr, nr) = measure(got), measure(ref)
    c = export.compare(pg, pr)
    dc = float(max(abs(cg - cr)))
    bad = []
    if abs(c["d_volume_pct"]) > 0.1: bad.append(f"volume {c['d_volume_pct']:+.3f} %")
    if c["d_bbox_mm"] > export.BBOX_TOL: bad.append(f"bounding box off by {c['d_bbox_mm']:.3f} mm")
    if dc > export.BBOX_TOL: bad.append(f"centre of mass off by {dc:.3f} mm")
    if ng != nr: bad.append(f"{ng} solids, expected {nr}")
    return c["d_volume_pct"], bad


TREE = '''import json, os, FreeCAD as App
doc = App.openDocument(os.environ["FCSTD"])
body = doc.getObject("Body")
sk = [o for o in doc.Objects if o.TypeId == "Sketcher::SketchObject"]
print("TREE " + json.dumps({"features": [[o.Label, o.TypeId] for o in body.Group if not o.TypeId.startswith(("PartDesign::Line", "PartDesign::Plane", "Sketcher"))],
    "dims": {s.Label: [c.Name for c in s.Constraints if c.Name] for s in sk},
    "base": bool(body.BaseFeature)}))
'''

# what must be in the tree for each node type (the MultiTransform stands for a pattern of a pattern)
TYPES = {"extrude": ("PartDesign::Pad", "PartDesign::Pocket"), "revolve": ("PartDesign::Revolution", "PartDesign::Groove"),
         "fillet": ("PartDesign::Fillet",), "chamfer": ("PartDesign::Chamfer",),
         "circular_pattern": ("PartDesign::PolarPattern", "PartDesign::MultiTransform"),
         "mirror": ("PartDesign::Mirrored", "PartDesign::MultiTransform")}


def check_part(name, d, tmp):
    """(features, volume difference % or None, problems, note) of one part folder."""
    ir = json.load(open(os.path.join(d, "cad", "features.json")))
    kinds = [n["type"] for n in ir["nodes"] if n["type"] != "sketch"]
    features = " ".join(f"{k}x{kinds.count(k)}" if kinds.count(k) > 1 else k for k in dict.fromkeys(kinds))
    r = testkit.run("export.py", d, "freecad")
    if r.returncode:
        return features, None, [f"export.py exit {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}"], ""
    out = os.path.join(d, "export", "freecad")
    rc, txt = freecad(os.path.join(out, "build_part.py"))
    if rc or not os.path.exists(os.path.join(out, "rebuilt.step")):
        return features, None, [f"FreeCAD exit {rc}: {txt.strip()[-600:]}"], ""
    dv, bad = differences(os.path.join(out, "rebuilt.step"), os.path.join(d, "cad", "part.step"))
    tree_py = os.path.join(tmp, "tree.py")
    open(tree_py, "w").write(TREE)
    rc, t = freecad(tree_py, ("FCSTD", os.path.join(out, "rebuilt.FCStd")))
    line = next((l for l in t.splitlines() if l.startswith("TREE ")), None)
    if rc or not line:
        return features, dv, bad + [f"rebuilt.FCStd could not be read: {t.strip()[-300:]}"], ""
    tree = json.loads(line[5:])
    have = dict(tree["features"])
    for n in ir["nodes"]:
        if n["type"] in TYPES and have.get(n["id"]) not in TYPES[n["type"]]:
            bad.append(f"no {n['type']} feature {n['id']} in the tree")
    notes = [f"sketch {s} has no dimensions" for s, names in tree["dims"].items() if not names]
    if "left without dimensions" in txt: bad.append("a sketch was left without dimensions")
    if tree["base"]: notes.append("base is an imported solid")
    return features, dv, bad, "; ".join(notes)


# ---------- change dimensions, recompute, compare ----------
CHANGE = '''import os, sys, FreeCAD as App
doc = App.openDocument(os.environ["FCSTD"])
def set_dim(sketch, value, to):  # the named dimension of this sketch that now has this value
    sk = doc.getObjectsByLabel(sketch)[0]
    names = [c.Name for c in sk.Constraints if c.Name and abs(c.Value - value) < 1e-9]
    assert names, (sketch, value, [(c.Name, c.Value) for c in sk.Constraints])
    sk.setDatum(names[0], App.Units.Quantity("%r mm" % to))
    print("CHANGED %s.%s: %g -> %g mm" % (sketch, names[0], value, to))
set_dim("sk_base", 60.0, 80.0)  # plate width
set_dim("sk_hole", 10.0, 16.0)  # hole diameter
set_dim("sk_hole", 20.0, 55.0)  # hole x
doc.getObjectsByLabel("base")[0].Length = 14  # plate thickness
doc.getObjectsByLabel("round")[0].Radius = 6  # fillet radius
doc.recompute()
assert not [o.Label for o in doc.Objects if "Invalid" in o.State], [o.Label for o in doc.Objects if "Invalid" in o.State]
doc.getObject("Body").Shape.exportStep(os.environ["OUT"])
'''


def dimension_part(w, t, hx, hd, r):
    return plate(w=w, t=t) + [sketch("sk_hole", XY, circle(hx, 20, hd / 2)), extrude("hole", "sk_hole", "cut"),
                              {"id": "round", "type": "fillet", "r": r, "edges": [[0, 0, t / 2], [w, 0, t / 2]]}]


def check_change(tmp):
    d = make_own("own-change", dimension_part(60, 10, 20, 10, 3), tmp)
    _, _, bad, _ = check_part("own-change", d, tmp)
    assert not bad, ("own-change before the change", bad)
    py, got = os.path.join(tmp, "change.py"), os.path.join(tmp, "changed.step")
    open(py, "w").write(CHANGE)
    rc, txt = freecad(py, ("FCSTD", os.path.join(d, "export", "freecad", "rebuilt.FCStd")), ("OUT", got))
    assert rc == 0 and os.path.exists(got), txt[-1500:]
    print("\n".join(l for l in txt.splitlines() if l.startswith("CHANGED")))
    want = make_own("own-changed", dimension_part(80, 14, 55, 16, 6), tmp)  # the same part built at the new sizes
    dv, bad = differences(got, os.path.join(want, "cad", "part.step"))
    assert not bad, ("after the change", bad)
    print(f"width 60 -> 80, hole 10 -> 16 at x 20 -> 55, thickness 10 -> 14, fillet 3 -> 6: matches the part built at that size ({dv:+.4f} % volume)")


def main(only):
    if not FREECAD:
        print("SKIP: FreeCAD not found, so the FreeCAD rebuild was not checked (install FreeCAD or set FREECAD_CMD to FreeCADCmd)")
        return 0
    print("FreeCAD:", FREECAD)
    tmp = tempfile.mkdtemp(prefix="freecad-")
    parts = os.path.join(testkit.APP, "parts")
    repo = sorted(n for n in os.listdir(parts) if os.path.exists(os.path.join(parts, n, "cad", "features.json")))
    no_ir = sorted(n for n in os.listdir(parts) if os.path.exists(os.path.join(parts, n, "cad", "part.py")) and n not in repo)
    failed, rows = [], []
    try:
        for name in [n for n in repo + list(OWN) if not only or n in only]:
            d = make_own(name, OWN[name], tmp) if name in OWN else str(testkit.copy_part(name, tmp))
            features, dv, bad, note = check_part(name, d, tmp)
            rows.append(f"| {name} | {features} | {'-' if dv is None else f'{dv:+.4f} %'} | {'; '.join(bad) or 'match'}{f' ({note})' if note else ''} |")
            print(rows[-1], flush=True)
            if bad: failed.append(name)
        if not only:
            d = make_own("own-shell", plate(), tmp)  # a feature the IR does not have: refused by name, nothing written
            json.dump({"version": 1, "units": "mm", "nodes": SHELL}, open(os.path.join(d, "cad", "features.json"), "w"))
            r = testkit.run("export.py", d, "freecad")
            assert r.returncode == 5 and "'shell' is not supported" in r.stdout + r.stderr, (r.returncode, r.stdout + r.stderr)
            assert not os.path.exists(os.path.join(d, "export", "freecad", "build_part.py"))
            print("shell: refused by name (exit 5): ok")
            check_change(tmp)
            print(f"no FreeCAD script, part.py without cad/features.json ({len(no_ir)}): {', '.join(no_ir)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n".join(["| part | features | volume difference | result |", "|---|---|---|---|"] + rows))
    print(f"FreeCAD rebuild: {len(rows) - len(failed)} of {len(rows)} parts match" + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
