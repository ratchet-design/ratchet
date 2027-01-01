"""Export check: parts/export-plate-01 (sketch base, line/arc/circle/spline cutouts, through-all cut, 4x pattern, mirrored
blind cut), parts/export-plate-02 (STEP-import base) and parts/export-turned-01 (revolve base, cross-hole cut, fillet, chamfer) through export.py natively, in temp copies.
Checks: exit 0, every file written, IR rebuild and every re-import match, manifest hashes, DXF loops and closure, SolidPilot
validate() on the SOLIDWORKS graph (revolve/fillet/chamfer nodes present for the turned part), the Fusion/FreeCAD/Onshape scripts compile and
mention revolve/fillet/chamfer, Onshape @key references point backwards, no per-tool base.step copies (one STEP in export/);
a perturbed IR exits 1 with no native rebuild, an unsupported node or an ambiguous fillet edge point exits 5.
Usage (from the repository folder): pixi run python tests/test_export.py"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile
import testkit

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(APP, "..", "tools", "solidpilot", "compiler", "solidworks"))
try:
    from pycompiler.ir_schema import validate  # SolidPilot's own structural check
except ImportError:
    validate = None
    print("note: tools/solidpilot not present; skipping SolidPilot ir_schema.validate()")

NEUTRAL = ["part.step", "part.iges", "part.stl", "part.3mf", "part.brep", "features.json", "check.json", "manifest.json"]
NATIVE = ["fusion/build_part.py", "fusion/README.md", "onshape/features.json", "onshape/push.py", "onshape/README.md",
          "solidworks/feature_graph.json", "solidworks/README.md", "freecad/build_part.py", "freecad/README.md"]
tmp = tempfile.mkdtemp(prefix="export-")


ALL = ("neutral", "fusion", "onshape", "solidworks", "freecad")  # export.py's default is neutral only (native rebuilds are experimental), so the checks below ask for every target


def run(name, src=None, edit=None, targets=ALL, drop_ir=False):
    dst = os.path.join(tmp, name)
    shutil.copytree(os.path.join(APP, "parts", src or name), dst, ignore=shutil.ignore_patterns("export", "report.md", "log.jsonl"))
    if drop_ir:
        os.remove(os.path.join(dst, "cad", "features.json"))
    elif edit:
        f = os.path.join(dst, "cad", "features.json"); ir = json.load(open(f)); edit(ir); json.dump(ir, open(f, "w"))
    r = testkit.run("export.py", dst, *targets)
    return r.returncode, os.path.join(dst, "export"), r.stdout + r.stderr


def host_checks():  # host-side input checks: each exits before any CAD import, so no CAD library is needed
    def host_run(ir, brief=None, outside=True):
        d = os.path.join(tmp, "host-" + str(abs(hash(json.dumps(ir, sort_keys=True)))) + str(brief is not None))
        os.makedirs(os.path.join(d, "cad")); open(os.path.join(d, "cad", "part.step"), "w").write("ISO-10303-21;\nEND-ISO-10303-21;\n")
        if outside: open(os.path.join(os.path.dirname(d), "outside.step"), "w").write("ISO-10303-21;\nEND-ISO-10303-21;\n")
        json.dump(ir, open(os.path.join(d, "cad", "features.json"), "w"))
        if brief is not None: json.dump(brief, open(os.path.join(d, "brief.json"), "w"))
        r = subprocess.run([sys.executable, os.path.join(APP, "export.py"), d, "fusion"], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr
    # an import step outside the part folder is refused (exit 5), not read and copied into export/
    rc, txt = host_run({"version": 1, "units": "mm", "nodes": [{"id": "a", "type": "import", "step": "../outside.step"}]})
    assert rc == 5 and "not found in the part folder" in txt, (rc, txt[-400:])
    print("import step outside the part folder: exit 5: ok")
    # a non-string sketch id in the IR is an invalid IR (exit 5), not an uncaught TypeError (exit 1)
    rc, txt = host_run({"version": 1, "units": "mm", "nodes": [{"id": "a", "type": "import", "step": "cad/part.step"},
                                                                {"id": "b", "type": "extrude", "sketch": ["x"], "op": "new", "end": "blind", "depth": 1}]}, outside=False)
    assert rc == 5 and "invalid cad/features.json" in txt and "TypeError" in txt, (rc, txt[-400:])
    print("non-string sketch id in the IR: exit 5: ok")
    # a brief.json that is a JSON list is ignored, as an unreadable one is; it must not crash on .get (exit 1)
    rc, txt = host_run({"version": 1, "units": "mm", "nodes": [{"id": "a", "type": "import", "step": "cad/part.step"}]}, brief=[1, 2], outside=False)
    assert rc != 1 and "AttributeError" not in txt, (rc, txt[-400:])
    print("brief.json that is a JSON list: no crash: ok")


host_checks()
try:
    for name, dxf, base in (("export-plate-01", {"OUTER": 1, "CUTOUT": 15}, False), ("export-plate-02", None, True), ("export-turned-01", None, False)):
        rc, out, txt = run(name)
        assert rc == 0, (name, rc, txt[-2000:])
        want = NEUTRAL + NATIVE + (["part.dxf"] if dxf else []) + (["base.step"] if base else [])  # a base other than the analysed body is one shared copy in export/
        for f in want:
            assert os.path.getsize(os.path.join(out, f)) > 0, (name, f)
        chk = json.load(open(os.path.join(out, "check.json")))
        assert chk["ir_rebuild"]["match"] and abs(chk["ir_rebuild"]["d_volume_pct"]) < 0.1, chk["ir_rebuild"]
        for k in ("step", "iges", "brep", "stl", "3mf"):
            assert chk[k]["match"], (name, k, chk[k])
        assert all(v.startswith("written") for v in chk["native"].values()), chk["native"]
        if dxf:
            d = chk["dxf"]
            assert d["match"] and d["closed"] and d["loops"] == dxf and abs(d["area_mm2"] / d["section_area_mm2"] - 1) < 1e-3, d
        else:
            assert "dxf" not in chk and not os.path.exists(os.path.join(out, "part.dxf")), "non-profile part got a DXF"
        man = json.load(open(os.path.join(out, "manifest.json")))
        assert sorted(f["path"] for f in man["files"]) == sorted(f for f in want if f != "manifest.json"), man["files"]
        for f in man["files"]:
            assert hashlib.sha256(open(os.path.join(out, f["path"]), "rb").read()).hexdigest() == f["sha256"], f
        g = json.load(open(os.path.join(out, "solidworks", "feature_graph.json")))
        if validate is not None: assert validate(g) == [], validate(g)
        types = [n["type"] for n in g["nodes"]]
        assert types[:2] == (["sketch", "revolve"] if name == "export-turned-01" else ["sketch", "extrude"]), g["nodes"][:2]
        assert not any(os.path.exists(os.path.join(out, d, "base.step")) for d in ("fusion", "onshape", "solidworks", "freecad")), "per-tool base.step copy"
        if name == "export-turned-01":
            assert types.count("fillet") == 1 and types.count("chamfer") == 1 and "revolve" in types, types
            for f in ("fusion/build_part.py", "freecad/build_part.py"):
                src = open(os.path.join(out, f)).read()
                assert all(w in src for w in ("revolve" if "fusion" in f else "Revolution", "ill", "hamfer")), f
            assert {"revolve", "fillet", "chamfer"} <= {fe["feature"]["featureType"] for fe in json.load(open(os.path.join(out, "onshape", "features.json")))["features"] if fe["feature"]["btType"] == "BTMFeature-134"}
        if base:
            assert json.load(open(os.path.join(out, "onshape", "features.json")))["base_step"] == "../base.step"
            assert "../base.step" in open(os.path.join(out, "fusion", "build_part.py")).read()
        for f in ("fusion/build_part.py", "freecad/build_part.py", "onshape/push.py"):
            src = open(os.path.join(out, f)).read()
            compile(src, f, "exec")
            if f == "freecad/build_part.py": assert "tessellate(0.01)" in src, "FreeCAD rebuild should use tessellated volume"
        keys = []
        for f in json.load(open(os.path.join(out, "onshape", "features.json")))["features"]:
            for ref in re.findall(r"@([A-Za-z0-9_]+)", json.dumps(f["feature"])):
                assert ref in keys, (f["key"], ref)
            keys.append(f["key"])
        rep = open(os.path.join(tmp, name, "report.md")).read()
        assert "<!-- export:begin -->" in rep and "**match**" in rep, rep
        print(f"{name}: ok  IR {chk['ir_rebuild']['d_volume_pct']:+.5f} %  stl {chk['stl']['d_volume_pct']:+.4f} %"
              + (f"  dxf {d['loops']}" if dxf else "  no dxf (not a profile)"))

    def grow_hole(ir): ir["nodes"][2]["loops"][0][0]["r"] = 4.5  # plate-01 sk1 circle r 4 -> 4.5: no longer the analysed part
    rc, out, txt = run("export-mismatch", "export-plate-01", grow_hole)
    chk = json.load(open(os.path.join(out, "check.json")))
    assert rc == 1 and not chk["ir_rebuild"]["match"] and os.path.exists(os.path.join(out, "part.step")), (rc, txt[-800:])
    assert not any(os.path.exists(os.path.join(out, t)) for t in ("fusion", "onshape", "solidworks", "freecad")), "native rebuild written on mismatch"
    assert not os.path.exists(os.path.join(out, "features.json")) and not os.path.exists(os.path.join(out, "part.dxf")), "features.json shipped on IR mismatch"
    assert "cad/features.json" in txt and "%" in txt, (txt[-800:])  # the die message names the file and the % difference
    rc, _, txt = run("export-bad", "export-plate-01", lambda ir: ir["nodes"].append({"id": "f1", "type": "shell", "t": 2}))
    assert rc == 5 and "shell" in txt, (rc, txt[-500:])
    rc, _, txt = run("export-bad-edge", "export-turned-01", lambda ir: ir["nodes"][-2].update(edges=[[10, 0, 20]]))  # a seam vertex: the circle and the seam line both pass through it
    assert rc == 5 and "edges of the body" in txt, (rc, txt[-500:])
    rc, out, txt = run("export-self-import", "export-turned-01", lambda ir: ir.update(nodes=[{"id": "base", "type": "import", "step": "cad/part.step"}]))
    assert rc == 0 and json.load(open(os.path.join(out, "onshape", "features.json")))["base_step"] == "../part.step" and not os.path.exists(os.path.join(out, "base.step")), (rc, txt[-500:])
    assert not any(os.path.exists(os.path.join(out, d, "base.step")) for d in ("fusion", "onshape", "solidworks", "freecad")), "base.step copied"

    no_ir_files = [f for f in NEUTRAL if f != "features.json"]
    rc, out, txt = run("export-no-ir-all", "export-turned-01", drop_ir=True)
    assert rc == 0 and "cad/features.json missing" in txt, (rc, txt[-800:])
    for f in no_ir_files:
        assert os.path.getsize(os.path.join(out, f)) > 0, ("export-no-ir-all", f)
    assert not os.path.exists(os.path.join(out, "features.json")) and not os.path.exists(os.path.join(out, "part.dxf"))
    assert not any(os.path.exists(os.path.join(out, t)) for t in ("fusion", "onshape", "solidworks", "freecad")), "native rebuild written without IR"
    chk = json.load(open(os.path.join(out, "check.json")))
    assert "ir_rebuild" not in chk and all(chk[k]["match"] for k in ("step", "iges", "brep", "stl", "3mf")), chk
    assert set(chk["native"]) == {"fusion", "onshape", "solidworks", "freecad"} and all(v.startswith("skipped:") for v in chk["native"].values()), chk["native"]
    man = json.load(open(os.path.join(out, "manifest.json")))
    assert sorted(f["path"] for f in man["files"]) == sorted(f for f in no_ir_files if f != "manifest.json"), man["files"]
    rep = open(os.path.join(tmp, "export-no-ir-all", "report.md")).read()
    assert "<!-- export:begin -->" in rep and "cad/features.json" in rep, rep

    rc, out, txt = run("export-no-ir-neutral", "export-turned-01", targets=("neutral",), drop_ir=True)
    assert rc == 0 and "cad/features.json missing" in txt, (rc, txt[-800:])
    chk = json.load(open(os.path.join(out, "check.json")))
    assert "ir_rebuild" not in chk and chk["native"] == {} and all(chk[k]["match"] for k in ("step", "iges", "brep", "stl", "3mf")), chk

    d0 = os.path.join(tmp, "export-turned-01"); os.remove(os.path.join(d0, "cad", "features.json"))  # rerun neutral on a folder whose export/ has native rebuilds from the IR
    r = testkit.run("export.py", d0, "neutral")
    chk = json.load(open(os.path.join(d0, "export", "check.json")))
    assert r.returncode == 0 and not any(os.path.exists(os.path.join(d0, "export", t)) for t in ("fusion", "onshape", "solidworks", "freecad")) and all(v.startswith("skipped:") for v in chk["native"].values()), (r.returncode, chk.get("native"))
    print("no-IR neutral rerun removes stale native rebuilds: ok")
    rc, out, txt = run("export-default", "export-turned-01", targets=())  # no targets: neutral only, even with an IR
    chk = json.load(open(os.path.join(out, "check.json")))
    assert rc == 0 and chk["native"] == {} and not any(os.path.exists(os.path.join(out, t)) for t in ALL[1:]), (rc, chk.get("native"), txt[-500:])
    print("no targets: neutral only, no native rebuild: ok")
    rc, _, txt = run("export-no-ir-native", "export-turned-01", targets=("fusion",), drop_ir=True)
    assert rc == 5 and "cad/features.json missing" in txt, (rc, txt[-500:])
    print("no-IR neutral (all + neutral exit 0, native-only exit 5): ok")
    print("mismatch exit 1, unsupported node exit 5, ambiguous fillet point exit 5: ok")
    print("all export tests passed")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
