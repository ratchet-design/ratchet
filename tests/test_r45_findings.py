"""Regression checks for the round-45 e2e findings. Run from the repository folder: pixi run python tests/test_r45_findings.py
F1 the part bundle carries the library keys of the brief's and the setup's material ("steel" and "A36" are one entry);
F3 an MCP run refused at the node limit reads as a refusal, not "invalid setup";
F6 a profile wall cut by an extruded spline is named (SurfaceOfExtrusion), not "Unknown"."""
import json, subprocess, sys, tempfile, time
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
import server as console  # noqa: E402


# one library entry, two names
k = console.material_keys({"material": "steel"}, {"material": {"name": "A36", "E_MPa": 200000}})
check("F1 steel and A36 resolve to one key", k == {"brief": "A36", "setup": "A36"}, k)
k = console.material_keys({"material": "steel"}, {"material": {"name": "6061-T6"}})
check("F1 a different library material keeps its own key", k["brief"] == "A36" and k["setup"] not in (None, "A36"), k)
check("F1 unknown names and missing setup give None", console.material_keys({"material": "unobtainium"}, None) == {"brief": None, "setup": None})

# the MCP job state of a node-limit refusal
try:
    import mcp_server as M
except Exception as ex:  # the MCP SDK is not installed
    M = None; print(f"F3 skipped (no MCP SDK here: {ex})")
if M:
    with tempfile.TemporaryDirectory() as td:
        pd = Path(td) / "p"; (pd / ".mcp").mkdir(parents=True); (pd / "inputs").mkdir()
        (pd / "inputs" / "part.step").write_text("x")
        (pd / ".mcp" / "job.json").write_text(json.dumps({**console.oskit.process(), "started": time.time()}))
        (pd / ".mcp" / "rc").write_text("5")
        (pd / ".mcp" / "engine.out").write_text("[mesh] ERROR: [coarse] NODE_LIMIT level=coarse nodes=1009128 cap=500000 size_mm=3.0: the coarse mesh at mesh.size_mm 0.9 mm has 1009128 nodes, over this account's limit of 500000\n")
        st, det = M.state(pd)
        check("F3 a node-limit refusal is labelled a refusal, not an invalid setup", "refused before any solve" in det and "invalid setup" not in det, det)
        (pd / ".mcp" / "engine.out").write_text("[setup] ERROR: invalid setup.json: bcs[0] unknown region\n")
        st, det = M.state(pd)
        check("F3 a real invalid setup keeps its label", "invalid setup" in det, det)

# an extruded spline wall gets a type name
try:
    import gmsh
except ImportError:
    gmsh = None; print("F6 skipped (no gmsh here)")
if gmsh:
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td) / "part"; (wd / "inputs").mkdir(parents=True); (wd / "cad").mkdir()
        gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
        b = o.addBox(0, 0, 0, 18, 90, 40)
        pts = [o.addPoint(-1, 30 + 12 * __import__("math").cos(t / 8 * 6.283185), 20 + 9 * __import__("math").sin(t / 8 * 6.283185)) for t in range(8)]
        c = o.addBSpline(pts + [pts[0]]); w = o.addCurveLoop([c]); s = o.addPlaneSurface([w])
        ex = o.extrude([(2, s)], 20, 0, 0)
        o.cut([(3, b)], [d for d in ex if d[0] == 3]); o.synchronize(); gmsh.write(str(wd / "inputs" / "part.step")); gmsh.finalize()
        (wd / "cad" / "part.py").write_text(console.STEP_STUB)
        r = subprocess.run([sys.executable, str(HERE / "engine.py"), str(wd), "faces"], capture_output=True, text=True, timeout=300)
        faces = json.loads((wd / "cad" / "faces.json").read_text()) if (wd / "cad" / "faces.json").exists() else []
        types = sorted({f["type"] for f in faces})
        check("F6 no face is typed Unknown", faces and "Unknown" not in types, (types, r.stderr[-400:]))
        check("F6 the spline wall reads SurfaceOfExtrusion", "SurfaceOfExtrusion" in types, types)

# a cutout ring that hugs the domain edge is moved just outside it (no sliver faces, no bulge past the domain)
try:
    import recon
    from shapely.geometry import Point, Polygon, box
except ImportError as ex:
    recon = None; print(f"F6 cut_ring skipped ({ex})")
if recon:
    D = box(0, 0, 90, 40)
    ring = [[47.0, -0.001], [46.5, 0.02], [46.3, 0.3], [46.3, 5.0], [30.0, 5.0], [30.0, -7.0], [48.8, -7.0], [48.85, -0.11]]
    s_ = 0.4; eps_ = 0.125 * s_  # the step and the eps profile_ir uses for a cutout (recon.cut_ring is that expression)
    out = recon.cut_ring(Polygon(ring), D, 0.0, s_)
    near_in = [p for p in out if D.contains(Point(p)) and D.boundary.distance(Point(p)) < eps_ - 1e-6]
    check("F6 no cutout point sits inside the domain within eps of its edge", not near_in, near_in[:3])
    moved = [p for p in out if not D.contains(Point(p)) and abs(D.boundary.distance(Point(p)) - eps_) < 1e-3]
    check("F6 the points that hugged the edge sit eps outside it", len(moved) >= 2, out)

print("FAILED" if FAIL else "all r45 checks passed"); sys.exit(1 if FAIL else 0)
