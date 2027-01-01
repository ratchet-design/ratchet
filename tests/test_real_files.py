"""What large files from real CAD work need: the picture of a new shape comes also when the fine one takes too long, and the page finds the face under the pointer without looking at every triangle.
Run from app/: python tests/test_real_files.py"""
import ast, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from testkit import FAIL, ok

HERE = Path(__file__).resolve().parents[1]


def drawing():  # engine.draw_cad with a mesher that never finishes the fine picture
    src = (HERE / "engine.py").read_text(encoding="utf-8"); f = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "draw_cad"); asked = []
    def apart(step, split, ids, sizes, limit):
        asked.append((sizes, limit))
        if len(asked) == 1: raise subprocess.TimeoutExpired("viz.py", limit)
        return "V", "tr", "fd"
    ns = {"viz": SimpleNamespace(_tessellate_apart=apart), "subprocess": subprocess, "DRAW_S": 30, "MANY": 1500}; exec(ast.get_source_segment(src, f), ns)
    try: r = ns["draw_cad"]("part.step")
    except subprocess.TimeoutExpired as ex: r = repr(ex)
    ok("the picture that takes too long is drawn once more, coarser and with more time", r == ("V", "tr", "fd") and len(asked) == 2 and len(asked[1][0]) == 3 and asked[1][1] > asked[0][1], (r, asked))
    asked[:] = [0]; r = ns["draw_cad"]("part.step", (), 2235); ok("with thousands of faces the coarser picture is drawn at once", r == ("V", "tr", "fd") and len(asked) == 2 and len(asked[1][0]) == 3, (r, asked))


def coarser():  # a block and a thin pin: the third size makes fewer triangles, and leaves the others as they were
    sys.path.insert(0, str(HERE)); import tempfile, os, viz, gmsh
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "pin.step"); gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0); gmsh.model.occ.addBox(0, 0, 0, 100, 100, 100); gmsh.model.occ.addCylinder(150, 50, 0, 0, 0, 100, 1.5); gmsh.model.occ.synchronize(); gmsh.write(f); gmsh.finalize()
        n = [len(viz._tessellate_step(f, (), None, 1, s)[1]) for s in ((12, 60), (12, 60, 400), (12, 60, 100))]
    ok("the third size is the smallest triangle: fewer of them", n[0] == n[1] > 1.1 * n[2], n)


def surfaces_only():  # a file with a sheet and no solid: it opens, says what it needs, and is calculated as a thin sheet
    import json, os, tempfile; sys.path.insert(0, str(HERE)); import contract, studio
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sheet"; [(p / k).mkdir(parents=True) for k in ("cad", "inputs")]; (p / "brief.json").write_text("{}"); (p / "cad" / "part.py").write_text(contract.STEP_STUB, encoding="utf-8")
        subprocess.run([sys.executable, "-c", "import sys; from build123d import *; export_step(Pos(0, 0, 5) * Rectangle(40, 20).face(), sys.argv[1])", str(p / "inputs" / "part.step")], check=True, capture_output=True, timeout=60)
        run = lambda mode=(), say=None: subprocess.run([sys.executable, str(HERE / "engine.py"), str(p), *mode], cwd=HERE, env={**os.environ, "ENGINE_LOCK_HELD": "1"}, input=say, capture_output=True, text=True, encoding="utf-8", timeout=100)
        s = {"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 3, "auto_passes": 0}, "bcs": [{"region": {"box": {"x": [-20.1, -19]}}, "dofs": [1, 2, 3]}],
             "loads": [{"type": "force", "region": {"box": {"x": [19, 20.1]}}, "vector": [0, 0, -10]}], "probes": {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm_max", "sf_required": 1.0}}
        put = lambda x: (p / "setup.json").write_text(json.dumps(x), encoding="utf-8")
        put(s); r = run(); ok("a first run says so too, and tries no other mesh", r.returncode == 5 and contract.BARE in r.stdout and "trying again" not in r.stdout, (r.returncode, r.stdout[-600:])); (p / "setup.json").unlink()
        r = run(["faces"]); ok("a file with surfaces only opens with its picture", r.returncode == 0 and (p / "viz" / "cad.json").exists() and len(json.loads((p / "cad" / "faces.json").read_text(encoding="utf-8"))) == 1, (r.returncode, r.stdout[-600:]))
        ok("the page offers the thin sheet, also away from the origin", studio.thin(p) == {"surface": True}, studio.thin(p))
        r = run(["check"], json.dumps(s)); e = [x[7:] for x in r.stdout.splitlines() if x.startswith("ERROR: ")]; ok("without a thin sheet the check says what it needs, and the setup can be kept", r.returncode == 5 and e == [contract.BARE] and not contract.mistakes(e), r.stdout)
        ok("the page says the same sentence", contract.BARE in (HERE / "console/static/studio/items.js").read_text(encoding="utf-8"))
        s["shell"] = {"faces": "all", "thickness_mm": 2}; r = run(["check"], json.dumps(s)); ok("with one the check takes it", r.returncode == 0, r.stdout)
        put(s); r = run(); f = p / "results.json"; ok("and it is solved", r.returncode in (0, 1) and f.exists() and json.loads(f.read_text(encoding="utf-8"))["levels"]["fine"]["probes"]["vm_max"] > 1, (r.returncode, r.stdout[-600:]))


if __name__ == "__main__":
    drawing(); coarser(); surfaces_only(); print(f"\n{len(FAIL)} failed" if FAIL else "\nall passed"); sys.exit(1 if FAIL else 0)
