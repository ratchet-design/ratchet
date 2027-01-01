"""Regression check for the round-44 e2e findings. Run from the repository folder: pixi run python tests/test_r44_findings.py
F1 inspect's face list gives a cylinder face its CAD radius, so the console's face card never fits one from a mesh (Ø 10 bore read 91.52)."""
import json, subprocess, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "console"))
import server as console  # noqa: E402  (STEP_STUB: cad/part.py of an uploaded part)
import gmsh  # noqa: E402


with tempfile.TemporaryDirectory() as td:
    wd = Path(td) / "part"; (wd / "inputs").mkdir(parents=True); (wd / "cad").mkdir()
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    b = gmsh.model.occ.addBox(0, 0, 0, 18, 90, 40); c = gmsh.model.occ.addCylinder(0, 76, 20, 18, 0, 0, 5)   # an 18 mm plate with a Ø 10 bore
    gmsh.model.occ.cut([(3, b)], [(3, c)]); gmsh.model.occ.synchronize(); gmsh.write(str(wd / "inputs" / "part.step")); gmsh.finalize()
    (wd / "cad" / "part.py").write_text(console.STEP_STUB)
    r = subprocess.run([sys.executable, str(HERE / "engine.py"), str(wd), "faces"], capture_output=True, text=True, timeout=300)
    faces = json.loads((wd / "cad" / "faces.json").read_text()) if (wd / "cad" / "faces.json").exists() else []
    cyl = [f for f in faces if f["type"] == "Cylinder"]
    check("F1 the bore face carries its CAD radius 5 mm", len(cyl) >= 1 and all(abs(f.get("radius", 0) - 5) < 1e-6 for f in cyl), (r.stderr[-400:], cyl))
    check("F1 planar faces get no radius", all("radius" not in f for f in faces if f["type"] == "Plane"), faces)

print("FAILED" if FAIL else "all r44 checks passed"); sys.exit(1 if FAIL else 0)
