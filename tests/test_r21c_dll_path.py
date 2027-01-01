"""R21c: an environment's python started without activation (not under `pixi run`) must still run numpy's BLAS/LAPACK.
Without <env>/Library/bin first on PATH the call dies with exit code 3228369023 (0xC06D007F, delay-load procedure not found).
oskit.fix_dll_path (run on `import oskit`, which every program does before numpy) puts it there, for this process and every child.
Run: python -m pytest -q tests/test_r21c_dll_path.py   (any python; it starts the pixi environment's python directly)
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import testkit  # noqa: E402

PIXI_PY = testkit.pixi_python()
pytestmark = pytest.mark.skipif(os.name != "nt" or not PIXI_PY, reason="Windows env python only")
APP = Path(__file__).resolve().parent.parent
DET = "import numpy as np; print(np.linalg.det(np.eye(3)))"
BARE = {"SystemRoot": os.environ.get("SystemRoot", "C:\\Windows"), "PATH": os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32")}   # no env dirs, as a shortcut or service starts it


def run(code, env=BARE):
    return subprocess.run([str(PIXI_PY), "-c", code], env=env, cwd=APP, capture_output=True, text=True, timeout=120)


def test_after_the_helper_numpy_linalg_works():
    r = run(f"import sys; sys.path.insert(0, {str(APP)!r}); import oskit; {DET}")
    assert r.returncode == 0 and r.stdout.strip() == "1.0", (r.returncode, r.stdout, r.stderr[-300:])


def test_a_child_started_by_a_fixed_process_inherits_it():
    """The server starts the engine and mesher with sys.executable and no activation: the child needs no helper of its own."""
    child = DET.replace('"', '\\"')
    r = run(f"import sys, subprocess; sys.path.insert(0, {str(APP)!r}); import oskit; "
            f"p = subprocess.run([sys.executable, '-c', \"{child}\"], capture_output=True, text=True); print(p.returncode, p.stdout.strip())")
    assert r.stdout.strip() == "0 1.0", (r.stdout, r.stderr[-300:])


def test_entry_programs_import_oskit_before_numpy():
    """Every program that imports numpy at its top gets the fix first (engine, topo, pics, viz, frame, recon, size, connections, ratchet)."""
    for f in ("engine", "topo", "pics", "viz", "frame", "recon", "size", "connections"):
        src = (APP / f"{f}.py").read_text(encoding="utf-8")
        assert src.index("import oskit") < src.index("import numpy"), f
    assert "import oskit" in (APP / "ratchet.py").read_text(encoding="utf-8")
