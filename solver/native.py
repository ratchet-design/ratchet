"""Build the Ratchet Solver and the Ratchet Mesher from source and put them into native/, where the app finds them.

Run from the folder of the app:   pixi run native
Needs fastsolve/ and fastmesh/ beside the app's files, or one folder up. Each brings its own compiler through pixi. The mesher runs on the
Python of this environment; its manifest names its source folder, so that folder stays where it is.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = next((d for d in (APP, APP.parent) if (d / "fastsolve" / "pixi.toml").is_file() and (d / "fastmesh" / "pixi.toml").is_file()), None)
OUT = APP / "native"
EXE = ".exe" if os.name == "nt" else ""


def manifest(src, name, **own):
    (OUT / name).write_text(json.dumps({**json.loads((ROOT / src / name).read_text(encoding="utf-8")), **own}, indent=2) + "\n", encoding="utf-8")


def main():
    if ROOT is None: sys.exit(f"fastsolve/ and fastmesh/ were not found in {APP} or {APP.parent}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PIXI_", "CONDA_", "PYTHON"))}  # of this environment, not of theirs
    pixi = os.environ.get("PIXI_EXE") or shutil.which("pixi") or str(Path.home() / ".pixi" / "bin" / f"pixi{EXE}")
    for d in ("fastsolve", "fastmesh"):
        print(f"Building {d} ...", flush=True)
        if subprocess.run([pixi, "run", "--frozen", "build"], cwd=ROOT / d, env=env).returncode: sys.exit(f"{d} was not built; the lines above say why")
    (OUT / "solver").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "fastsolve" / "build" / f"fastsolve{EXE}", OUT / "solver")
    if sys.platform != "darwin":  # experimental, and switched off until the user switches it on: Ratchet works without it
        print("Building the GPU program ...", flush=True)
        if subprocess.run([pixi, "run", "--frozen", "build-gpu"], cwd=ROOT / "fastsolve", env=env).returncode: print("The GPU program was not built; the processor solves everything.")
        else:
            shutil.copy2(ROOT / "fastsolve" / "ocl" / "build" / f"fastsolve_ocl{EXE}", OUT / "solver")
            for d in ("ocl", "gpu"): shutil.copytree(ROOT / "fastsolve" / d / "kernels", OUT / "solver" / "kernels", dirs_exist_ok=True)
    manifest("fastsolve", "external.json", program=f"solver/fastsolve{EXE}")
    manifest("fastmesh", "external-mesher.json", program=sys.executable, args=["-I", str(ROOT / "fastmesh" / "program.py")])
    print(f"The Ratchet Solver and the Ratchet Mesher are in {OUT}. Restart Ratchet to use them.")


if __name__ == "__main__": main()
