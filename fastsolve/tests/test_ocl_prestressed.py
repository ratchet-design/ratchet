"""Modes of a part under load on the GPU (fastsolve_ocl --backend ocl, FS_MODAL_OCL=1) against the CPU: the frequencies to 1e-5, and the
steps have to have been taken on the device. Skipped without the OpenCL build (ocl/build) or without a usable GPU.
Another build: FASTSOLVE_OCL=<path of the program>."""
import json, os, subprocess

import pytest

import test_prestressed_modes as tp
from test_modal import make_c3d10_block

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.environ.get("FASTSOLVE_OCL") or os.path.join(HERE, "..", "ocl", "build", "fastsolve_ocl" + (".exe" if os.name == "nt" else ""))
SPIN = f"*DLOAD\nEALL, CENTRIF, {tp.SPIN**2:g}, 0., 0., 0., 0., 0., 1.\n"
PULL, PUSH = {"P": 200000.0}, {"P": -16000.0}  # 500 and -40 MPa
ON = "the device has the stiffness under the preload"


def bent(mesh):  # the outer half with curved edges, the rest straight: the device has a kernel for each
    out = []
    for l in mesh["nodes_str"].splitlines():
        n, x, y, z = l.split(","); s = max(0.0, float(x) - 100.0)
        out.append(f"{n},{x},{float(y) + 1e-4 * s * s:.9g},{z}\n")
    return {**mesh, "nodes_str": "".join(out)}


@pytest.fixture
def solve(tmp_path, monkeypatch):
    if not os.path.exists(EXE): pytest.skip("no OpenCL build")
    monkeypatch.setitem(vars(tp), "BEAM", bent(make_c3d10_block(20, 4, 4, 200.0, 20.0, 20.0)))

    def go(backend, load, **env):
        (tmp_path / "job.inp").write_text(tp.beam(**{"P": 0, **load}))
        tol = ["--tol", "1e-9"] if backend == "cpu" else []
        r = subprocess.run([EXE, "job.inp", "--verbose", "--backend", backend, *tol], cwd=tmp_path, capture_output=True, text=True,
                           env={**os.environ, "FS_MODAL_DIRECT": "0", "FS_MODAL_OCL": "1" if backend == "ocl" else "0", **env})
        if "no OpenCL GPU" in r.stderr: pytest.skip("no OpenCL GPU")
        assert r.returncode == 0, r.stderr[-3000:]
        return json.loads(r.stdout)["freq_hz"], r.stdout + r.stderr
    return go


@pytest.mark.parametrize("env", [{}, {"FS_MODAL_F32_TOL": "1"}], ids=["float32", "float64"])
@pytest.mark.parametrize("load", [PULL, PUSH, {"load": SPIN}], ids=["tension", "compression", "spin"])
def test_matches_the_cpu(solve, load, env):
    want, said = solve("cpu", load); assert ON not in said and "steps on" not in said
    got, said = solve("ocl", load, **env)
    assert f"{ON}, float{64 if env else 32}" in said and "steps on" in said and ("spin softening" in said) == ("load" in load), said[-3000:]
    tp.near(got, want, 1e-5)
    free, _ = solve("cpu", {}); assert max(abs(a / b - 1) for a, b in zip(want, free)) > 0.01  # the load matters


def test_without_the_kernels_the_cpu_goes_on(solve, tmp_path):
    want, _ = solve("cpu", PUSH)
    got, said = solve("ocl", PUSH, FS_MODAL_KERNELS=str(tmp_path / "gone"))
    assert "steps on" not in said and "the CPU goes on" in said, said[-3000:]
    tp.near(got, want, 1e-5)
