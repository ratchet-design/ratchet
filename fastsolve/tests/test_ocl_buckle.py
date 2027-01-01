"""*BUCKLE on the GPU (fastsolve_ocl --backend ocl, FS_BUCKLE_OCL=1) against the CPU at a tolerance of 1e-9: the factors to 1e-5, and
the steps have to have been taken on the device. Skipped without the OpenCL build (ocl/build) or without a usable GPU.
Another build: FASTSOLVE_OCL=<path of the program>."""
import json, os, re, subprocess

import pytest

from test_buckle import _cload_top_lines, fmt_set, make_c3d10_column

HERE = os.path.dirname(os.path.abspath(__file__))
OCL = os.path.join(HERE, "..", "ocl", "build")
SUFFIX = ".exe" if os.name == "nt" else ""
EXE = os.environ.get("FASTSOLVE_OCL") or os.path.join(OCL, "fastsolve_ocl" + SUFFIX)
UNIT_EXE = os.path.join(OCL, "fastsolve_ocl_buckle_tests" + SUFFIX)
STEEL = "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
CLAMP = "*BOUNDARY\nZMIN, 1, 3, 0.\n"


def deck(mesh, load, nev=3, material=STEEL, hold=CLAMP, sets=""):
    return ("*NODE\n" + mesh["nodes_str"] + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + mesh["elems_str"]
            + "*NSET, NSET=ZMIN\n" + fmt_set(mesh["zmin_nodes"]) + sets + material + hold
            + f"*STEP\n*BUCKLE\n{nev}\n" + load + "*NODE FILE\nU\n*END STEP\n")


def run(tmp_path, text, *args, **env):
    p = tmp_path / "job.inp"
    p.write_text(text)
    r = subprocess.run([EXE, str(p), "--verbose", *args], capture_output=True, text=True, env={**os.environ, **env})
    if "no OpenCL GPU" in r.stderr:
        pytest.skip("no OpenCL GPU")
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout), r.stderr


def both(tmp_path, text, *args, **env):
    if not os.path.exists(EXE):
        pytest.skip("no OpenCL build")
    a, _ = run(tmp_path, text, "--backend", "cpu", "--tol", "1e-9", "--buckle-tol", "1e-9", *args)
    b, log = run(tmp_path, text, "--backend", "ocl", *args, **{"FS_BUCKLE_OCL": "1", **env})
    assert re.search(r"steps on the device, its thetas", log) and "on the CPU" not in log, log[-3000:]
    fa, fb = sorted(a["buckling_factors"]), sorted(b["buckling_factors"])  # +f and -f come in either order
    assert len(fa) == len(fb) > 0
    assert max(abs(x - y) / abs(x) for x, y in zip(fa, fb)) < 1e-5, (fa, fb)
    return b, log


def column(*size):
    return make_c3d10_column(*(size or (4, 4, 16)), Lx=1.0, Ly=1.2, Lz=10.0)


@pytest.mark.parametrize("env", [{}, {"FS_BUCKLE_F32_TOL": "1"}], ids=["float32", "float64"])
def test_column(tmp_path, env):
    mesh = column()
    _, log = both(tmp_path, deck(mesh, "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -0.8)), **env)
    assert ("float64" if env else "float32") in log


def test_materials_and_many_modes(tmp_path):
    mesh = column()
    low = [e["eid"] for e in mesh["elem_meta"] if e["iz"] < 8]
    top = [e["eid"] for e in mesh["elem_meta"] if e["iz"] >= 8]
    two = ("*ELSET, ELSET=LOW\n" + fmt_set(low) + "*ELSET, ELSET=TOP\n" + fmt_set(top)
           + "*MATERIAL, NAME=A\n*ELASTIC\n1000., 0.3\n*MATERIAL, NAME=B\n*ELASTIC\n2500., 0.25\n"
           + "*SOLID SECTION, ELSET=LOW, MATERIAL=A\n*SOLID SECTION, ELSET=TOP, MATERIAL=B\n")
    both(tmp_path, deck(mesh, "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -1.0), nev=9, material=two))


def test_both_signs(tmp_path):
    mesh = column()
    n = len(mesh["zmax_nodes"])
    bend = "*CLOAD\n" + "".join(f"{i}, 1, {2.0 / n:.12g}\n" for i in mesh["zmax_nodes"])
    b, log = both(tmp_path, deck(mesh, bend, nev=4), "--buckle-negative")
    assert "[fine+]" in log and "[fine-]" in log
    assert sorted(f > 0 for f in b["buckling_factors"]) == [False, False, True, True]


def test_pressure_that_turns(tmp_path):
    mesh = column()
    load = "*DLOAD\n" + "".join(f"{e['eid']}, P{f}, 0.5\n" for e in mesh["elem_meta"] for f in e["z_top_faces"])
    b, _ = both(tmp_path, deck(mesh, load))
    assert b["pressure_turns"]


def test_equations(tmp_path):
    mesh = column()
    top = mesh["nid"](mesh["gx"] // 2, mesh["gy"] // 2, mesh["gz"] - 1)
    flat = "".join(f"*EQUATION\n2\n{i}, 3, 1.0, {top}, 3, -1.0\n" for i in mesh["zmax_nodes"] if i != top)
    b, _ = both(tmp_path, deck(mesh, f"*CLOAD\n{top}, 3, -0.8\n", hold=flat + CLAMP))
    assert b["equations"] == "projected"


def test_free_part(tmp_path):
    """Nothing but six equations holds the part"""
    mesh = column()
    c = [mesh["nid"](i * (mesh["gx"] - 1), j * (mesh["gy"] - 1), 0) for i, j in ((0, 0), (1, 0), (0, 1), (1, 1))]
    rows = [(1, 1, 1, 1, 1), (2, 1, 1, 1, 1), (3, 1, 1, 1, 1), (3, -1, -1, 1, 1), (3, -1, 1, -1, 1), (2, -1, 1, -1, 1)]
    hold = "".join(f"*EQUATION\n4\n" + ", ".join(f"{n}, {d}, {s}.0" for n, s in zip(c, sg)) + "\n" for d, *sg in rows)
    load = "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -3.0) + _cload_top_lines(mesh["zmin_nodes"], 3.0)
    b, _ = both(tmp_path, deck(mesh, load, hold=hold))
    assert b["equations"] == "rigid-mode equations"


def slender(tmp_path, mesh):
    """Five modes of a square column: two pairs of bending modes and one more, each of them to 1e-4 of the CPU"""
    text = deck(mesh, "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -0.8), nev=5)
    if not os.path.exists(EXE):
        pytest.skip("no OpenCL build")
    a, cpu = run(tmp_path, text, "--backend", "cpu", "--tol", "1e-9", "--buckle-tol", "1e-9", FS_BUCKLE_DIRECT="0")
    b, gpu = run(tmp_path, text, "--backend", "ocl", FS_BUCKLE_OCL="1")
    fa, fb = a["buckling_factors"], b["buckling_factors"]
    assert len(fa) == len(fb) == 5
    assert max(abs(x - y) / abs(x) for x, y in zip(fa, fb)) < 1e-4, (fa, fb)
    assert "steps on the device, its thetas" in gpu and "on the CPU" not in gpu, gpu[-3000:]
    # The same float64 tet4 matrix makes the start vectors. In float32 it held energy for rigid motions: the first theta 9 % off
    ca, cb = (float(re.findall(r"\[coarse\].* th0=(\S+)", log)[-1]) for log in (cpu, gpu))
    assert abs(ca - cb) < 1e-4 * abs(ca), (ca, cb)
    return fa


def test_slender_column_with_pairs(tmp_path):
    f = slender(tmp_path, make_c3d10_column(6, 6, 60, Lx=20.0, Ly=20.0, Lz=200.0))
    assert abs(f[1] / f[0] - 1) < 1e-2 and abs(f[3] / f[2] - 1) < 1e-2 and f[2] > 5 * f[1] and f[4] > 1.5 * f[3]


def test_elements_that_list_a_node_twice(tmp_path):
    """The last midside node of each element at the wrong y: the same node as another of the element in many of them. The smoother
    of the device wrote those blocks into other rows, and modes with a negative error counted as converged"""
    mesh = make_c3d10_column(4, 4, 40, Lx=20.0, Ly=20.0, Lz=200.0)
    gy, gz = mesh["gy"], mesh["gz"]
    grid = lambda n: ((n - 1) // gz // gy, (n - 1) // gz % gy, (n - 1) % gz)
    lines, twice = [], 0
    for line in mesh["elems_str"].splitlines():
        e, *c = map(int, line.split(","))
        p, q = grid(c[2]), grid(c[3])
        if e % 5 != 1:  # turned inside out by it
            c[9] = mesh["nid"]((p[0] + q[0]) // 2, q[1], (p[2] + q[2]) // 2)
        twice += len(set(c)) < 10
        lines.append(", ".join(map(str, [e, *c])) + "\n")
    assert twice > 100
    slender(tmp_path, {**mesh, "elems_str": "".join(lines)})


def test_large_part_by_itself(tmp_path):
    """More than FS_BUCKLE_OCL_MIN, so the part goes to the GPU without FS_BUCKLE_OCL"""
    mesh = column(16, 16, 27)
    text = deck(mesh, "*CLOAD\n" + _cload_top_lines(mesh["zmax_nodes"], -0.8))
    if not os.path.exists(EXE):
        pytest.skip("no OpenCL build")
    a, _ = run(tmp_path, text, "--backend", "cpu")
    b, auto = run(tmp_path, text, "--backend", "ocl", FS_BUCKLE_OCL_MIN="150000")
    c, log = run(tmp_path, text, "--backend", "ocl", FS_BUCKLE_OCL="0")
    assert a["n_dof"] > 150000 and "steps on the device" in auto and "on the device" not in log
    assert "ocl cg64: went on from rel res" in auto  # the second call of the preload starts from the result of the first
    for r in (b, c):
        assert max(abs(x - y) / abs(x) for x, y in zip(a["buckling_factors"], r["buckling_factors"])) < 1e-5


def test_kg_kernel():
    if not os.path.exists(UNIT_EXE):
        pytest.skip("no fastsolve_ocl_buckle_tests")
    r = subprocess.run([UNIT_EXE], capture_output=True, text=True)
    if "no OpenCL GPU" in r.stdout + r.stderr:
        pytest.skip("no OpenCL GPU")
    assert r.returncode == 0 and "K_G of the tet4 mesh on the GPU" in r.stdout, r.stdout + r.stderr
