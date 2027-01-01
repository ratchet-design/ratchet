"""Parts of several linear materials on the GPU (fastsolve_ocl) against the float64 CPU solver at a tolerance of 1e-10.

A 1 x 1 x 3 block of steel, aluminium and titanium, clamped at z = 0 and pulled sideways at z = 3: in slabs that follow
each other along z, and with a material drawn for each element. Limits, on the largest difference over the largest value:
displacement 1e-4, von Mises stress 1e-3. Skipped without the OpenCL build (ocl/build) or without a usable GPU.
Another build: FASTSOLVE_OCL=<path of the program>.

Also here: the solver starts again cleanly after a hierarchy it had to give up and after a job whose GPU start failed, and
large strains on bent elements, with the tangent made on the GPU."""
import json, os, re, shutil, subprocess

import numpy as np
import pytest

from test_modal import fmt_ids, make_c3d10_block

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.environ.get("FASTSOLVE_OCL") or os.path.join(HERE, "..", "ocl", "build", "fastsolve_ocl" + (".exe" if os.name == "nt" else ""))
MATERIALS = [("STEEL", 210000, 0.30), ("ALU", 70000, 0.33), ("TITANIUM", 114000, 0.34)]


def block_deck(how):
    b = make_c3d10_block(6, 6, 18, 1.0, 1.0, 3.0)
    X = np.array([p for _, p in sorted(b["coords"].items())])
    elems = np.array([l.split(",") for l in b["elems_str"].splitlines()], int)[:, 1:]
    corner = elems[:, :4] - 1
    if how == "one":
        k = np.zeros(len(elems), int)
    elif how == "slabs":
        k = np.minimum(X[corner][:, :, 2].mean(1).astype(int), 2)
    else:
        k = np.random.default_rng(3).integers(0, 3, len(elems))
    base, tip = np.flatnonzero(X[:, 2] < 1e-9) + 1, np.flatnonzero(X[:, 2] > 3 - 1e-9) + 1
    s = "*NODE\n" + "".join(f"{i + 1}, {x:.12g}, {y:.12g}, {z:.12g}\n" for i, (x, y, z) in enumerate(X))
    s += "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + "".join(f"{i + 1}, {', '.join(map(str, e))}\n" for i, e in enumerate(elems))
    s += "*NSET, NSET=BASE\n" + fmt_ids(base.tolist())
    for i, (name, E, nu) in enumerate(MATERIALS):
        ids = (np.flatnonzero(k == i) + 1).tolist()
        if ids:
            s += f"*ELSET, ELSET=E{name}\n{fmt_ids(ids)}*MATERIAL, NAME={name}\n*ELASTIC\n{E}, {nu}\n*SOLID SECTION, ELSET=E{name}, MATERIAL={name}\n"
    s += "*BOUNDARY\nBASE, 1, 3\n*STEP\n*STATIC\n*CLOAD\n" + "".join(f"{n}, 1, {100 / len(tip):.12g}\n" for n in tip)
    return s + "*NODE FILE\nU\n*END STEP\n"


def solve(tmp, tag, *args, **env):
    out = [str(tmp / (tag + x)) for x in (".u", ".vm")]
    r = subprocess.run([EXE, str(tmp / "job.inp"), "--write-u", out[0], "--write-vm", out[1], *args], capture_output=True, text=True,
                       env={**os.environ, "FS_OCL_MIN": "0", **env})  # these parts are too small to go to the GPU by themselves
    return r, *([np.fromfile(o) for o in out] if r.returncode == 0 else [None, None])


@pytest.mark.skipif(not os.path.exists(EXE), reason="no OpenCL build of fastsolve")
@pytest.mark.parametrize("conn16", ["1", "0"])  # the element table on the GPU in uint16 patches (the default) or in int32
@pytest.mark.parametrize("how", ["one", "slabs", "mixed"])
def test_gpu_matches_cpu(tmp_path, how, conn16):
    (tmp_path / "job.inp").write_text(block_deck(how))
    r, u0, s0 = solve(tmp_path, "cpu", "--backend", "cpu", "--tol", "1e-10")
    assert r.returncode == 0, r.stderr
    env = {"FS_PROF": "1", **({} if conn16 == "1" else {"FS_OCL_CONN16": "0"})}
    r, u, s = solve(tmp_path, "gpu", "--backend", "ocl", **env)
    if "no OpenCL GPU" in r.stderr:
        pytest.skip(r.stderr.strip()[-200:])
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["backend"] == "ocl" and j["method"] == "pmg", j
    assert ("uint16 connectivity" in r.stderr) == (conn16 == "1")
    du, ds = abs(u - u0).max() / abs(u0).max(), abs(s - s0).max() / abs(s0).max()
    print(how, "n_dof", j["n_dof"], "it", j["iters"], f"du {du:.1e} dvm {ds:.1e}")
    assert du < 1e-4 and ds < 1e-3


@pytest.mark.skipif(not os.path.exists(EXE), reason="no OpenCL build of fastsolve")
def test_warm_start_with_another_stiffness(tmp_path):
    """--warm-deck keeps design A's kernels on the GPU: they must take design B's material."""
    deck = block_deck("one")
    stiff = deck.replace("210000", "630000")
    assert stiff != deck
    (tmp_path / "b.inp").write_text(stiff)
    (tmp_path / "job.inp").write_text(stiff)
    r, u0, s0 = solve(tmp_path, "cpu", "--backend", "cpu", "--tol", "1e-10")
    assert r.returncode == 0, r.stderr
    (tmp_path / "job.inp").write_text(deck)
    r, u, s = solve(tmp_path, "gpu", "--backend", "ocl", "--warm-deck", str(tmp_path / "b.inp"))
    if "no OpenCL GPU" in r.stderr:
        pytest.skip(r.stderr.strip()[-200:])
    assert r.returncode == 0, r.stderr
    du, ds = abs(u - u0).max() / abs(u0).max(), abs(s - s0).max() / abs(s0).max()
    print("it", json.loads(r.stdout)["warm_iters"], f"du {du:.1e} dvm {ds:.1e}")
    assert du < 1e-4 and ds < 1e-3


LAWS = {"rubber": "*HYPERELASTIC, NEO HOOKE\n100., 0.002\n", "plastic": "*ELASTIC\n562.5, 0.40625\n*PLASTIC\n20., 0.\n60., 0.5\n"}


def bent_deck(law):
    """A 5 x 2 x 2 block with every mid-edge node moved, clamped at x = 0 and pulled 10 % longer and sideways at x = 5."""
    rng = np.random.default_rng(1)

    def bend(i, j, k, gx, gy, gz, x, y, z):
        if not (i % 2 or j % 2 or k % 2) or i in (0, gx - 1):
            return x, y, z
        return tuple(np.array([x, y, z]) + rng.uniform(-0.05, 0.05, 3))

    b = make_c3d10_block(10, 4, 4, 5.0, 2.0, 2.0, curve_fn=bend)
    s = "*NODE\n" + "".join(f"{i}, {x:.12g}, {y:.12g}, {z:.12g}\n" for i, (x, y, z) in sorted(b["coords"].items()))
    s += "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + b["elems_str"].rstrip("\n") + "\n"
    for name, x in (("BASE", 0.0), ("TIP", 5.0)):
        s += f"*NSET, NSET={name}\n" + fmt_ids([i for i, p in sorted(b["coords"].items()) if abs(p[0] - x) < 1e-9])
    s += f"*MATERIAL, NAME=M\n{LAWS[law]}*SOLID SECTION, ELSET=EALL, MATERIAL=M\n*BOUNDARY\nBASE, 1, 3\n"
    s += "*STEP, NLGEOM, INC=50\n*STATIC\n0.25, 1., 1e-5, 0.25\n*BOUNDARY\nTIP, 1, 1, 0.5\nTIP, 3, 3, 0.5\n"
    return s + "*NODE FILE\nU\n*END STEP\n"


@pytest.mark.skipif(not os.path.exists(EXE), reason="no OpenCL build of fastsolve")
@pytest.mark.parametrize("law", list(LAWS))
def test_tangent_of_bent_elements_made_on_the_gpu(tmp_path, law):
    """The smoother takes the mean of the four points of an element, far from the element itself when that is bent. Its bound
    (lmax) must be the bound of that mean on the GPU too, or the preconditioner is indefinite and CG breaks down."""
    (tmp_path / "job.inp").write_text(bent_deck(law))
    env = {"FS_NL_GPU_MIN": "0", "FS_DIRECT_MAX": "0", "FS_NL_GPU_WAIT": "60", "FS_NL_TRACE": "1"}

    def run(tag, **more):
        r, u, _ = solve(tmp_path, tag, "--tol", "1e-8", **env, **more)
        if "no OpenCL GPU" in r.stderr:
            pytest.skip(r.stderr.strip()[-200:])
        assert r.returncode == 0, r.stderr[-2000:]
        lmax = [float(v) for v in re.findall(r"\[LZ\] lmax ([\d.]+)", r.stderr)]
        its = sum(int(v) for v in re.findall(r"\[G\] (?:cg|gmres) float32: (\d+) iterations", r.stderr))
        print(law, tag, "lmax", lmax, "GPU iterations", its)
        return r.stderr, u, lmax, its

    _, u0, lmax0, _ = run("cpu", FS_NL_GPU="0")
    _, _, _, its0 = run("host tangent", FS_NL_GPU="1", FS_NL_GPU_RES="0")
    assert its0 > 0
    for batch in ("4", "1"):
        err, u, lmax, its = run("batch " + batch, FS_NL_GPU="1", FS_NL_GPU_RES="1", FS_NL_GPU_BATCH=batch)
        assert not re.search("indefinite|breakdown|GPU solver off", err), err[-3000:]
        assert abs(u - u0).max() < 1e-6 * abs(u0).max()
        assert min(lmax) > 0.9 * min(lmax0) and max(lmax) < 1.1 * max(lmax0), (lmax, lmax0)
        assert its <= 1.2 * its0 + 5, (its, its0)


@pytest.mark.skipif(not os.path.exists(EXE), reason="no OpenCL build of fastsolve")
def test_given_up_hierarchy_leaves_nothing(tmp_path):
    """Three levels asked for on a block too small for them: the first level is on the GPU when the lower ones fail. The
    hierarchy that takes over must find that memory free again, as in a run that starts with it (FS_GEO_3FAST=0)."""
    (tmp_path / "job.inp").write_text(block_deck("one"))
    env = {"FS_DIRECT_MAX": "0", "FS_GEO_3LEV": "1", "FS_PROF": "1"}
    r0, u0, s0 = solve(tmp_path, "straight", "--backend", "ocl", **env, FS_GEO_3FAST="0")
    if "no OpenCL GPU" in r0.stderr:
        pytest.skip(r0.stderr.strip()[-200:])
    r, u, s = solve(tmp_path, "given_up", "--backend", "ocl", **env)
    assert (r0.returncode, r.returncode) == (0, 0), r0.stderr + r.stderr
    assert "lower levels" in r.stderr and "lower levels" not in r0.stderr  # the first level was given up, and never tried
    mb = [json.loads(x.stdout)["mem"]["device"]["peak_mb"] for x in (r0, r)]
    print("peak MB", mb)
    assert mb[1] < 1.05 * mb[0], mb
    assert abs(u - u0).max() < 1e-4 * abs(u0).max() and abs(s - s0).max() < 1e-3 * abs(s0).max()


@pytest.mark.skipif(not os.path.exists(EXE), reason="no OpenCL build of fastsolve")
def test_serve_after_a_failed_start(tmp_path):
    """The kernels cannot be read in the first job of a server and can be in the next two: these run on the GPU."""
    (tmp_path / "job.inp").write_text(block_deck("one"))
    (tmp_path / "job.json").write_text(json.dumps({"format": 1, "deck": "job.inp", "result": "job.res", "threads": 2}))
    kernels, away = os.path.join(HERE, "..", "gpu", "kernels"), tmp_path / "kernels"
    away.mkdir()
    env = {**os.environ, "FS_OCL_MIN": "0", "FS_OCL_KERNELS": str(away), "FS_OCL_CACHE": str(tmp_path / "cache")}
    log = open(tmp_path / "err.txt", "w")
    p = subprocess.Popen([EXE, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env)

    def job():
        p.stdin.write(json.dumps({"dir": str(tmp_path), "job": "job.json"}) + "\n")
        p.stdin.flush()
        said = [p.stdout.readline().rstrip()]
        while said[-1] and not said[-1].startswith("@done"):
            said.append(p.stdout.readline().rstrip())
        return said

    try:
        first = job()
        if "no OpenCL GPU" in (tmp_path / "err.txt").read_text():
            pytest.skip("no OpenCL GPU with float64")
        for f in os.listdir(kernels):
            shutil.copy(os.path.join(kernels, f), away)
        later = [job(), job()]
        print(first, later)
        assert first[-1] != "@done 0" and [x[-1] for x in later] == ["@done 0"] * 2, (first, later)
    finally:
        p.kill()
        log.close()
