"""Thermal strain (*EXPANSION + *TEMPERATURE) and inherent strain in the fastsolve nonlinear solver vs CalculiX (ccx.exe).

Run:
    python -m pytest -q fastsolve/tests/test_eigenstrain.py
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_am_build import von_mises  # noqa: E402
from test_app_decks import read_frd  # noqa: E402
from test_nonlinear import EXE, make_c3d10_block  # noqa: E402

# CalculiX, the reference (BENCH_CCX overrides it)
CCX = os.environ.get("BENCH_CCX") or shutil.which("ccx") or "ccx"


def _job_dir(prefix, deck_text, files):
    d = tempfile.mkdtemp(prefix=prefix)
    with open(os.path.join(d, "job.inp"), "w") as f:
        f.write(deck_text)
    for name, src in (files or {}).items():
        shutil.copyfile(src, os.path.join(d, name))
    return d


def run_ccx(deck_text, files=None):
    assert os.path.exists(CCX), f"ccx.exe not found at {CCX}"
    d = _job_dir("ccx-eig-", deck_text, files)
    env = os.environ.copy()
    env["PATH"] = os.path.dirname(CCX) + os.pathsep + env.get("PATH", "")
    env.setdefault("OMP_NUM_THREADS", "1")
    r = subprocess.run([CCX, "-i", "job"], cwd=d, env=env, capture_output=True, text=True)
    frd = os.path.join(d, "job.frd")
    assert r.returncode == 0 and os.path.exists(frd), f"ccx failed (rc={r.returncode}):\n{r.stdout[-4000:]}\n{r.stderr[-2000:]}"
    return frd


def run_fs(deck_text, *args, files=None):
    d = _job_dir("fastsolve-eig-", deck_text, files)
    r = subprocess.run([EXE, os.path.join(d, "job.inp"), *[a.replace("@", d) for a in args]], capture_output=True, text=True)
    assert r.returncode == 0, f"fastsolve failed (rc={r.returncode}):\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout), d


def read_frd_last(path):
    """Last DISP / STRESS / NDTEMP block of a ccx .frd file: {name: {node id: [values]}}."""
    return {k: dict(zip(v[-1][0].tolist(), v[-1][1].tolist())) for k, v in read_frd(path).items() if k in ("DISP", "STRESS", "NDTEMP")}


def read_bin(path, per_node, n_nodes):
    """fastsolve --write-u / --write-vm / --write-t file: one list of per-node tuples per step (deck *NODE order)."""
    with open(path, "rb") as f:
        data = f.read()
    blk = per_node * n_nodes
    assert data and len(data) % (8 * blk) == 0, f"{path}: {len(data)} bytes"
    vals = struct.unpack(f"<{len(data) // 8}d", data)
    return [[vals[s * blk + per_node * k: s * blk + per_node * (k + 1)] for k in range(n_nodes)]
            for s in range(len(vals) // blk)]


def nset(name, ids, kw="NSET"):
    ids = list(ids)
    rows = "".join(", ".join(map(str, ids[i:i + 8])) + "\n" for i in range(0, len(ids), 8))
    return f"*{kw}, {kw}={name}\n" + rows


class Block:
    """make_c3d10_block() mesh plus node sets and node coordinates (node ids 1..n in *NODE order)."""

    def __init__(self, nx, ny, nz, Lx, Ly, Lz):
        self.nodes, self.elems, self.nid, self.meta = make_c3d10_block(nx, ny, nz, Lx, Ly, Lz)
        self.g = (2 * nx + 1, 2 * ny + 1, 2 * nz + 1)
        self.L = (Lx, Ly, Lz)
        self.n = self.g[0] * self.g[1] * self.g[2]
        # The doubled grid holds the hex centre points, which no tet uses (u = 0, vm = 0): checks skip them
        self.used = sorted({int(t) for row in self.elems.splitlines() if row.strip() for t in row.split(",")[1:]})

    def mesh(self):
        return "*NODE\n" + self.nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + self.elems + nset("NALL", range(1, self.n + 1))

    def plane(self, name, axis, idx):
        gx, gy, gz = self.g
        rng = [range(gx), range(gy), range(gz)]
        rng[axis] = [idx if idx >= 0 else self.g[axis] - 1]
        return nset(name, [self.nid(i, j, k) for i in rng[0] for j in rng[1] for k in rng[2]])

    def xyz(self, node):
        gx, gy, gz = self.g
        q = node - 1
        i, j, k = q // (gy * gz), (q // gz) % gy, q % gz
        return (self.L[0] * i / (gx - 1), self.L[1] * j / (gy - 1), self.L[2] * k / (gz - 1))


def solve_and_compare(blk, deck, frd, files=None):
    """fastsolve on the deck vs a ccx .frd: (json, u per step, von Mises per step, last ccx blocks)."""
    j, d = run_fs(deck, "--tol", "1e-10", "--frd", frd, "--write-u", "@/u.bin", "--write-vm", "@/vm.bin", files=files)
    u = read_bin(os.path.join(d, "u.bin"), 3, blk.n)
    vm = [[v[0] for v in step] for step in read_bin(os.path.join(d, "vm.bin"), 1, blk.n)]
    return j, u, vm, read_frd_last(frd)


def vm_field_err(vm_fs, ref):
    """max over nodes |vm_fastsolve - vm_ccx| / max vm_ccx, for the last ccx result block."""
    vm_c = {node: von_mises(s) for node, s in ref["STRESS"].items()}
    peak = max(vm_c.values())
    return max(abs(vm_fs[node - 1] - v) for node, v in vm_c.items()) / peak, peak


STEEL = "*ELASTIC\n200000.0, 0.3\n"


@pytest.mark.parametrize("nlgeom", [False, True])
def test_ccx_free_expansion_alpha_table(nlgeom):
    """Free expansion, alpha(T) table and ZERO=, statically determinate supports: u = eth * X and no stress."""
    b = Block(2, 1, 1, 2.0, 1.0, 1.0)
    gx, gy, gz = b.g
    deck = (
        b.mesh()
        + "*MATERIAL, NAME=STEEL\n" + STEEL + "*EXPANSION, ZERO=10.0\n1.0e-5, 0.0\n1.4e-5, 200.0\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.0\n"
        + f"*BOUNDARY\n{b.nid(0, 0, 0)}, 1, 3\n{b.nid(gx - 1, 0, 0)}, 2, 3\n{b.nid(0, gy - 1, 0)}, 3, 3\n"
        + ("*STEP, NLGEOM\n" if nlgeom else "*STEP\n") + "*STATIC\n"
        + "*TEMPERATURE\nNALL, 120.0\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    # ccx: eth = alpha(T) (T - ZERO) - alpha(T0) (T0 - ZERO), alpha linear between the table rows
    eth = (1.0e-5 + 2.0e-8 * 120.0) * (120.0 - 10.0) - (1.0e-5 + 2.0e-8 * 20.0) * (20.0 - 10.0)
    j, u, vm, ref = solve_and_compare(b, deck, run_ccx(deck))
    err_exact = max(abs(u[-1][n - 1][i] - eth * b.xyz(n)[i]) for n in b.used for i in range(3)) / (eth * b.L[0])
    vm_ccx = max(von_mises(s) for s in ref["STRESS"].values())
    print(f"free expansion nlgeom={nlgeom}: u_err_rel={j['u_err_rel']:.3e} exact={err_exact:.3e} "
          f"vm_fs={max(vm[-1]):.3e} vm_ccx={vm_ccx:.3e} (E*eth={200000.0 * eth:.1f})")
    assert j["u_err_rel"] < 2e-5, j
    assert err_exact < 1e-8
    assert max(vm[-1]) < 1e-6 * 200000.0 * eth
    assert vm_ccx < 1e-4 * 200000.0 * eth


def test_ccx_constrained_bar_hold_and_op_new():
    """Bar held axially at both ends: sigma_xx = -E alpha dT; then a step that holds the temperature and a
    *TEMPERATURE, OP=NEW step that resets every unlisted node to the initial temperature."""
    b = Block(4, 1, 1, 4.0, 1.0, 1.0)
    out = "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    deck = (
        b.mesh() + b.plane("X0", 0, 0) + b.plane("X1", 0, -1) + b.plane("Y0", 1, 0) + b.plane("Z0", 2, 0) + b.plane("Z1", 2, -1)
        + "*MATERIAL, NAME=STEEL\n" + STEEL + "*EXPANSION\n1.2e-5\n"
        + "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.0\n"
        + "*BOUNDARY\nX0, 1, 1\nX1, 1, 1\nY0, 2, 2\nZ0, 3, 3\n"
        + "*STEP\n*STATIC\n*TEMPERATURE\nNALL, 120.0\n" + out
        + "*STEP\n*STATIC\n" + out
        + "*STEP\n*STATIC\n*TEMPERATURE, OP=NEW\nZ1, 220.0\n" + out
    )
    j, u, vm, ref = solve_and_compare(b, deck, run_ccx(deck))
    eth, nu = 1.2e-5 * 100.0, 0.3
    # step 1: uniaxial stress -E eth, free lateral strain (1 + nu) eth
    vm1 = max(abs(vm[0][n - 1] / (200000.0 * eth) - 1.0) for n in b.used)
    uy1 = max(abs(u[0][n - 1][1] - (1.0 + nu) * eth * b.xyz(n)[1]) for n in b.used) / ((1.0 + nu) * eth)
    hold = max(abs(a - c) for ka, kc in zip(u[0], u[1]) for a, c in zip(ka, kc))
    vm3, peak3 = vm_field_err(vm[2], ref)
    print(f"constrained bar: u_err_rel/step={j['u_err_rel_per_step']} vm_peak_err/step={j['vm_peak_err_rel_per_step']} "
          f"vm1_exact={vm1:.3e} uy1_exact={uy1:.3e} hold={hold:.3e} vm3_field={vm3:.3e} (peak {peak3:.1f})")
    assert len(u) == 3
    assert j["u_err_rel"] < 2e-5, j
    assert max(j["vm_peak_err_rel_per_step"]) < 2e-5, j
    assert vm1 < 1e-7 and uy1 < 1e-7
    assert hold < 1e-12
    assert vm3 < 5e-5


@pytest.mark.parametrize("nlgeom,dT", [(False, 100.0), (True, 1500.0)])
def test_ccx_bimetallic_strip(nlgeom, dT):
    """Steel / aluminium strip clamped at x = 0, uniform heating; NLGEOM with 1.8 % / 3.5 % thermal strain."""
    b = Block(10, 1, 2, 10.0, 1.0, 1.0)
    st = [m["eid"] for m in b.meta if m["iz"] == 0]
    al = [m["eid"] for m in b.meta if m["iz"] == 1]
    deck = (
        b.mesh() + b.plane("X0", 0, 0) + nset("EST", st, "ELSET") + nset("EAL", al, "ELSET")
        + "*MATERIAL, NAME=STEEL\n" + STEEL + "*EXPANSION\n1.2e-5\n"
        + "*MATERIAL, NAME=ALU\n*ELASTIC\n70000.0, 0.33\n*EXPANSION\n2.3e-5\n"
        + "*SOLID SECTION, ELSET=EST, MATERIAL=STEEL\n*SOLID SECTION, ELSET=EAL, MATERIAL=ALU\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.0\n"
        + "*BOUNDARY\nX0, 1, 3\n"
        + ("*STEP, NLGEOM, INC=100\n*STATIC\n0.25, 1.0, 1e-5, 0.25\n" if nlgeom else "*STEP\n*STATIC\n")
        + f"*TEMPERATURE\nNALL, {20.0 + dT}\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    j, u, vm, ref = solve_and_compare(b, deck, run_ccx(deck))
    vmf, peak = vm_field_err(vm[-1], ref)
    tip = u[-1][b.nid(b.g[0] - 1, 1, 2) - 1][2]
    # Timoshenko (1925), equal layer thickness: kappa = 24 dalpha dT / (h (12 + (1 + n) (1 + 1 / n))), n = E_st / E_al.
    # The strip bends towards the steel layer (z < 0.5), so the tip moves in -z; the 3D plate is ~6 % stiffer.
    n = 200000.0 / 70000.0
    kappa = 24.0 * 1.1e-5 * dT / (1.0 * (12.0 + (1.0 + n) * (1.0 + 1.0 / n)))
    print(f"bimetal nlgeom={nlgeom} dT={dT}: u_err_rel={j['u_err_rel']:.3e} vm_peak_err={j['vm_peak_err_rel']:.3e} "
          f"vm_field={vmf:.3e} (peak {peak:.1f}) tip_uz={tip:.5f} beam_theory={-kappa * 100.0 / 2.0:.5f}")
    assert j["u_err_rel"] < 5e-5, j
    assert j["vm_peak_err_rel"] < 5e-5, j
    assert vmf < 5e-5
    if not nlgeom:
        assert abs(tip / (-kappa * 100.0 / 2.0) - 1.0) < 0.1


def test_ccx_aniso_inherent_strain_cantilever():
    """Inherent strain as *EXPANSION, TYPE=ANISO with a unit temperature change (all six components, tensor shear,
    ccx order 11 22 33 12 13 23) in the top layer of a two-layer cantilever clamped at x = 0."""
    b = Block(6, 2, 2, 6.0, 2.0, 1.0)
    top = [m["eid"] for m in b.meta if m["iz"] == 1]
    base = [m["eid"] for m in b.meta if m["iz"] == 0]
    deck = (
        b.mesh() + b.plane("X0", 0, 0) + nset("ETOP", top, "ELSET") + nset("EBASE", base, "ELSET")
        + "*MATERIAL, NAME=PRINT\n*ELASTIC\n110000.0, 0.34\n"
        + "*EXPANSION, TYPE=ANISO, ZERO=0.0\n-3.0e-3, -2.0e-3, 1.0e-3, 5.0e-4, -4.0e-4, 3.0e-4\n"
        + "*MATERIAL, NAME=BASE\n*ELASTIC\n110000.0, 0.34\n"
        + "*SOLID SECTION, ELSET=ETOP, MATERIAL=PRINT\n*SOLID SECTION, ELSET=EBASE, MATERIAL=BASE\n"
        + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n"
        + "*BOUNDARY\nX0, 1, 3\n"
        + "*STEP\n*STATIC\n*TEMPERATURE\nNALL, 1.0\n"
        + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    j, u, vm, ref = solve_and_compare(b, deck, run_ccx(deck))
    vmf, peak = vm_field_err(vm[-1], ref)
    print(f"aniso inherent strain: u_err_rel={j['u_err_rel']:.3e} vm_peak_err={j['vm_peak_err_rel']:.3e} "
          f"vm_field={vmf:.3e} (peak {peak:.1f}) u_max={j['u_max']}")
    assert j["u_err_rel"] < 5e-5, j
    assert j["vm_peak_err_rel"] < 5e-5, j
    assert vmf < 5e-5


def test_heat_transfer_drives_thermal_strain():
    """Steady *HEAT TRANSFER -> *TEMPERATURE, FILE= -> thermal stress. FILE= reads the ccx .frd (NDTEMP) and the
    fastsolve --write-t binary; both are checked against a CalculiX thermal + mechanical chain."""
    b = Block(4, 1, 2, 4.0, 1.0, 1.0)
    top_rows = "".join(f"{m['eid']}, S{fi}, 300.0\n" for m in b.meta for fi in m["z_top_faces"])
    thermal = (
        b.mesh() + b.plane("X0", 0, 0)
        + "*MATERIAL, NAME=STEEL\n*CONDUCTIVITY\n50.0\n*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        + "*STEP\n*HEAT TRANSFER, STEADY STATE\n*BOUNDARY\nX0, 11, 11, 20.0\n"
        + "*DFLUX\nEALL, BF, 400.0\n" + top_rows
        + "*NODE FILE\nNT\n*END STEP\n"
    )
    frd_th = run_ccx(thermal)
    jt, dt = run_fs(thermal, "--tol", "1e-10", "--frd", frd_th, "--write-t", "@/T.bin")
    T_all = read_bin(os.path.join(dt, "T.bin"), 1, b.n)[-1]
    T = [T_all[n - 1][0] for n in b.used]

    def mech(fname):
        return (
            b.mesh() + b.plane("X0", 0, 0)
            + "*MATERIAL, NAME=STEEL\n" + STEEL + "*EXPANSION\n1.2e-5\n*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
            + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.0\n"
            + "*BOUNDARY\nX0, 1, 3\n"
            + f"*STEP\n*STATIC\n*TEMPERATURE, FILE={fname}\n"
            + "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
        )

    frd_m = run_ccx(mech("thermal.frd"), files={"thermal.frd": frd_th})
    j1, u1, vm1, ref = solve_and_compare(b, mech("thermal.frd"), frd_m, files={"thermal.frd": frd_th})
    j2, u2, vm2, _ = solve_and_compare(b, mech("T.bin"), frd_m, files={"T.bin": os.path.join(dt, "T.bin")})
    vmf1, peak = vm_field_err(vm1[-1], ref)
    vmf2, _ = vm_field_err(vm2[-1], ref)
    print(f"thermal chain: T_err_rel={jt['T_err_rel']:.3e} T=[{min(T):.2f}, {max(T):.2f}] "
          f"frd: u_err_rel={j1['u_err_rel']:.3e} vm_field={vmf1:.3e}; fastsolve T.bin: u_err_rel={j2['u_err_rel']:.3e} "
          f"vm_field={vmf2:.3e} (peak {peak:.1f})")
    assert jt["T_err_rel"] < 1e-5, jt
    assert max(T) - min(T) > 50.0
    assert j1["u_err_rel"] < 5e-5 and vmf1 < 5e-5, j1
    assert j2["u_err_rel"] < 5e-5 and vmf2 < 5e-5, j2
