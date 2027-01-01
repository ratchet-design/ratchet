"""Additive-manufacturing build checks: stacked inherent-strain layers born strain-free
(*MODEL CHANGE, TYPE=ELEMENT, ADD) on a clamped baseplate, then the baseplate cut-off
(*MODEL CHANGE, TYPE=ELEMENT, REMOVE plus a 3-2-1 support), each compared with ccx.

ccx semantics followed (ccx 2.24): ADD (and ADD=STRAIN FREE,
or any ADD=... other than WITH STRAIN) re-activates the elements strain-free: the mechanical
Green-Lagrange strain of the first results evaluation of the step is stored per integration
point and subtracted from then on. ADD=WITH STRAIN re-activates them with their full strain.
An element is ADDed back only after a REMOVE in an earlier step. Nodes of no active element
keep their displacement.
"""
import math
import os
import shutil
import struct
import subprocess
import tempfile

from test_nonlinear import make_c3d10_block, run_fastsolve

CCX = os.environ.get("FASTSOLVE_CCX") or shutil.which("ccx") or "ccx"

# geometry: 4 x 4 hex footprint (5 tets per hex), 2 baseplate hex layers + N build layers, 0.5 mm each
NX = NY = 4
LX = LY = 4.0
H = 0.5
NB = 2
E_MOD, NU = 110000.0, 0.3
# Isotropic inherent strain per build layer (assumed-strain mode), alternating between odd and even layers. It is
# isotropic because ccx 2.24 maps the NLGEOM stress of an isotropic elastic material back with 1 + eth(1) for every
# expansion type (modifystressstiff.f), which is exact for an isotropic expansion only.
EPS_ODD, EPS_EVEN = -4e-3, -2.5e-3


def run_ccx_ref(deck_text):
    assert os.path.exists(CCX), f"ccx.exe not found at {CCX}"
    d = tempfile.mkdtemp(prefix="ccx-am-")
    with open(os.path.join(d, "job.inp"), "w") as f:
        f.write(deck_text)
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([os.path.dirname(CCX), env.get("PATH", "")])
    env["OMP_NUM_THREADS"] = "1"
    r = subprocess.run([CCX, "-i", "job"], cwd=d, env=env, capture_output=True, text=True)
    frd = os.path.join(d, "job.frd")
    assert r.returncode == 0 and os.path.exists(frd), f"ccx failed (rc={r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-2000:]}"
    assert "*ERROR" not in r.stdout, r.stdout[-3000:]
    return frd


def read_frd_blocks(path):
    """All result blocks of an ASCII .frd: list of {time, disp{node: (3,)}, stress{node: (6,)}}."""
    blocks, cur, name, t = [], None, None, 0.0
    with open(path) as f:
        for line in f:
            if line.startswith("  100CL"):
                t = float(line[12:24])
                continue
            if line.startswith(" -4"):
                nm = line[3:13].split()[0]
                name = nm if nm in ("DISP", "STRESS") else None
                if name == "DISP":
                    cur = {"time": t, "disp": {}, "stress": {}}
                    blocks.append(cur)
                elif name == "STRESS" and cur is None:
                    name = None
                continue
            if line.startswith(" -3"):
                name = None
                continue
            if name and line.startswith(" -1"):
                nc = 3 if name == "DISP" else 6
                nid = int(line[3:13])
                vals = tuple(float(line[13 + 12 * i:25 + 12 * i]) for i in range(nc))
                cur["disp" if name == "DISP" else "stress"][nid] = vals
    return blocks


def von_mises(s):
    sxx, syy, szz, sxy, syz, szx = s
    return math.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (sxy ** 2 + syz ** 2 + szx ** 2))


def _ids(ids, per=8):
    ids = list(ids)
    return "".join(", ".join(map(str, ids[i:i + per])) + "\n" for i in range(0, len(ids), per))


def layer_strain(k):
    """Isotropic inherent strain of build layer k (1-based)."""
    return EPS_ODD if k % 2 else EPS_EVEN


def make_am_deck(n_layers=4, cutoff=False, add_opts=None):
    """Baseplate (2 hex layers, alpha = 0, bottom clamped) plus n_layers build layers.

    Step 1 removes layers 2..N and applies layer 1's inherent strain (T 0 -> 1 on its nodes, alpha = eps*).
    Then per layer k >= 2: a birth step (*MODEL CHANGE ADD, no load change) and an inherent-strain step.
    With cutoff, a last step removes the baseplate and swaps the clamp for a 3-2-1 support on the part.
    add_opts[k] is the ADD parameter text used for layer k (default: plain ADD, the ccx strain-free default).
    Returns (deck_text, info) with info["active"][s] = set of node ids of active elements after step s.
    """
    nz = NB + n_layers
    nodes, elems, nid, meta = make_c3d10_block(NX, NY, nz, LX, LY, H * nz)
    gx, gy = 2 * NX + 1, 2 * NY + 1
    n_nodes = gx * gy * (2 * nz + 1)
    conn = {}
    for line in elems.splitlines():
        w = [int(v) for v in line.split(",")]
        conn[w[0]] = w[1:]
    layer_of = {m["eid"]: (0 if m["iz"] < NB else m["iz"] - NB + 1) for m in meta}
    elsets = {0: [], **{k: [] for k in range(1, n_layers + 1)}}
    for e, k in layer_of.items():
        elsets[k].append(e)

    def layer_nodes(k):
        return sorted({n for e in elsets[k] for n in conn[e]})

    bottom = [nid(i, j, 0) for i in range(gx) for j in range(gy)]
    kz = 2 * NB  # grid index of the part / baseplate interface
    na, nb, nc = nid(0, 0, kz), nid(gx - 1, 0, kz), nid(0, gy - 1, kz)

    out = ["*HEADING\nAM inherent-strain build\n*NODE\n", nodes, "*ELEMENT, TYPE=C3D10\n", elems]
    out.append("*NSET, NSET=NALL\n" + _ids(range(1, n_nodes + 1)))
    out.append("*NSET, NSET=NBOT\n" + _ids(bottom))
    out.append(f"*NSET, NSET=NA\n{na}\n*NSET, NSET=NB\n{nb}\n*NSET, NSET=NC\n{nc}\n")
    out.append("*ELSET, ELSET=BASE\n" + _ids(elsets[0]))
    for k in range(1, n_layers + 1):
        out.append(f"*ELSET, ELSET=L{k}\n" + _ids(elsets[k]))
        out.append(f"*NSET, NSET=NL{k}\n" + _ids(layer_nodes(k)))
    out.append(f"*MATERIAL, NAME=MBASE\n*ELASTIC\n{E_MOD:g}, {NU:g}\n")
    out.append("*SOLID SECTION, ELSET=BASE, MATERIAL=MBASE\n")
    for k in range(1, n_layers + 1):
        out.append(f"*MATERIAL, NAME=ML{k}\n*ELASTIC\n{E_MOD:g}, {NU:g}\n*EXPANSION\n{layer_strain(k):.12g}\n")
        out.append(f"*SOLID SECTION, ELSET=L{k}, MATERIAL=ML{k}\n")
    out.append("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n")
    out.append("*BOUNDARY\nNBOT, 1, 3, 0.0\n")

    req = "*NODE FILE\nU\n*EL FILE\nS\n"
    active_elems = [0, 1]
    active = []

    def snap():
        active.append({n for k in active_elems for e in elsets[k] for n in conn[e]})

    out.append("*STEP, NLGEOM, INC=100\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n")
    if n_layers > 1:
        out.append("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n" + _ids([f"L{k}" for k in range(2, n_layers + 1)]))
    # NALL first: ccx starts every node at its "no temperature" marker 1.2357111319 (ccx_2.24.c) and checktemp.f
    # resets it to the initial value only on nodes of active elements, so the nodes of the removed layers would
    # carry T = 1.2357 into their birth. fastsolve keeps the initial temperature there; this line gives both the same.
    out.append("*TEMPERATURE\nNALL, 0.0\nNL1, 1.0\n" + req + "*END STEP\n")
    snap()
    for k in range(2, n_layers + 1):
        opt = (add_opts or {}).get(k, "ADD")
        out.append(f"*STEP, NLGEOM, INC=100\n*STATIC\n1.0, 1.0, 1e-5, 1.0\n*MODEL CHANGE, TYPE=ELEMENT, {opt}\nL{k}\n"
                   + req + "*END STEP\n")
        active_elems.append(k)
        snap()
        out.append(f"*STEP, NLGEOM, INC=100\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n*TEMPERATURE\nNL{k}, 1.0\n" + req + "*END STEP\n")
        snap()
    if cutoff:
        out.append("*STEP, NLGEOM, INC=100\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nBASE\n"
                   "*BOUNDARY, OP=NEW\nNA, 1, 3, 0.0\nNB, 2, 3, 0.0\nNC, 3, 3, 0.0\n" + req + "*END STEP\n")
        active_elems.remove(0)
        snap()
    info = {"n_nodes": n_nodes, "active": active, "n_steps": len(active)}
    return "".join(out), info


# per-step error bounds against ccx, relative to the step's peak over the nodes of active elements
U_TOL = 2e-5   # max nodal |u_fastsolve - u_ccx| / max |u_ccx| (seen: <= 3e-6; the frd keeps 6 digits)
VM_TOL = 5e-5  # max nodal |vm_fastsolve - vm_ccx| / max vm_ccx (seen: <= 9e-6)


def _read_f64(path):
    with open(path, "rb") as f:
        b = f.read()
    return struct.unpack(f"<{len(b) // 8}d", b)


def compare_with_ccx(deck, info, frd):
    """Run fastsolve on deck; per step, the nodal u and von Mises errors against the ccx .frd."""
    r, d = run_fastsolve(deck, "--tol", "1e-8", "--write-u", "@/u.bin", "--write-vm", "@/vm.bin")
    assert r.returncode == 0, f"fastsolve failed (rc={r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    U, VM = _read_f64(os.path.join(d, "u.bin")), _read_f64(os.path.join(d, "vm.bin"))
    ns = info["n_steps"]
    n = len(VM) // ns
    assert len(VM) == n * ns and len(U) == 3 * n * ns and n >= info["n_nodes"]
    blocks = read_frd_blocks(frd)
    errs = []
    for s in range(ns):
        b = min(blocks, key=lambda x: abs(x["time"] - (s + 1)))
        assert abs(b["time"] - (s + 1)) < 1e-6, f"no ccx result block at the end of step {s + 1}"
        act = info["active"][s]
        assert set(b["disp"]) == act, f"step {s + 1}: ccx node set differs from the active-element nodes"
        umax = max(math.sqrt(sum(v * v for v in b["disp"][i])) for i in act)
        vmax = max(von_mises(b["stress"][i]) for i in act)
        du = max(math.sqrt(sum((U[3 * (n * s + i - 1) + c] - b["disp"][i][c]) ** 2 for c in range(3))) for i in act)
        dv = max(abs(VM[n * s + i - 1] - von_mises(b["stress"][i])) for i in act)
        errs.append((du / umax, dv / vmax))
    return errs


def _check(errs, label):
    worst_u = max(e[0] for e in errs)
    worst_vm = max(e[1] for e in errs)
    detail = ", ".join(f"s{s + 1}: u {e[0]:.1e} vm {e[1]:.1e}" for s, e in enumerate(errs))
    assert worst_u < U_TOL and worst_vm < VM_TOL, f"{label}: {detail}"


def test_ccx_am_layered_build_strain_free():
    """4 inherent-strain layers born strain-free on a clamped baseplate, each on the distorted top of the
    one below; every step (7) against ccx. Layer 3 spells ADD=STRAIN FREE."""
    deck, info = make_am_deck(4, add_opts={3: "ADD=STRAIN FREE"})
    frd = run_ccx_ref(deck)
    errs = compare_with_ccx(deck, info, frd)
    _check(errs, "layered build")


def test_ccx_am_baseplate_cutoff():
    """The same 4-layer build, then the baseplate is removed and the clamp swapped for a 3-2-1 support:
    the part springs back. All 8 steps against ccx. Layer 4 uses ADD=WITH ZERO STRAIN, which ccx reads
    as a strain-free ADD (any ADD=... other than WITH STRAIN)."""
    deck, info = make_am_deck(4, cutoff=True, add_opts={4: "ADD=WITH ZERO STRAIN"})
    frd = run_ccx_ref(deck)
    errs = compare_with_ccx(deck, info, frd)
    _check(errs, "baseplate cut-off")
    # the cut-off has to change the part: spring-back from the build end state
    blocks = read_frd_blocks(frd)
    end_build = min(blocks, key=lambda x: abs(x["time"] - (info["n_steps"] - 1)))
    end_cut = min(blocks, key=lambda x: abs(x["time"] - info["n_steps"]))
    vm_build = max(von_mises(end_build["stress"][i]) for i in info["active"][-1])
    vm_cut = max(von_mises(end_cut["stress"][i]) for i in info["active"][-1])
    assert vm_cut < 0.8 * vm_build


def test_ccx_am_add_with_strain():
    """ADD=WITH STRAIN re-activates the layers with the strain of their current (distorted) shape:
    3 layers against ccx, and far from the strain-free answer (so the offset is what the build tests check)."""
    deck, info = make_am_deck(3, add_opts={k: "ADD=WITH STRAIN" for k in (2, 3)})
    frd = run_ccx_ref(deck)
    errs = compare_with_ccx(deck, info, frd)
    _check(errs, "ADD=WITH STRAIN")
    deck_sf, info_sf = make_am_deck(3)
    errs_sf = compare_with_ccx(deck_sf, info_sf, frd)
    assert max(e[0] for e in errs_sf) > 100 * U_TOL
