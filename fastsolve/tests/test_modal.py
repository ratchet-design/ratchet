"""Native matrix-free Modal (*FREQUENCY) solver parity & feature tests vs CalculiX (ccx.exe).

Run:
    python -m pytest -q fastsolve/tests/test_modal.py
"""
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from app_decks import APP

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "build")
EXE = os.environ.get("FASTSOLVE_EXE") or os.path.join(BUILD, "fastsolve.exe" if os.name == "nt" else "fastsolve")
EXTRA_ARGS = os.environ.get("FASTSOLVE_ARGS", "").split()  # e.g. "--backend ocl" for the OpenCL build
UNIT_EXE = os.path.join(BUILD, "fastsolve_modal_tests.exe" if os.name == "nt" else "fastsolve_modal_tests")
CCX = os.environ.get("CCX") or shutil.which("ccx") or os.path.join(APP, ".pixi", "envs", "default", *(("Library", "bin", "ccx.exe") if os.name == "nt" else ("bin", "ccx")))


def _load_app_module(name, relpath):
    if APP not in sys.path:
        sys.path.insert(0, APP)
    spec = importlib.util.spec_from_file_location(name, os.path.join(APP, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_fastsolve(deck_text, *args, env_extra=None):
    d = tempfile.mkdtemp(prefix="fastsolve-")
    p = os.path.join(d, "job.inp")
    with open(p, "w", encoding="utf-8") as f:
        f.write(deck_text)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    r = subprocess.run([EXE, p, *EXTRA_ARGS, *[a.replace("@", d) for a in args]], capture_output=True, text=True, env=env)
    return r, d


def run_ccx_modal(deck_text, threads=None):
    assert os.path.exists(CCX), f"ccx.exe not found at {CCX}"
    d = tempfile.mkdtemp(prefix="ccx-")
    p = os.path.join(d, "job.inp")
    with open(p, "w", encoding="utf-8") as f:
        f.write(deck_text)
    env = os.environ.copy()
    ccx_dir = os.path.dirname(CCX)
    env_root = os.path.abspath(os.path.join(ccx_dir, "..", ".."))
    env["PATH"] = os.pathsep.join([
        ccx_dir,
        os.path.join(env_root, "Library", "mingw-w64", "bin"),
        os.path.join(env_root, "Scripts"),
        env_root,
        env.get("PATH", ""),
    ])
    env["OMP_NUM_THREADS"] = threads or env.get("OMP_NUM_THREADS", "1")
    r = subprocess.run([CCX, "-i", "job"], cwd=d, env=env, capture_output=True, text=True)
    dat = os.path.join(d, "job.dat")
    frd = os.path.join(d, "job.frd")
    assert r.returncode == 0 and os.path.exists(dat), (
        f"ccx failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    )
    return dat, frd, d


def parse_ccx_dat(dat_path):
    """Parse CalculiX job.dat modal tables: eigenvalues, freq_rad, freq_hz, participation, eff_mass, total_eff_mass."""
    lines = open(dat_path, encoding="utf-8", errors="replace").readlines()
    out = {
        "mode_ids": [],
        "eigenvalues": [],
        "freq_rad": [],
        "freq_hz": [],
        "participation": [],
        "eff_mass": [],
        "total_eff_mass": None,
    }
    pf_by_id = {}
    em_by_id = {}
    sec = None
    for ln in lines:
        if "E I G E N V A L U E" in ln and "O U T P U T" in ln:
            sec = "eig"
            continue
        if "P A R T I C I P A T I O N" in ln:
            sec = "pf"
            continue
        if "E F F E C T I V E   M O D A L   M A S S" in ln:
            sec = "em"
            continue
        if "T O T A L   E F F E C T I V E   M A S S" in ln:
            sec = "tot"
            continue
        if "F R A C T I O N" in ln:
            sec = None
            continue
        toks = ln.split()
        if not toks:
            continue
        if sec == "eig" and toks[0].isdigit() and len(toks) >= 4:
            out["mode_ids"].append(int(toks[0]))
            out["eigenvalues"].append(float(toks[1]))
            out["freq_rad"].append(float(toks[2]))
            out["freq_hz"].append(float(toks[3]))
        elif sec == "pf" and toks[0].isdigit() and len(toks) >= 7:
            pf_by_id[int(toks[0])] = [float(x) for x in toks[1:7]]
        elif sec == "em":
            if toks[0].isdigit() and len(toks) >= 7:
                em_by_id[int(toks[0])] = [float(x) for x in toks[1:7]]
            elif toks[0].upper() == "TOTAL":
                sec = None
        elif sec == "tot":
            try:
                vals = [float(x) for x in toks[:6]]
                if len(vals) == 6:
                    out["total_eff_mass"] = vals
                    sec = None
            except ValueError:
                pass
    # CCX filters EIGENVALUE OUTPUT to [fmin, fmax], while effectivemodalmass.f prints all computed modes;
    # index participation & eff_mass by the mode IDs reported in EIGENVALUE OUTPUT.
    out["participation"] = [pf_by_id[mid] for mid in out["mode_ids"] if mid in pf_by_id]
    out["eff_mass"] = [em_by_id[mid] for mid in out["mode_ids"] if mid in em_by_id]
    return out


def read_frd_disp_blocks(frd_path):
    """Read DISP blocks from a .frd file -> list of dict(node_id -> (ux, uy, uz))."""
    data = open(frd_path, "rb").read()
    blocks = []
    i = 0
    while (i := data.find(b"\n -4  ", i)) >= 0:
        i += 1
        name = data[i + 5:data.index(b"\n", i)].split()[0].decode()
        a, e = data.find(b"\n -1", i), data.find(b"\n -3", i)
        if name != "DISP" or a < 0 or a > e:
            continue
        L = data.index(b"\n", a + 1) - a
        assert (e - a) % L == 0, f"uneven DISP line length in {frd_path}"
        blk = np.frombuffer(data, dtype=np.uint8, count=e - a, offset=a + 1).reshape(-1, L)
        k = (L - 14) // 12
        ids = np.ascontiguousarray(blk[:, 3:13]).view("S10").ravel().astype(np.int64)
        vals = np.ascontiguousarray(blk[:, 13:13 + 12 * k]).view("S12").reshape(-1, k).astype(float)
        blocks.append((ids, vals[:, :3]))
    return blocks


def load_modes_u(u_path, n_nodes, n_modes):
    raw = open(u_path, "rb").read()
    arr = np.frombuffer(raw, dtype=np.float64)
    assert arr.size == n_modes * 3 * n_nodes, f"expected {n_modes * 3 * n_nodes} doubles, got {arr.size}"
    return arr.reshape(n_modes, n_nodes, 3)


def make_c3d10_block(nx, ny, nz, Lx, Ly, Lz, origin=(0.0, 0.0, 0.0), node_off=0, elem_off=0,
                     curve_fn=None, elset="EALL"):
    """Build structured hex mesh split into 5 C3D10 tets per hex (positive Jacobians)."""
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    ox, oy, oz = origin

    def nid(i, j, k):
        return node_off + (i * gy + j) * gz + k + 1

    coords = {}
    node_lines = []
    for i in range(gx):
        for j in range(gy):
            for k in range(gz):
                x = ox + Lx * i / (gx - 1)
                y = oy + Ly * j / (gy - 1)
                z = oz + Lz * k / (gz - 1)
                if curve_fn is not None:
                    x, y, z = curve_fn(i, j, k, gx, gy, gz, x, y, z)
                id_ = nid(i, j, k)
                coords[id_] = (x, y, z)
                node_lines.append(f"{id_}, {x:.12g}, {y:.12g}, {z:.12g}\n")

    FACE_CORNERS = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
    elem_lines = []
    faces = {k: [] for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
    elem_ids = []
    elem_ix = {}
    eid = elem_off

    def emit_tet(a, b, c, d, ix):
        nonlocal eid
        pa, pb, pc, pd = (coords[nid(*p)] for p in (a, b, c, d))
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        wx, wy, wz = pd[0] - pa[0], pd[1] - pa[1], pd[2] - pa[2]
        det = ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx)
        if det < 0:
            b, c = c, b
        eid += 1
        n0, n1, n2, n3 = nid(*a), nid(*b), nid(*c), nid(*d)
        m01 = nid((a[0] + b[0]) >> 1, (a[1] + b[1]) >> 1, (a[2] + b[2]) >> 1)
        m12 = nid((b[0] + c[0]) >> 1, (b[1] + c[1]) >> 1, (b[2] + c[2]) >> 1)
        m20 = nid((c[0] + a[0]) >> 1, (c[1] + a[1]) >> 1, (c[2] + a[2]) >> 1)
        m03 = nid((a[0] + d[0]) >> 1, (a[1] + d[1]) >> 1, (a[2] + d[2]) >> 1)
        m13 = nid((b[0] + d[0]) >> 1, (b[1] + d[1]) >> 1, (b[2] + d[2]) >> 1)
        m23 = nid((c[0] + d[0]) >> 1, (c[1] + d[1]) >> 1, (c[2] + d[2]) >> 1)
        elem_lines.append(f"{eid}, {n0}, {n1}, {n2}, {n3}, {m01}, {m12}, {m20}, {m03}, {m13}, {m23}\n")
        elem_ids.append(eid)
        elem_ix[eid] = ix
        pts = (a, b, c, d)
        for fi, (c0, c1, c2) in enumerate(FACE_CORNERS):
            p0, p1, p2 = pts[c0], pts[c1], pts[c2]
            if p0[0] == 0 and p1[0] == 0 and p2[0] == 0:
                faces["xmin"].append((eid, fi + 1))
            elif p0[0] == gx - 1 and p1[0] == gx - 1 and p2[0] == gx - 1:
                faces["xmax"].append((eid, fi + 1))
            if p0[1] == 0 and p1[1] == 0 and p2[1] == 0:
                faces["ymin"].append((eid, fi + 1))
            elif p0[1] == gy - 1 and p1[1] == gy - 1 and p2[1] == gy - 1:
                faces["ymax"].append((eid, fi + 1))
            if p0[2] == 0 and p1[2] == 0 and p2[2] == 0:
                faces["zmin"].append((eid, fi + 1))
            elif p0[2] == gz - 1 and p1[2] == gz - 1 and p2[2] == gz - 1:
                faces["zmax"].append((eid, fi + 1))

    for ix in range(nx):
        x0, x1 = 2 * ix, 2 * ix + 2
        for iy in range(ny):
            y0, y1 = 2 * iy, 2 * iy + 2
            for iz in range(nz):
                z0, z1 = 2 * iz, 2 * iz + 2
                v0 = (x0, y0, z0); v1 = (x1, y0, z0); v2 = (x1, y1, z0); v3 = (x0, y1, z0)
                v4 = (x0, y0, z1); v5 = (x1, y0, z1); v6 = (x1, y1, z1); v7 = (x0, y1, z1)
                if (ix + iy + iz) & 1 == 0:
                    emit_tet(v0, v1, v2, v5, ix)
                    emit_tet(v0, v2, v3, v7, ix)
                    emit_tet(v0, v4, v5, v7, ix)
                    emit_tet(v2, v5, v6, v7, ix)
                    emit_tet(v0, v2, v5, v7, ix)
                else:
                    emit_tet(v0, v1, v3, v4, ix)
                    emit_tet(v1, v2, v3, v6, ix)
                    emit_tet(v1, v4, v5, v6, ix)
                    emit_tet(v3, v4, v6, v7, ix)
                    emit_tet(v1, v3, v4, v6, ix)

    def nset_face(which):
        out = []
        if which == "xmin":
            for j in range(gy):
                for k in range(gz): out.append(nid(0, j, k))
        elif which == "xmax":
            for j in range(gy):
                for k in range(gz): out.append(nid(gx - 1, j, k))
        elif which == "ymin":
            for i in range(gx):
                for k in range(gz): out.append(nid(i, 0, k))
        elif which == "ymax":
            for i in range(gx):
                for k in range(gz): out.append(nid(i, gy - 1, k))
        elif which == "zmin":
            for i in range(gx):
                for j in range(gy): out.append(nid(i, j, 0))
        elif which == "zmax":
            for i in range(gx):
                for j in range(gy): out.append(nid(i, j, gz - 1))
        return out

    return {
        "nodes_str": "".join(node_lines),
        "elems_str": "".join(elem_lines),
        "nid": nid,
        "gx": gx, "gy": gy, "gz": gz,
        "n_nodes": gx * gy * gz,
        "n_elems": len(elem_ids),
        "elem_ids": elem_ids,
        "elem_ix": elem_ix,
        "faces": faces,
        "nset_face": nset_face,
        "coords": coords,
        "node_ids": sorted(coords.keys()),
    }


def fmt_ids(ids):
    return "".join(", ".join(map(str, ids[i:i + 8])) + "\n" for i in range(0, len(ids), 8))


def assert_modal_parity(
    deck_text,
    *,
    extra_fs_args=(),
    eig_tol=1e-6,
    shape_tol=1e-5,
    mass_tol=1e-5,
    n_rigid=0,
    check_eff_mass=True,
    ref_deck=None,
):
    """Run both fastsolve and ccx.exe on deck_text (ccx.exe on ref_deck, if given) and verify strict modal parity."""
    dat_ccx, frd_ccx, _ = run_ccx_modal(ref_deck or deck_text)
    ccx = parse_ccx_dat(dat_ccx)
    r, d_fs = run_fastsolve(
        deck_text,
        "--tol", "1e-9",
        "--threads", "2",
        "--write-u", "@/modes.f64",
        "--write-dat", "@/fs.dat",
        "--write-frd", "@/fs.frd",
        *extra_fs_args,
    )
    assert r.returncode == 0, f"fastsolve failed (rc={r.returncode}):\n{r.stderr}\n{r.stdout}"
    fs_j = json.loads(r.stdout)
    assert fs_j["analysis"] == "modal"

    ev_ref = np.array(ccx["eigenvalues"], dtype=float)
    ev_fs = np.array(fs_j["eigenvalues"], dtype=float)
    assert len(ev_fs) == len(ev_ref), f"mode count mismatch: fs={len(ev_fs)} ccx={len(ev_ref)}"
    assert fs_j["n_converged"] == len(ev_ref), f"not all modes converged: {fs_j['n_converged']}/{len(ev_ref)}"

    # Elastic scale for rigid-body zero tolerance
    elastic_vals = [abs(v) for v in ev_ref[n_rigid:] if abs(v) > 0]
    lam_scale = elastic_vals[0] if elastic_vals else max(abs(ev_ref).max(), 1.0)

    for k in range(len(ev_ref)):
        if k < n_rigid:
            # Rigid body mode: eigenvalue near 0
            assert abs(ev_fs[k]) <= 1e-6 * lam_scale, f"rigid mode {k+1} eig={ev_fs[k]} vs scale={lam_scale}"
            assert abs(ev_ref[k]) <= 1e-4 * lam_scale
        else:
            rel = abs(ev_fs[k] - ev_ref[k]) / max(abs(ev_ref[k]), 1e-30)
            assert rel <= eig_tol, (
                f"mode {k+1} eig mismatch: fs={ev_fs[k]:.10g} ccx={ev_ref[k]:.10g} rel={rel:.3e} > {eig_tol}"
            )
            hz_rel = abs(fs_j["freq_hz"][k] - ccx["freq_hz"][k]) / max(abs(ccx["freq_hz"][k]), 1e-30)
            assert hz_rel <= eig_tol, f"mode {k+1} Hz mismatch: rel={hz_rel:.3e}"

    # Group modes into clusters (degenerate eigenvalues within 5e-4 relative, or all rigid modes together)
    clusters = []
    if n_rigid > 0:
        clusters.append(list(range(n_rigid)))
    k = n_rigid
    while k < len(ev_ref):
        cl = [k]
        j = k + 1
        while j < len(ev_ref) and abs(ev_ref[j] - ev_ref[k]) / max(abs(ev_ref[k]), 1e-30) < 5e-4:
            cl.append(j)
            j += 1
        clusters.append(cl)
        k = j

    # Check total effective mass & per-cluster effective mass / participation factors
    if check_eff_mass and ccx["total_eff_mass"] is not None:
        tot_ref = np.array(ccx["total_eff_mass"], dtype=float)
        tot_fs = np.array(fs_j["total_effective_mass"], dtype=float)
        tot_scale = np.maximum(np.abs(tot_ref), 1e-30)
        for j in range(6):
            if abs(tot_ref[j]) > 1e-12 * np.max(np.abs(tot_ref)):
                rel = abs(tot_fs[j] - tot_ref[j]) / tot_scale[j]
                assert rel <= mass_tol, f"total_effective_mass[{j}]: fs={tot_fs[j]} ccx={tot_ref[j]} rel={rel:.3e}"
        em_ref = np.array(ccx["eff_mass"], dtype=float)
        em_fs = np.array(fs_j["effective_mass"], dtype=float)
        pf_ref = np.array(ccx["participation"], dtype=float)
        pf_fs = np.array(fs_j["participation_factors"], dtype=float)
        for cl in clusters:
            sum_ref = em_ref[cl].sum(axis=0)
            sum_fs = em_fs[cl].sum(axis=0)
            for j in range(6):
                denom = max(abs(tot_ref[j]), 1e-30)
                err = abs(sum_fs[j] - sum_ref[j]) / denom
                assert err <= mass_tol, (
                    f"cluster {cl} eff_mass[{j}]: fs={sum_fs[j]:.8g} ccx={sum_ref[j]:.8g} rel_to_tot={err:.3e}"
                )
            if len(cl) == 1:
                m0 = cl[0]
                for j in range(6):
                    # Participation factor matches up to global mode sign
                    p_scale = max(math.sqrt(abs(tot_ref[j])), 1e-30)
                    err = abs(abs(pf_fs[m0, j]) - abs(pf_ref[m0, j])) / p_scale
                    assert err <= max(mass_tol, 1e-4), (
                        f"mode {m0+1} |pf[{j}]|: fs={abs(pf_fs[m0,j]):.8g} ccx={abs(pf_ref[m0,j]):.8g}"
                    )

    # Check mode shapes vs ccx .frd (up to sign for simple modes, subspace for degenerate modes)
    if os.path.exists(frd_ccx):
        ccx_blks = read_frd_disp_blocks(frd_ccx)
        fs_blks = read_frd_disp_blocks(os.path.join(d_fs, "fs.frd"))
        assert len(ccx_blks) == len(ev_ref), f"ccx frd has {len(ccx_blks)} DISP blocks, expected {len(ev_ref)}"
        assert len(fs_blks) == len(ev_ref), f"fs frd has {len(fs_blks)} DISP blocks, expected {len(ev_ref)}"
        # Align by node id intersection (deck nodes present in both; ccx may omit unused/pilot or add dummy)
        ids_ref = ccx_blks[0][0]
        ids_fs = fs_blks[0][0]
        pos_fs = {int(nid): idx for idx, nid in enumerate(ids_fs)}
        common_ref_idx = []
        common_fs_idx = []
        for idx_r, nid in enumerate(ids_ref):
            idx_f = pos_fs.get(int(nid))
            if idx_f is not None:
                common_ref_idx.append(idx_r)
                common_fs_idx.append(idx_f)
        common_ref_idx = np.array(common_ref_idx, dtype=np.int64)
        common_fs_idx = np.array(common_fs_idx, dtype=np.int64)
        assert len(common_ref_idx) > 0

        # Also check binary --write-u matches fs.frd
        u_bin = load_modes_u(os.path.join(d_fs, "modes.f64"), fs_j["n_nodes"], len(ev_ref))
        assert u_bin.shape[1] == len(ids_fs)

        # Build matrix of all mode vectors (3*n_common x n_modes)
        V_ref = np.column_stack([ccx_blks[m][1][common_ref_idx].ravel() for m in range(len(ev_ref))])
        V_fs = np.column_stack([u_bin[m][common_fs_idx].ravel() for m in range(len(ev_ref))])

        for cl in clusters:
            A = V_fs[:, cl]
            B = V_ref[:, cl]
            # Solve min_C ||A C - B||_F; CCX frd is 6-digit ASCII so rounding floor is ~5e-6
            C, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
            diff = A @ C - B
            denom = max(float(np.max(np.abs(B))), 1e-30)
            max_rel = float(np.max(np.abs(diff))) / denom
            assert max_rel <= shape_tol, (
                f"cluster {cl} mode shape max_rel={max_rel:.3e} > {shape_tol} (denom={denom:.3e})"
            )

    # The direct solution (the way out for flat elements) finds the same modes on every deck of this file
    r, d_dir = run_fastsolve(deck_text, "--threads", "2", "--write-u", "@/modes.f64", env_extra={"FS_MODAL_DIRECT": "2"})
    assert r.returncode == 0, f"fastsolve failed (rc={r.returncode}):\n{r.stderr}\n{r.stdout}"
    dir_j = json.loads(r.stdout)
    ev_dir = np.array(dir_j["eigenvalues"], dtype=float)
    assert len(ev_dir) == len(ev_fs) and dir_j["n_converged"] == len(ev_fs)
    assert np.all(np.abs(ev_dir[:n_rigid]) <= 1e-6 * lam_scale)
    assert np.all(np.abs(ev_dir[n_rigid:] / ev_fs[n_rigid:] - 1) <= 1e-7), (ev_dir, ev_fs)
    A_fs = load_modes_u(os.path.join(d_fs, "modes.f64"), fs_j["n_nodes"], len(ev_fs))
    A_dir = load_modes_u(os.path.join(d_dir, "modes.f64"), fs_j["n_nodes"], len(ev_fs))
    for cl in clusters:
        A, B = (np.column_stack([U[m].ravel() for m in cl]) for U in (A_dir, A_fs))
        C = np.linalg.lstsq(A, B, rcond=None)[0]
        assert np.abs(A @ C - B).max() <= 1e-5 * np.abs(B).max(), cl
        assert np.abs(C @ C.T - np.eye(len(cl))).max() <= 1e-5, cl  # both have mass 1

    return fs_j, ccx, d_fs


# --------------------------------------------------------------------------- Tests

def test_cpp_modal_unit_suite():
    assert os.path.exists(UNIT_EXE), f"missing {UNIT_EXE}"
    r = subprocess.run([UNIT_EXE], capture_output=True, text=True)
    assert r.returncode == 0, f"fastsolve_modal_tests failed:\n{r.stdout}\n{r.stderr}"


def test_cantilever_pmg_and_amg_and_dat_frd_roundtrip():
    m = make_c3d10_block(4, 2, 1, 20.0, 4.0, 2.0)
    fix = fmt_ids(m["nset_face"]("xmin"))
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FIX\n{fix}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n8\n*NODE FILE\nU\n*END STEP\n"
    )
    fs_pmg, ccx, d_pmg = assert_modal_parity(deck, extra_fs_args=("--method", "pmg"))
    fs_amg, _, _ = assert_modal_parity(deck, extra_fs_args=("--method", "amg"))
    for k in range(8):
        assert abs(fs_pmg["eigenvalues"][k] - fs_amg["eigenvalues"][k]) / fs_pmg["eigenvalues"][k] < 1e-7

    # Roundtrip check with app/viz.py:read_frd(..., with_100cl=True) and app/solvers.py:dat_table
    viz = _load_app_module("ratchet_viz", "viz.py")
    frd_path = os.path.join(d_pmg, "fs.frd")
    out_frd, cl_hz = viz.read_frd(frd_path, with_100cl=True)
    assert "DISP" in out_frd and len(out_frd["DISP"]) == 8
    assert len(cl_hz) == 8
    for k in range(8):
        assert abs(cl_hz[k] - fs_pmg["freq_hz"][k]) / max(fs_pmg["freq_hz"][k], 1e-30) < 2e-5
        assert out_frd["DISP"][k].shape == (m["n_nodes"], 4)

    # The app's own reader of job.dat, with the column it takes for a frequency
    solvers = _load_app_module("ratchet_solvers", "solvers.py")
    vals = solvers.dat_table(os.path.join(d_pmg, "fs.dat"), "E I G E N V A L U E", -2)
    assert len(vals) == 8
    for k in range(8):
        assert abs(vals[k] - fs_pmg["freq_hz"][k]) / max(fs_pmg["freq_hz"][k], 1e-30) < 1e-6


def test_curved_mesh_parity():
    def curve(i, j, k, gx, gy, gz, x, y, z):
        # Bend beam gently in z and perturb interior mid-side nodes so Jacobians vary across all 4 GPs
        s = x / 16.0
        z2 = z + 0.8 * s * s
        if (i % 2 == 1) or (j % 2 == 1) or (k % 2 == 1):
            if 0 < i < gx - 1 and 0 < j < gy - 1 and 0 < k < gz - 1:
                x += 0.03 * math.sin(i + 2 * j + 3 * k)
                y += 0.02 * math.cos(2 * i + j + k)
                z2 += 0.02 * math.sin(i - j + 2 * k)
        return x, y, z2

    m = make_c3d10_block(4, 2, 1, 16.0, 4.0, 2.5, curve_fn=curve)
    fix = fmt_ids(m["nset_face"]("xmin"))
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FIX\n{fix}"
        f"*MATERIAL, NAME=AL\n*ELASTIC\n70000.0, 0.33\n*DENSITY\n2.7e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=AL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    )
    assert_modal_parity(deck)


def test_multi_material_parity():
    m = make_c3d10_block(4, 2, 1, 20.0, 4.0, 2.0)
    e_left = [eid for eid in m["elem_ids"] if m["elem_ix"][eid] < 2]
    e_right = [eid for eid in m["elem_ids"] if m["elem_ix"][eid] >= 2]
    fix = fmt_ids(m["nset_face"]("xmin"))
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*ELSET, ELSET=ELEFT\n{fmt_ids(e_left)}"
        f"*ELSET, ELSET=ERIGHT\n{fmt_ids(e_right)}"
        f"*NSET, NSET=FIX\n{fix}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*MATERIAL, NAME=AL\n*ELASTIC\n70000.0, 0.33\n*DENSITY\n2.70e-9\n"
        f"*SOLID SECTION, ELSET=ELEFT, MATERIAL=STEEL\n"
        f"*SOLID SECTION, ELSET=ERIGHT, MATERIAL=AL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    )
    assert_modal_parity(deck)


def test_free_free_six_rigid_body_modes():
    m = make_c3d10_block(3, 2, 1, 15.0, 5.0, 3.0)
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*STEP\n*FREQUENCY\n12\n*NODE FILE\nU\n*END STEP\n"
    )
    # CalculiX factorizes K itself, singular for a free body: its answer then moves by up to 3e-5 with the build and the
    # number of threads. Springs to ground of 6e-9 of mode 7 make K regular and shift no elastic mode by more than that.
    ground = "".join(f"*ELEMENT, TYPE=SPRING1, ELSET=GROUND{d}\n" + "".join(f"{900000 + 10000 * d + i}, {i}\n" for i in m["node_ids"]) for d in (1, 2, 3))
    ground += "".join(f"*SPRING, ELSET=GROUND{d}\n{d}\n1.0e-5\n" for d in (1, 2, 3))
    fs_j, _, d_iter = assert_modal_parity(deck, n_rigid=6, ref_deck=deck.replace("*STEP\n", ground + "*STEP\n"))
    # Always verify strict <=1e-10 eig & <=1e-8 shape self-consistency against exact dense eigensolve.
    r_dense, d_dense = run_fastsolve(
        deck, "--tol", "1e-9", "--threads", "1", "--write-u", "@/modes.f64",
        env_extra={"FS_MODAL_DENSE_MAX": "5000"},
    )
    assert r_dense.returncode == 0, f"dense modal failed:\n{r_dense.stderr}"
    dense_j = json.loads(r_dense.stdout)
    u_iter = load_modes_u(os.path.join(d_iter, "modes.f64"), fs_j["n_nodes"], 12)
    u_dense = load_modes_u(os.path.join(d_dense, "modes.f64"), dense_j["n_nodes"], 12)
    for k in range(6, 12):
        rel = abs(fs_j["eigenvalues"][k] - dense_j["eigenvalues"][k]) / abs(dense_j["eigenvalues"][k])
        assert rel <= 1e-10, f"free-free iter vs dense mode {k+1} rel={rel:.3e}"
        a = u_iter[k].ravel()
        b = u_dense[k].ravel()
        c = float(np.dot(a, b) / max(float(np.dot(a, a)), 1e-30))
        sh_rel = float(np.max(np.abs(c * a - b))) / max(float(np.max(np.abs(b))), 1e-30)
        assert sh_rel <= 1e-8, f"free-free iter vs dense mode {k+1} shape rel={sh_rel:.3e}"


@pytest.mark.parametrize("held", [False, True])
def test_flat_elements_are_solved_directly(held):
    # one element over the thickness, 14 times as wide as thick: the tet4 coarse space locks and the iteration stands still
    m = make_c3d10_block(14, 14, 1, 1000.0, 1000.0, 5.0)
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FIX\n{fmt_ids(m['nset_face']('xmin'))}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        + ("*BOUNDARY\nFIX, 1, 3\n" if held else "") +
        f"*STEP\n*FREQUENCY\n10\n*NODE FILE\nU\n*END STEP\n"
    )
    r, _ = run_fastsolve(deck, "--threads", "2")
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    assert j["n_converged"] == 10 and j["iters"] < 100, (j["n_converged"], j["iters"])
    ccx = parse_ccx_dat(run_ccx_modal(deck)[0])
    first = 0 if held else 6
    f, ref = np.array(j["freq_hz"]), np.array(ccx["freq_hz"])
    assert np.all(np.abs(f[:first]) < 1e-3 * ref[6])
    assert np.all(np.abs(f[first:] / ref[first:] - 1) < 1e-5), (f, ref)


def test_free_motions_are_not_asked_for_their_stress():
    """The six motions of a free part have no stress. How far rounding lifts their values depends on the processor and the number of
    threads: a limit far under it stands in for that. Asked for a stress that never comes to rest, they held up the other modes
    ('only 9 of 10 modes converged' for a part that is fine)."""
    m = make_c3d10_block(40, 3, 3, 1000.0, 10.0, 10.0)
    deck = (
        f"*NODE\n{m['nodes_str']}*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        "*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        "*STEP\n*FREQUENCY\n10\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    hz, steps = [], []
    for limit in ({}, {"FS_MODAL_FREE": "1e-30"}):
        r, _ = run_fastsolve(deck, "--threads", "2", env_extra={"FS_MODAL_DENSE_MAX": "0", "FS_MODAL_DIRECT": "0", **limit})
        assert r.returncode == 0, r.stdout + r.stderr
        j = json.loads(r.stdout)
        assert j["n_converged"] == 10
        hz.append(np.array(j["freq_hz"])); steps.append(j["iters"])
    assert steps[1] <= steps[0] + 2, steps
    assert np.all(hz[0][:6] < 1e-3 * hz[0][6]) and np.abs(hz[1][6:] / hz[0][6:] - 1).max() < 1e-6, hz


def test_symmetric_repeated_modes():
    # Square cross-section cantilever -> repeated degenerate bending pairs
    m = make_c3d10_block(4, 2, 2, 20.0, 4.0, 4.0)
    fix = fmt_ids(m["nset_face"]("xmin"))
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FIX\n{fix}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n8\n*NODE FILE\nU\n*END STEP\n"
    )
    fs_j, _, _ = assert_modal_parity(deck)
    # Confirm modes 1 & 2 are genuinely degenerate (repeated)
    assert abs(fs_j["freq_hz"][1] - fs_j["freq_hz"][0]) / fs_j["freq_hz"][0] < 1e-4


def tie_deck(extra):
    # Two blocks separated at x=8 with different transverse subdivisions (non-conforming tie!)
    m1 = make_c3d10_block(2, 2, 2, 8.0, 4.0, 3.0, origin=(0.0, 0.0, 0.0), node_off=0, elem_off=0)
    m2 = make_c3d10_block(2, 1, 1, 8.0, 4.0, 3.0, origin=(8.0, 0.0, 0.0), node_off=m1["n_nodes"], elem_off=m1["n_elems"])
    fix = fmt_ids(m1["nset_face"]("xmin"))
    s_master = "".join(f"{e}, S{f}\n" for e, f in m1["faces"]["xmax"])
    s_slave = "".join(f"{e}, S{f}\n" for e, f in m2["faces"]["xmin"])
    return (
        f"*NODE\n{m1['nodes_str']}{m2['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m1['elems_str']}{m2['elems_str']}"
        f"*NSET, NSET=FIX\n{fix}*NSET, NSET=SIDE\n{fmt_ids(m2['nset_face']('ymin'))}"
        f"*SURFACE, NAME=SMASTER, TYPE=ELEMENT\n{s_master}"
        f"*SURFACE, NAME=SSLAVE, TYPE=ELEMENT\n{s_slave}"
        f"*TIE, NAME=T1, POSITION TOLERANCE=0.1\nSSLAVE, SMASTER\n"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"{extra(m1, m2)}"
        f"*STEP\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    )


@pytest.mark.parametrize("side", ["", "3, 3", "1, 1", "1, 2"])
def test_tie_parity(side):
    # side: local directions held on the ymin face of the tied part, axes turned by 30 degrees; its nodes on the tie are held and tied
    turned = "*TRANSFORM, NSET=SIDE, TYPE=R\n0.866025403784, 0.5, 0.0, -0.5, 0.866025403784, 0.0\n"
    assert_modal_parity(tie_deck(lambda m1, m2: side and f"{turned}*BOUNDARY\nSIDE, {side}\n"), check_eff_mass=not side)


def test_equation_on_tied_node_is_refused():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "job.inp"), "w") as f:
            f.write(tie_deck(lambda m1, m2: f"*EQUATION\n2\n{m2['nset_face']('xmax')[0]}, 3, 1., {m2['nset_face']('xmin')[0]}, 3, -1.\n"))
        with open(os.path.join(d, "job.json"), "w") as f:
            json.dump({"format": 1, "deck": "job.inp", "result": "job.res", "analysis": "modal", "must": ["eigenvalues"], "want": [], "threads": 2}, f)
        r = subprocess.run([EXE, "--job", "job.json"], cwd=d, capture_output=True, text=True)
    assert r.returncode == 3 and "@reason *EQUATION on a tied node" in r.stdout, (r.returncode, r.stdout)


def test_rigid_body_parity():
    # Cantilever clamped at xmin, rigid end-cap at xmax (free to translate/rotate as rigid body)
    m = make_c3d10_block(3, 2, 1, 15.0, 4.0, 2.0)
    n_ref = m["n_nodes"] + 1
    n_rot = m["n_nodes"] + 2
    fix = fmt_ids(m["nset_face"]("xmin"))
    end = fmt_ids(m["nset_face"]("xmax"))
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"{n_ref}, 15.0, 2.0, 1.0\n"
        f"{n_rot}, 15.0, 2.0, 1.0\n"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FIX\n{fix}"
        f"*NSET, NSET=END\n{end}"
        f"*RIGID BODY, NSET=END, REF NODE={n_ref}, ROT NODE={n_rot}\n"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    )
    # CCX effectivemodalmass.f sets rot_node theta=1 during translational excitation; fastsolve computes
    # physically exact global participation/effective mass. Verify strict eig/shape parity + mass invariants.
    fs_j, _, _ = assert_modal_parity(deck, check_eff_mass=False)
    tot_fs = np.array(fs_j["total_effective_mass"], dtype=float)
    em_fs = np.array(fs_j["effective_mass"], dtype=float)
    pf_fs = np.array(fs_j["participation_factors"], dtype=float)
    full_mass = 7.85e-9 * 15.0 * 4.0 * 2.0
    assert np.all(tot_fs > 0.0)
    assert np.all(tot_fs[:3] < full_mass)  # xmin clamped removes boundary mass
    assert np.allclose(em_fs, pf_fs ** 2, rtol=1e-7, atol=1e-30)
    assert np.all(em_fs.sum(axis=0) <= tot_fs * (1.0 + 1e-7))


def test_equation_parity():
    # Cantilever with *EQUATION tying two tip corner nodes' z-displacements and coupling x/y
    m = make_c3d10_block(3, 2, 1, 15.0, 4.0, 2.0)
    fix = fmt_ids(m["nset_face"]("xmin"))
    nA = m["nid"](m["gx"] - 1, 0, 0)
    nB = m["nid"](m["gx"] - 1, m["gy"] - 1, 0)
    nC = m["nid"](m["gx"] - 1, 0, m["gz"] - 1)
    nD = m["nid"](m["gx"] - 1, m["gy"] - 1, m["gz"] - 1)
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FIX\n{fix}"
        f"*EQUATION\n2\n{nA}, 3, 1.0, {nB}, 3, -1.0\n"
        f"3\n{nC}, 2, 1.0, {nD}, 2, -0.5, {nA}, 1, -0.25\n"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    )
    # CCX effectivemodalmass.f only sets independent DOFs to 1 in *EQUATION models; fastsolve uses exact
    # physical rigid-body excitation. Verify strict eig/shape parity + exact mass invariants.
    fs_j, _, _ = assert_modal_parity(deck, check_eff_mass=False)
    tot_fs = np.array(fs_j["total_effective_mass"], dtype=float)
    em_fs = np.array(fs_j["effective_mass"], dtype=float)
    pf_fs = np.array(fs_j["participation_factors"], dtype=float)
    assert np.all(tot_fs > 0.0)
    assert np.allclose(em_fs, pf_fs ** 2, rtol=1e-7, atol=1e-30)
    assert np.all(em_fs.sum(axis=0) <= tot_fs * (1.0 + 1e-7))


def test_transform_rect_and_cyl_parity():
    # Skewed roller support via *TRANSFORM TYPE=R on xmax and TYPE=C on ymin
    m = make_c3d10_block(3, 2, 1, 15.0, 4.0, 2.0, origin=(1.0, 1.0, 0.0))
    fix = fmt_ids(m["nset_face"]("xmin"))
    tip = fmt_ids(m["nset_face"]("xmax"))
    side_ids = [nid for nid in m["nset_face"]("ymin") if nid not in set(m["nset_face"]("xmin")) and nid not in set(m["nset_face"]("xmax"))]
    side = fmt_ids(side_ids)
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FIX\n{fix}"
        f"*NSET, NSET=TIP\n{tip}"
        f"*NSET, NSET=SIDE\n{side}"
        f"*TRANSFORM, NSET=TIP, TYPE=R\n0.866025403784, 0.5, 0.0, -0.5, 0.866025403784, 0.0\n"
        f"*TRANSFORM, NSET=SIDE, TYPE=C\n0.0, 0.0, 0.0, 0.0, 0.0, 1.0\n"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\nTIP, 1, 1\nSIDE, 2, 2\n"
        f"*STEP\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    )
    # CCX effectivemodalmass.f sets local DOF 1=1 instead of global X=1 on *TRANSFORM nodes; fastsolve
    # transforms global rigid-body motion into local coordinates. Verify strict eig/shape parity + Z exact.
    fs_j, ccx, _ = assert_modal_parity(deck, check_eff_mass=False)
    tot_fs = np.array(fs_j["total_effective_mass"], dtype=float)
    tot_ccx = np.array(ccx["total_eff_mass"], dtype=float)
    em_fs = np.array(fs_j["effective_mass"], dtype=float)
    em_ccx = np.array(ccx["eff_mass"], dtype=float)
    # Z-axis is unaffected by both XY-plane transforms -> exact match with CCX!
    assert abs(tot_fs[2] - tot_ccx[2]) / tot_ccx[2] <= 1e-5
    assert np.allclose(em_fs[:, 2], em_ccx[:, 2], rtol=1e-4, atol=1e-5 * tot_ccx[2])
    assert np.all(em_fs.sum(axis=0) <= tot_fs * (1.0 + 1e-10))


def test_springs_1_2_a_parity():
    # Cantilever with grounded SPRING1, DOF-coupled SPRING2, and axial SPRINGA
    m = make_c3d10_block(3, 2, 1, 15.0, 4.0, 2.0)
    fix = fmt_ids(m["nset_face"]("xmin"))
    nA = m["nid"](m["gx"] - 1, 0, 0)
    nB = m["nid"](m["gx"] - 1, m["gy"] - 1, m["gz"] - 1)
    nC = m["nid"](m["gx"] - 1, 0, m["gz"] - 1)
    nD = m["nid"](m["gx"] // 2, m["gy"] - 1, 0)
    e0 = m["n_elems"]
    deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*ELEMENT, TYPE=SPRING1, ELSET=ES1\n{e0 + 1}, {nA}\n"
        f"*ELEMENT, TYPE=SPRING2, ELSET=ES2\n{e0 + 2}, {nB}, {nC}\n"
        f"*ELEMENT, TYPE=SPRINGA, ELSET=ESA\n{e0 + 3}, {nB}, {nD}\n"
        f"*SPRING, ELSET=ES1\n3\n500.0\n"
        f"*SPRING, ELSET=ES2\n2, 3\n350.0\n"
        f"*SPRING, ELSET=ESA\n\n800.0\n"
        f"*NSET, NSET=FIX\n{fix}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n6\n*NODE FILE\nU\n*END STEP\n"
    )
    assert_modal_parity(deck)


def test_step_bcs_and_freq_window():
    # Model-level BC on xmin, plus step-level *BOUNDARY adding z-roller on xmax, plus fmin/fmax window
    m = make_c3d10_block(4, 2, 1, 20.0, 4.0, 2.0)
    fix = fmt_ids(m["nset_face"]("xmin"))
    tip = fmt_ids(m["nset_face"]("xmax"))
    base_deck = (
        f"*NODE\n{m['nodes_str']}"
        f"*ELEMENT, TYPE=C3D10, ELSET=EALL\n{m['elems_str']}"
        f"*NSET, NSET=FIX\n{fix}"
        f"*NSET, NSET=TIP\n{tip}"
        f"*MATERIAL, NAME=STEEL\n*ELASTIC\n210000.0, 0.3\n*DENSITY\n7.85e-9\n"
        f"*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n"
        f"*BOUNDARY\nFIX, 1, 3\n"
        f"*STEP\n*FREQUENCY\n6\n*BOUNDARY\nTIP, 3, 3\n*NODE FILE\nU\n*END STEP\n"
    )
    fs_all, _, _ = assert_modal_parity(base_deck)
    # Now pick a strict frequency window [fmin, fmax] containing modes 2..4
    f_hz = fs_all["freq_hz"]
    fmin = 0.5 * (f_hz[0] + f_hz[1])
    fmax = 0.5 * (f_hz[3] + f_hz[4])
    win_deck = base_deck.replace("*FREQUENCY\n6\n", f"*FREQUENCY\n6, {fmin:.6f}, {fmax:.6f}\n")
    fs_win, ccx_win, _ = assert_modal_parity(win_deck, check_eff_mass=True)
    assert len(fs_win["freq_hz"]) == 3
    for i in range(3):
        assert abs(fs_win["freq_hz"][i] - f_hz[i + 1]) / f_hz[i + 1] < 1e-6
