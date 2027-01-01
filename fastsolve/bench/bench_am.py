"""Additive-manufacturing (AM) inherent-strain build benchmark for fastsolve: 3 tiers, native deck vs ccx.

Geometry: a stepped L-cantilever overhang on a clamped baseplate, built layer by layer (strain-free birth with
*MODEL CHANGE, ADD then the layer's isotropic inherent strain), then the baseplate cut-off (REMOVE + 3-2-1 support).
Mesh: alternating-parity 5-tet-per-hex C3D10 on a boolean hex mask (conformal, unused grid nodes pruned).

Tiers:  tier1 (tier1_medium)     20 layers, ~120k DOF,  40 steps
        tier2 (tier2_fullscale)  50 layers, ~600k DOF, 100 steps
        tier3 (tier3_layers)     80 layers,  ~60k DOF, 160 steps

Two decks per tier, cached in fastsolve/build/am_bench_decks/<tier>/:
  native.inp + build.fseig  one material, *INHERENT STRAIN, FILE=build.fseig (auto step, FSEIG001 sidecar)
  ccx.inp                   *EXPANSION, ZERO=-1 tables + *TEMPERATURE NALL, k (the companion deck for ccx)

AM_SCORE = geomean over the executed tiers of t_wall (ms), t_wall = t_read + t_setup + t_solve + t_stress
(t_write of --write-u / --write-vm is left out).

Usage:
    python fastsolve/bench/bench_am.py [--tiers tier1,tier2,tier3] [--threads 8] [--tol 1e-8 | --tols 1e-8,1e-5]
        [--ccx | --no-ccx] [--rerun-ccx] [--ccx-threads 4] [--ccx-timeout 480] [--ccx-max-rss-gb 9.0]
        [--save-ref] [--check-ref] [--ref path] [--trace] [--out-json path] [--no-lock]

Heavy runs (fastsolve with n_dof >= 100k, every ccx run) hold the shared build lock
(build_lock.py) (one heavy run at a time on this PC).
Needs numpy and psutil.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime

import numpy as np
import psutil

from build_lock import BuildLock

HERE = os.path.dirname(os.path.abspath(__file__))
FASTSOLVE_DIR = os.path.abspath(os.path.join(HERE, ".."))
EXE = os.path.join(FASTSOLVE_DIR, "build", "fastsolve.exe" if os.name == "nt" else "fastsolve")
CACHE_DIR = os.path.join(FASTSOLVE_DIR, "build", "am_bench_decks")
REF_PATH = os.path.join(CACHE_DIR, "ref_baseline.json")
LOCK = os.environ.get("FASTSOLVE_LOCK") or None  # None: the default of BuildLock
CCX = (os.environ.get("BENCH_CCX") or os.environ.get("FASTSOLVE_CCX")
       or shutil.which("ccx") or "ccx")

SPEC_VERSION = "am-bench-4"
E_MOD, NU = 110000.0, 0.3          # Ti-6Al-4V
EPS_ODD, EPS_EVEN = -3.0e-3, -2.0e-3  # isotropic inherent strain of odd / even build layers
HX = HY = HZ = 1.0                 # 1 mm cubic superlayer hexes (exact 45-deg self-supporting LPBF overhang)
HEAVY_DOF = 100_000

TIERS = {
    "tier1": dict(name="tier1_medium", nb=2, n_layers=20, nx=22, ny=14, stem_nx=12, n_stem=6, n_trans=10, all_out=True),
    "tier2": dict(name="tier2_fullscale", nb=2, n_layers=50, nx=38, ny=18, stem_nx=16, n_stem=14, n_trans=22, all_out=False),
    "tier3": dict(name="tier3_layers", nb=2, n_layers=80, nx=8, ny=5, stem_nx=4, n_stem=32, n_trans=24, all_out=True),
}

U_GATE, VM_GATE = 2e-5, 5e-5  # field error gates at tol <= 1e-8 (relative to the step's peak over active nodes)


def gates(tol):
    """Field error gates for a solver tolerance: the tol <= 1e-8 bounds, widened ~linearly for looser tolerances."""
    return max(U_GATE, 100.0 * tol), max(VM_GATE, 250.0 * tol)


# ------------------------------------------------------------------------------------------------ mesh + decks

def _tet_templates():
    """Per hex parity: (5, 10, 3) grid offsets (half-hex units) of the C3D10 nodes, positive orientation."""
    V = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]
    split = {0: [(0, 1, 2, 5), (0, 2, 3, 7), (0, 4, 5, 7), (2, 5, 6, 7), (0, 2, 5, 7)],
             1: [(0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6)]}
    out = {}
    for par, tets in split.items():
        T = []
        for t in tets:
            a, b, c, d = (np.array(V[i]) for i in t)
            if np.linalg.det(np.array([b - a, c - a, d - a], dtype=float)) < 0:
                b, c = c, b
            T.append([a, b, c, d, (a + b) // 2, (b + c) // 2, (c + a) // 2, (a + d) // 2, (b + d) // 2, (c + d) // 2])
        out[par] = np.array(T, dtype=np.int64)
    return out


def x_end_of_layer(k, p):
    """Number of hexes in x of build layer k (1-based): stem, 45-deg stepped overhang ramp, full cantilever arm."""
    n = p["n_layers"]
    n_stem, n_trans = p["n_stem"], p["n_trans"]
    if k <= n_stem:
        return p["stem_nx"]
    if k <= n_stem + n_trans:
        j = k - n_stem
        return p["stem_nx"] + int(round((p["nx"] - p["stem_nx"]) * j / n_trans))
    return p["nx"]


def build_mesh(p):
    nb, nl, nx, ny = p["nb"], p["n_layers"], p["nx"], p["ny"]
    nz = nb + nl
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    active = np.zeros((nx, ny, nz), dtype=bool)
    active[:, :, :nb] = True
    for k in range(1, nl + 1):
        active[:x_end_of_layer(k, p), :, nb + k - 1] = True
    iz, ix, iy = np.nonzero(np.transpose(active, (2, 0, 1)))  # layer-major hex order: each layer contiguous
    H = np.stack([ix, iy, iz], axis=1)
    layer_hex = np.where(iz < nb, 0, iz - nb + 1)
    tpl = _tet_templates()
    par = (ix + iy + iz) & 1
    G = np.where(par[:, None, None, None] == 0, tpl[0][None], tpl[1][None]) + 2 * H[:, None, None, :]
    lin = (G[..., 0] * gy + G[..., 1]) * gz + G[..., 2]          # (M, 5, 10)
    used = np.unique(lin)
    conn = (np.searchsorted(used, lin) + 1).reshape(-1, 10)       # node ids 1..N, elements 5m + t + 1
    layer_elem = np.repeat(layer_hex, 5)
    gi, rem = np.divmod(used, gy * gz)
    gj, gk = np.divmod(rem, gz)
    xyz = np.stack([gi * (HX / 2), gj * (HY / 2), gk * (HZ / 2)], axis=1)
    n_nodes = len(used)
    min_l = np.full(n_nodes, nl + 1, dtype=np.int64)
    max_l = np.full(n_nodes, -1, dtype=np.int64)
    flat = conn.ravel() - 1
    lrep = np.repeat(layer_elem, 10)
    np.minimum.at(min_l, flat, lrep)
    np.maximum.at(max_l, flat, lrep)

    def nid(i, j, k):
        q = np.searchsorted(used, (i * gy + j) * gz + k)
        assert used[q] == (i * gy + j) * gz + k, ("grid node not in the mesh", i, j, k)
        return int(q) + 1

    kz = 2 * nb
    support = (nid(0, 0, kz), nid(2 * p["stem_nx"], 0, kz), nid(0, 2 * ny, kz))
    bottom = (np.nonzero(gk == 0)[0] + 1).tolist()
    layer_range = {}
    for L in range(nl + 1):
        e = np.nonzero(layer_elem == L)[0]
        layer_range[L] = (int(e[0]) + 1, int(e[-1]) + 1)
        assert e[-1] - e[0] + 1 == len(e)
    return dict(xyz=xyz, conn=conn, n_nodes=n_nodes, n_elems=len(conn), layer_range=layer_range, support=support,
                bottom=bottom, min_layer=min_l, max_layer=max_l)


def _ids(ids, per=8):
    ids = list(ids)
    return "".join(", ".join(map(str, ids[i:i + per])) + "\n" for i in range(0, len(ids), per))


def layer_strain(k):
    return EPS_ODD if k % 2 else EPS_EVEN


def write_fseig(path, steps):
    """FSEIG001 sidecar: steps = list of (eids array, eps scalar or None)."""
    table, recs, off = [], [], 0
    rec_t = np.dtype([("eid", "<i8"), ("e", "<f8", (6,))])
    for eids, eps in steps:
        n = 0 if eids is None else len(eids)
        table.append(np.array([off, n], dtype="<u8").tobytes())
        if n:
            r = np.zeros(n, dtype=rec_t)
            r["eid"] = eids
            r["e"][:, :3] = eps
            recs.append(r.tobytes())
        off += n
    with open(path, "wb") as f:
        f.write(b"FSEIG001" + np.array([len(steps), 0], dtype="<u4").tobytes() + b"".join(table) + b"".join(recs))


def spec_hash(p):
    s = json.dumps({"v": SPEC_VERSION, "p": p, "E": E_MOD, "nu": NU, "e": [EPS_ODD, EPS_EVEN], "h": [HX, HY, HZ]},
                   sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def ensure_tier(tier):
    p = TIERS[tier]
    d = os.path.join(CACHE_DIR, tier)
    meta_p = os.path.join(d, "meta.json")
    h = spec_hash(p)
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        if meta.get("spec_hash") == h and all(os.path.exists(os.path.join(d, f)) for f in ("native.inp", "ccx.inp", "build.fseig")):
            return d, meta
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    m = build_mesh(p)
    nl, N = p["n_layers"], m["n_nodes"]
    ns = 2 * nl
    node_txt = "".join(f"{i + 1}, {x:.12g}, {y:.12g}, {z:.12g}\n" for i, (x, y, z) in enumerate(m["xyz"].tolist()))
    elem_txt = "".join(f"{e + 1}, " + ", ".join(map(str, c)) + "\n" for e, c in enumerate(m["conn"].tolist()))
    na, nbn, nc = m["support"]
    head = ["*HEADING\nAM inherent-strain build bench " + tier + "\n*NODE\n", node_txt,
            "*ELEMENT, TYPE=C3D10, ELSET=EALL\n", elem_txt,
            "*NSET, NSET=NALL\n" + _ids(range(1, N + 1)), "*NSET, NSET=NBOT\n" + _ids(m["bottom"]),
            f"*NSET, NSET=NA\n{na}\n*NSET, NSET=NB\n{nbn}\n*NSET, NSET=NC\n{nc}\n"]
    for L in range(nl + 1):
        a, b = m["layer_range"][L]
        head.append(f"*ELSET, ELSET={'BASE' if L == 0 else 'L%d' % L}\n" + _ids(range(a, b + 1)))  # explicit: ccx 2.24 mishandles GENERATE sets in *MODEL CHANGE
    head = "".join(head)
    req = "*NODE FILE\nU\n*EL FILE\nS\n"
    st = "*STEP, NLGEOM, INC=100\n*STATIC\n1.0, 1.0, 1e-5, 1.0\n"

    def steps(strain):
        out = []

        def r(s):  # output requests: all steps, or the last two (end of build, cut-off) on tier2
            return req if (p["all_out"] or s >= ns - 2) else ""
        rm = "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n" + _ids([f"L{k}" for k in range(2, nl + 1)], 8)
        out.append(st + rm + strain(1) + r(0) + "*END STEP\n")
        s = 1
        for k in range(2, nl + 1):
            out.append(st + f"*MODEL CHANGE, TYPE=ELEMENT, ADD\nL{k}\n" + r(s) + "*END STEP\n")
            out.append(st + strain(k) + r(s + 1) + "*END STEP\n")
            s += 2
        out.append(st + "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nBASE\n"
                   "*BOUNDARY, OP=NEW\nNA, 1, 3, 0.0\nNB, 2, 3, 0.0\nNC, 3, 3, 0.0\n" + r(s) + "*END STEP\n")
        assert s == ns - 1
        return "".join(out)

    native = (head + f"*MATERIAL, NAME=TI64\n*ELASTIC\n{E_MOD:g}, {NU:g}\n*SOLID SECTION, ELSET=EALL, MATERIAL=TI64\n"
              + "*BOUNDARY\nNBOT, 1, 3, 0.0\n" + steps(lambda k: "*INHERENT STRAIN, FILE=build.fseig\n"))
    mats = [f"*MATERIAL, NAME=MBASE\n*ELASTIC\n{E_MOD:g}, {NU:g}\n*SOLID SECTION, ELSET=BASE, MATERIAL=MBASE\n"]
    for k in range(1, nl + 1):
        # ccx reads each field as f20.0: keep every value <= 20 chars (.17g E-notation overflows)
        tab = "".join(f"{(layer_strain(k) / (t + 1) if t >= k else 0.0):.12e}, {t:.1f}\n" for t in range(nl + 1))
        mats.append(f"*MATERIAL, NAME=ML{k}\n*ELASTIC\n{E_MOD:g}, {NU:g}\n*EXPANSION, ZERO=-1.0\n{tab}"
                    f"*SOLID SECTION, ELSET=L{k}, MATERIAL=ML{k}\n")
    ccx = (head + "".join(mats) + "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n*BOUNDARY\nNBOT, 1, 3, 0.0\n"
           + steps(lambda k: f"*TEMPERATURE\nNALL, {k:.1f}\n"))
    with open(os.path.join(d, "native.inp"), "w") as f:
        f.write(native)
    with open(os.path.join(d, "ccx.inp"), "w") as f:
        f.write(ccx)
    fs_steps = [(None, None)] * ns
    for k in range(1, nl + 1):
        a, b = m["layer_range"][k]
        fs_steps[0 if k == 1 else 2 * k - 2] = (np.arange(a, b + 1, dtype=np.int64), layer_strain(k))
    write_fseig(os.path.join(d, "build.fseig"), fs_steps)
    meta = dict(tier=tier, name=p["name"], spec_version=SPEC_VERSION, spec_hash=h, params=p,
                n_nodes=N, n_elems=m["n_elems"], n_dof=3 * N, n_steps=ns, n_layers=nl,
                support=list(m["support"]), layer_elem_range={str(k): v for k, v in m["layer_range"].items()},
                x_end=[x_end_of_layer(k, p) for k in range(1, nl + 1)],
                node_min_layer=m["min_layer"].tolist(), node_max_layer=m["max_layer"].tolist(),
                active_rule="step s<n_steps-1: node active iff node_min_layer <= (s+3)//2; "
                            "last step (cut-off): node_max_layer >= 1")
    with open(meta_p, "w") as f:
        json.dump(meta, f)
    print(f"  [{tier}] decks written in {time.time() - t0:.1f} s: {N} nodes, {m['n_elems']} C3D10, {3 * N} DOF, {ns} steps",
          flush=True)
    return d, meta


def active_mask(meta, s):
    if s == meta["n_steps"] - 1:
        return np.asarray(meta["node_max_layer"]) >= 1
    return np.asarray(meta["node_min_layer"]) <= (s + 3) // 2


def saved_steps(meta):
    """Steps kept in the reference snapshots (and ccx output): all, or end of build + cut-off on tier2."""
    ns = meta["n_steps"]
    return list(range(ns)) if meta["params"]["all_out"] else [ns - 2, ns - 1]


def vm_of(S):
    sxx, syy, szz, sxy, syz, szx = (S[..., i] for i in range(6))
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (sxy ** 2 + syz ** 2 + szx ** 2))


def field_errors(meta, steps, U, VM, Ur, VMr, mask_ref=None):
    """Per step: (max |du| / max |u_ref|, max |dvm| / max vm_ref) over the active-element nodes."""
    out = []
    for i, s in enumerate(steps):
        act = active_mask(meta, s)
        if mask_ref is not None:
            act = act & mask_ref[i]
        du = np.sqrt(((U[i][act] - Ur[i][act]) ** 2).sum(axis=1)).max()
        umax = np.sqrt((Ur[i][act] ** 2).sum(axis=1)).max()
        dv = np.abs(VM[i][act] - VMr[i][act]).max()
        vmax = VMr[i][act].max()
        out.append((float(du / max(umax, 1e-300)), float(dv / max(vmax, 1e-300))))
    return out


# ------------------------------------------------------------------------------------------------ fastsolve runner

TRACE_RE = {
    "PMG": re.compile(r"\[PMG\] n=(\d+) total=([\d.]+)ms \(pre1=([\d.]+) rest=([\d.]+) amg=([\d.]+) post1=([\d.]+)"),
    "KRY": re.compile(r"\[KRY\] M=([\d.]+)ms A=([\d.]+)ms orth=([\d.]+)ms"),
    "PRE": re.compile(r"\[PRE\] total=([\d.]+)ms \(bco=([\d.]+) asm=([\d.]+) amg_b=([\d.]+) amg_r=([\d.]+) upf=([\d.]+) lmax=([\d.]+)"),
    "PRE_INIT": re.compile(r"\[PRE\] init_coarse_pattern=([\d.]+)ms"),
}


def parse_trace(err):
    t = {}
    m = TRACE_RE["PMG"].search(err)
    if m:
        t["pmg"] = dict(n_apply=int(m[1]), total_ms=float(m[2]), pre1_ms_apply=float(m[3]), rest_ms_apply=float(m[4]),
                        amg_ms_apply=float(m[5]), post1_ms_apply=float(m[6]))
    m = TRACE_RE["KRY"].search(err)
    if m:
        t["kry"] = dict(M_ms=float(m[1]), A_ms=float(m[2]), orth_ms=float(m[3]))
    m = TRACE_RE["PRE"].search(err)
    if m:
        t["pre"] = dict(zip(["total_ms", "bco_ms", "asm_ms", "amg_b_ms", "amg_r_ms", "upf_ms", "lmax_ms"], map(float, m.groups())))
    inits = [float(v) for v in TRACE_RE["PRE_INIT"].findall(err)]
    t["init_coarse_pattern"] = dict(count=len(inits), total_ms=sum(inits))
    tags = {}
    for tag in re.findall(r"^\s*\[([A-Z0-9_]+)\]", err, re.M):
        tags[tag] = tags.get(tag, 0) + 1
    t["tag_counts"] = tags
    return t


PHASES = ["t_read", "t_model", "t_setup", "t_precond", "t_krylov", "t_residual", "t_tangent", "t_stress", "t_solve",
          "t_write", "t_total"]
COUNTS = ["precond_builds", "precond_refreshes", "precond_rebuilds", "newton_iters", "iters", "increments", "cutbacks"]


def run_fastsolve(tier_dir, meta, tol, threads, want_fields, trace, lock_on):
    tmp = tempfile.mkdtemp(prefix="am-bench-fs-")
    fields = None
    try:
        jp = os.path.join(tmp, "out.json")
        cmd = [EXE, os.path.join(tier_dir, "native.inp"), "--tol", f"{tol:g}", "--threads", str(threads), "--json", jp]
        if want_fields:
            cmd += ["--write-u", os.path.join(tmp, "u.bin"), "--write-vm", os.path.join(tmp, "vm.bin")]
        env = os.environ.copy()
        if trace:
            env["FS_NL_TRACE"] = "1"
        with BuildLock(LOCK, verbose=True, reason=f"bench_am fastsolve {meta['tier']} tol={tol:g}") if lock_on and meta["n_dof"] >= HEAVY_DOF else contextlib.nullcontext():
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=tier_dir, env=env)
            wall_ext = time.time() - t0
        if r.returncode != 0:
            return dict(status="FAIL", rc=r.returncode, stderr="\n".join(l for l in r.stderr.splitlines() if not l.startswith("[T]"))[-3000:], stdout=r.stdout[-2000:]), None
        j = json.load(open(jp))
        res = {k: j.get(k) for k in PHASES + COUNTS}
        res.update(status="OK", n_dof=j["n_dof"], n_nodes=j["n_nodes"], n_elems=j["n_elems"], n_steps=j["n_steps"],
                   peak_rss_mb=j["peak_rss_mb"], rel_res=j.get("rel_res"), wall_ext_s=wall_ext,
                   u_max_last=j["u_max"][-1] if j.get("u_max") else None, vm_peak=j.get("vm_peak"))
        res["t_wall"] = j["t_read"] + j["t_setup"] + j["t_solve"] + j["t_stress"]
        if trace:
            res["trace"] = parse_trace(r.stderr)
        if want_fields:
            ns, N = j["n_steps"], j["n_nodes"]
            keep = saved_steps(meta)
            # read-only maps: the comparisons copy only the steps they index (2 of 100 on tier2), not every step
            U = np.memmap(os.path.join(tmp, "u.bin"), dtype="<f8", mode="r", shape=(ns, N, 3))
            V = np.memmap(os.path.join(tmp, "vm.bin"), dtype="<f8", mode="r", shape=(ns, N))
            fields = dict(steps=list(range(ns)), keep=keep, U=U, VM=V, tmp=tmp)
        return res, fields
    finally:
        if fields is None:
            shutil.rmtree(tmp, ignore_errors=True)


def release_fields(fields):
    """Drop the u.bin / vm.bin maps of run_fastsolve and delete its temp directory. Returns None."""
    if fields is not None:
        tmp = fields.pop("tmp", None)
        fields.clear()
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    return None


# ------------------------------------------------------------------------------------------------ ccx runner

def read_frd(path, N):
    """ASCII .frd result blocks: list of (time, U (N,3) NaN where absent, S (N,6) NaN where absent)."""
    blocks, cur, name, t, U, S = [], None, None, 0.0, None, None
    with open(path) as f:
        for line in f:
            if line.startswith("  100CL"):
                t = float(line[12:24])
                continue
            if line.startswith(" -4"):
                nm = line[3:13].split()[0]
                name = nm if nm in ("DISP", "STRESS") else None
                if name == "DISP":
                    cur = [t, np.full((N, 3), np.nan), np.full((N, 6), np.nan)]
                    blocks.append(cur)
                elif name == "STRESS" and cur is None:
                    name = None
                continue
            if line.startswith(" -3"):
                name = None
                continue
            if name and line.startswith(" -1"):
                nid = int(line[3:13]) - 1
                if name == "DISP":
                    cur[1][nid] = (float(line[13:25]), float(line[25:37]), float(line[37:49]))
                else:
                    cur[2][nid] = tuple(float(line[13 + 12 * i:25 + 12 * i]) for i in range(6))
    return blocks


def ccx_paths(tier_dir):
    return (os.path.join(tier_dir, "ccx_ref.json"), os.path.join(tier_dir, "ccx_u.bin"), os.path.join(tier_dir, "ccx_vm.bin"))


def load_ccx(tier_dir, meta):
    pj, pu, pv = ccx_paths(tier_dir)
    if not os.path.exists(pj):
        return None
    c = json.load(open(pj))
    if c.get("spec_hash") != meta["spec_hash"]:
        return None
    k, N = len(c["steps"]), meta["n_nodes"]
    if k:
        c["U"] = np.fromfile(pu, dtype="<f8").reshape(k, N, 3)
        c["VM"] = np.fromfile(pv, dtype="<f8").reshape(k, N)
    return c


def run_ccx(tier_dir, meta, args):
    pj, pu, pv = ccx_paths(tier_dir)
    if not os.path.exists(CCX):
        return dict(status="NO_CCX", path=CCX, steps=[])
    tmp = tempfile.mkdtemp(prefix="am-bench-ccx-")
    try:
        shutil.copy(os.path.join(tier_dir, "ccx.inp"), os.path.join(tmp, "job.inp"))
        env = os.environ.copy()
        ccx_dir = os.path.dirname(CCX)
        root = os.path.abspath(os.path.join(ccx_dir, "..", ".."))
        env["PATH"] = os.pathsep.join([ccx_dir, os.path.join(root, "Library", "mingw-w64", "bin"),
                                       os.path.join(root, "Scripts"), root, env.get("PATH", "")])
        for v in ("OMP_NUM_THREADS", "CCX_NPROC_EQUATION_SOLVER", "CCX_NPROC_RESULTS", "MKL_NUM_THREADS"):
            env[v] = str(args.ccx_threads)
        status, peak, limit = "OK", 0.0, args.ccx_max_rss_gb * 1024.0
        with contextlib.nullcontext() if args.no_lock else BuildLock(LOCK, verbose=True, reason=f"bench_am ccx {meta['tier']}"):
            log = open(os.path.join(tmp, "ccx.log"), "w")
            t0 = time.time()
            proc = psutil.Popen([CCX, "-i", "job"], cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    procs = [proc] + proc.children(recursive=True)
                except psutil.Error:
                    procs = [proc]
                rss = 0
                for q in procs:
                    with contextlib.suppress(psutil.Error):
                        rss += q.memory_info().rss
                peak = max(peak, rss / 2 ** 20)
                el = time.time() - t0
                if peak > limit or el > args.ccx_timeout:
                    status = "OOM_GUARD" if peak > limit else "TIMEOUT"
                    for q in reversed(procs):
                        with contextlib.suppress(psutil.Error):
                            q.terminate()
                    _, alive = psutil.wait_procs(procs, timeout=10)
                    for q in alive:
                        with contextlib.suppress(psutil.Error):
                            q.kill()
                    break
                time.sleep(0.1)
            wall = time.time() - t0
            with contextlib.suppress(Exception):
                proc.wait(timeout=30)
            log.close()
        rc = proc.returncode
        out_txt = open(os.path.join(tmp, "ccx.log"), errors="replace").read()
        if status == "OK" and (rc != 0 or "*ERROR" in out_txt):
            status = "FAIL"
        frd = os.path.join(tmp, "job.frd")
        blocks = []
        if os.path.exists(frd):
            blocks = read_frd(frd, meta["n_nodes"])
        steps, Us, Vs, times = [], [], [], []
        for s in saved_steps(meta):
            if not blocks:
                break
            b = min(blocks, key=lambda x: abs(x[0] - (s + 1)))
            if abs(b[0] - (s + 1)) < 1e-6 and not np.all(np.isnan(b[1][:, 0])):
                steps.append(s)
                times.append(b[0])
                Us.append(b[1])
                Vs.append(vm_of(b[2]))
        np.array(Us, dtype="<f8").reshape(len(steps), meta["n_nodes"], 3).tofile(pu)
        np.array(Vs, dtype="<f8").reshape(len(steps), meta["n_nodes"]).tofile(pv)
        c = dict(status=status, rc=rc, wall_s=wall, peak_rss_mb=peak, threads=args.ccx_threads, timeout_s=args.ccx_timeout,
                 max_rss_gb=args.ccx_max_rss_gb, steps=steps, times=times, n_blocks=len(blocks), spec_hash=meta["spec_hash"],
                 log_tail=out_txt[-1500:] if status != "OK" else "")
        with open(pj, "w") as f:
            json.dump(c, f, indent=1)
        return load_ccx(tier_dir, meta)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def get_ccx(tier_dir, meta, args):
    c = load_ccx(tier_dir, meta)
    if c is not None and not args.rerun_ccx:
        bigger = (c["status"] == "TIMEOUT" and args.ccx_timeout > c.get("timeout_s", 0)) or \
                 (c["status"] == "OOM_GUARD" and args.ccx_max_rss_gb > c.get("max_rss_gb", 0))
        if not bigger:
            return c, True
    print(f"  [{meta['tier']}] running ccx ({args.ccx_threads} threads, timeout {args.ccx_timeout:g} s, "
          f"RSS guard {args.ccx_max_rss_gb:g} GB) ...", flush=True)
    return run_ccx(tier_dir, meta, args), False


# ------------------------------------------------------------------------------------------------ main

def compare_fields(meta, fields, ref_steps, Ur, VMr, mask=None):
    idx = [fields["steps"].index(s) for s in ref_steps]
    return field_errors(meta, ref_steps, fields["U"][idx], fields["VM"][idx], Ur, VMr, mask)


def summarize(errs, steps):
    if not errs:
        return None
    wu = max(range(len(errs)), key=lambda i: errs[i][0])
    wv = max(range(len(errs)), key=lambda i: errs[i][1])
    return dict(u_worst=errs[wu][0], u_worst_step=steps[wu] + 1, vm_worst=errs[wv][1], vm_worst_step=steps[wv] + 1,
                u_final=errs[-1][0], vm_final=errs[-1][1], n_steps_compared=len(errs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiers", default="tier1,tier2,tier3")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--tols", default=None, help="comma-separated tolerances (overrides --tol)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--ccx", dest="ccx", action="store_true")
    g.add_argument("--no-ccx", dest="ccx", action="store_false")
    ap.set_defaults(ccx=False)
    ap.add_argument("--rerun-ccx", action="store_true")
    ap.add_argument("--ccx-threads", type=int, default=4)
    ap.add_argument("--ccx-timeout", type=float, default=480.0)
    ap.add_argument("--ccx-max-rss-gb", type=float, default=9.0)
    ap.add_argument("--save-ref", action="store_true")
    ap.add_argument("--check-ref", action="store_true")
    ap.add_argument("--ref", default=REF_PATH)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args()

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    for t in tiers:
        if t not in TIERS:
            ap.error(f"unknown tier {t} (have {', '.join(TIERS)})")
    tols = [float(v) for v in args.tols.split(",")] if args.tols else [args.tol]
    if not os.path.exists(EXE):
        sys.exit(f"fastsolve not built: {EXE}")
    os.makedirs(CACHE_DIR, exist_ok=True)
    ref_dir = os.path.dirname(os.path.abspath(args.ref))
    ref = json.load(open(args.ref)) if os.path.exists(args.ref) else {}
    ref_tol = min(tols)
    report = dict(spec_version=SPEC_VERSION, threads=args.threads, tols=tols, tiers={}, runs={}, scores={},
                  exe=EXE, time=datetime.now().isoformat(timespec="seconds"))
    failed = False
    new_ref = dict(ref) if args.save_ref else None

    for tier in tiers:
        tdir, meta = ensure_tier(tier)
        report["tiers"][tier] = {k: meta[k] for k in ("name", "n_nodes", "n_elems", "n_dof", "n_steps", "n_layers", "spec_hash")}
        ccx = None
        if args.ccx:
            ccx, cached = get_ccx(tdir, meta, args)
            report["tiers"][tier]["ccx"] = {k: ccx.get(k) for k in ("status", "wall_s", "peak_rss_mb", "threads", "steps")}
            report["tiers"][tier]["ccx"]["cached"] = cached
            print(f"  [{tier}] ccx {ccx['status']}{' (cached)' if cached else ''}: wall {ccx.get('wall_s', 0):.1f} s, "
                  f"peak RSS {ccx.get('peak_rss_mb', 0):.0f} MB, {len(ccx['steps'])} steps parsed", flush=True)
        else:
            ccx = load_ccx(tdir, meta)
        rref = ref.get(tier) if ref.get(tier, {}).get("spec_hash") == meta["spec_hash"] else None
        if args.check_ref and rref is None:
            print(f"  [{tier}] --check-ref: {args.ref} has no reference with spec_hash {meta['spec_hash']}", flush=True)
        for tol in tols:
            have_ccx = ccx is not None and len(ccx.get("steps", [])) > 0
            want = args.save_ref or args.check_ref or rref is not None or (args.ccx and have_ccx)
            res, fields = run_fastsolve(tdir, meta, tol, args.threads, want, args.trace, not args.no_lock)
            report["runs"].setdefault(f"{tol:g}", {})[tier] = res
            if res["status"] != "OK":
                print(f"  [{tier}] tol={tol:g} fastsolve FAILED rc={res['rc']}\n{res['stderr']}", flush=True)
                failed = True
                continue
            ug, vg = gates(tol)
            if fields is not None and have_ccx:
                errs = compare_fields(meta, fields, ccx["steps"], ccx["U"], ccx["VM"], ~np.isnan(ccx["U"][..., 0]))
                sm = summarize(errs, ccx["steps"])
                # the ccx node sets must be the active-element nodes
                mism = sum(int((active_mask(meta, s) != ~np.isnan(ccx["U"][i, :, 0])).sum()) for i, s in enumerate(ccx["steps"]))
                sm.update(node_set_mismatch=mism, speedup=(ccx["wall_s"] / res["t_wall"]) if ccx["status"] == "OK" else None,
                          ccx_status=ccx["status"], gate_u=ug, gate_vm=vg, pass_=bool(sm["u_worst"] <= ug and sm["vm_worst"] <= vg and mism == 0))
                res["vs_ccx"] = sm
                if args.check_ref and not sm["pass_"]:
                    failed = True
            if fields is not None and rref is not None:
                rs = rref["steps"]
                Ur = np.fromfile(os.path.join(ref_dir, rref["u_file"]), dtype="<f8").reshape(len(rs), meta["n_nodes"], 3)
                Vr = np.fromfile(os.path.join(ref_dir, rref["vm_file"]), dtype="<f8").reshape(len(rs), meta["n_nodes"])
                sm = summarize(compare_fields(meta, fields, rs, Ur, Vr), rs)
                sm.update(ref_tol=rref["tol"], gate_u=ug, gate_vm=vg, pass_=bool(sm["u_worst"] <= ug and sm["vm_worst"] <= vg))
                res["vs_ref"] = sm
                if args.check_ref and not sm["pass_"]:
                    failed = True
            if args.check_ref and "vs_ref" not in res and "vs_ccx" not in res:
                failed = True  # nothing was compared
            if args.save_ref and tol == ref_tol and fields is not None:
                keep = fields["keep"]
                uf, vf = f"ref_{tier}_u.bin", f"ref_{tier}_vm.bin"
                fields["U"][keep].astype("<f8").tofile(os.path.join(ref_dir, uf))
                fields["VM"][keep].astype("<f8").tofile(os.path.join(ref_dir, vf))
                new_ref[tier] = dict(spec_hash=meta["spec_hash"], tol=tol, steps=keep, u_file=uf, vm_file=vf,
                                     metrics={k: v for k, v in res.items() if k not in ("trace", "vs_ccx", "vs_ref")})
            fields = release_fields(fields)
            line = (f"  [{tier}] tol={tol:g} dof={res['n_dof']} t_wall={res['t_wall'] * 1e3:.0f} ms "
                    f"(read {res['t_read'] * 1e3:.0f}, model {res['t_model'] * 1e3:.0f}, pre {res['t_precond'] * 1e3:.0f}, "
                    f"kry {res['t_krylov'] * 1e3:.0f}, res {res['t_residual'] * 1e3:.0f}, tan {res['t_tangent'] * 1e3:.0f}, "
                    f"stress {res['t_stress'] * 1e3:.0f}) rss {res['peak_rss_mb']:.0f} MB "
                    f"pb/pr/prb {res['precond_builds']}/{res['precond_refreshes']}/{res['precond_rebuilds']} "
                    f"newton {res['newton_iters']} iters {res['iters']}")
            for key in ("vs_ccx", "vs_ref"):
                if key in res:
                    e = res[key]
                    line += (f"\n      {key}: u worst {e['u_worst']:.2e} (s{e['u_worst_step']}) final {e['u_final']:.2e}; "
                             f"vm worst {e['vm_worst']:.2e} (s{e['vm_worst_step']}) final {e['vm_final']:.2e} "
                             f"[{'PASS' if e['pass_'] else 'FAIL'}]")
                    if key == "vs_ccx" and e.get("speedup"):
                        line += f" speedup {e['speedup']:.1f}x"
            print(line, flush=True)

    for tol in tols:
        rs = report["runs"].get(f"{tol:g}", {})
        walls = [r["t_wall"] * 1e3 for r in rs.values() if r.get("status") == "OK"]
        if walls and len(walls) == len(rs):
            sc = math.exp(sum(math.log(max(w, 1e-3)) for w in walls) / len(walls))
            report["scores"][f"{tol:g}"] = sc
            print(f"AM_SCORE[tol={tol:g}, {','.join(rs)}, {args.threads} threads] (geomean t_wall): {sc:.1f} ms", flush=True)
    if args.save_ref:
        with open(args.ref, "w") as f:
            json.dump(new_ref, f, indent=1)
        print(f"Saved reference to {args.ref}")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=1)
        print(f"Wrote {args.out_json}")
    if failed:
        print("FAILED (fastsolve error or accuracy gate)")
        sys.exit(2)


if __name__ == "__main__":
    main()
