"""Ultra-fast in-memory post-mesh pipeline: checks, regions, loads, couplings, deck, pack.

Eliminates exec(engine.py), disk I/O, Python loops in Conn/loads, and redundant work on warm
same_conn steps. Uses fastmesh.fast.kernels (C++17 parallel DLL with pure-NumPy fallbacks).

Public API:
- build_post_state(setup: dict) -> dict
- post_mesh(post_state, X, conn_gmsh, fn, fid_keys, fid_vals, job,
            same_conn=False, prev_cache=None, inv_qual=None,
            repeatable=True, note="", cold_stages=None, mates=None) -> tuple[dict, dict]
- stack_bodies([(name, mesh)]) -> the `mates` of post_mesh: the other bodies of an assembly
"""
import ast
import copy
import math
import os
import time
import numpy as np

from . import kernels

AX = {"x": 0, "y": 1, "z": 2}
OPP_ARR = kernels.OPP_ARR
MID = kernels.MID
BS = 1e-3
PRE = "preload"

_SAFE_BIN = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
    ast.Mod: lambda a, b: a % b,
}
_MATH_NS = {k: v for k, v in vars(math).items() if not k.startswith("_")}


def _safe_eval(src: str, ns: dict) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in ns and isinstance(ns[n.id], (int, float)):
            return float(ns[n.id])
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BIN:
            return _SAFE_BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            return +ev(n.operand) if isinstance(n.op, ast.UAdd) else -ev(n.operand)
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in ns
            and callable(ns[n.func.id])
            and not n.keywords
            and not any(isinstance(a, ast.Starred) for a in n.args)
        ):
            return float(ns[n.func.id](*[ev(a) for a in n.args]))
        raise ValueError(f"{type(n).__name__} is not allowed in setup expression")

    return ev(ast.parse(src.strip(), mode="eval"))


def _has_exprs(obj) -> bool:
    if isinstance(obj, str):
        return obj.startswith("=")
    if isinstance(obj, list):
        return any(_has_exprs(v) for v in obj)
    if isinstance(obj, dict):
        return any(_has_exprs(v) for v in obj.values())
    return False


def _eval_exprs(obj, ns: dict):
    if isinstance(obj, str) and obj.startswith("="):
        return _safe_eval(obj[1:], ns)
    if isinstance(obj, list):
        return [_eval_exprs(v, ns) for v in obj]
    if isinstance(obj, dict):
        return {k: _eval_exprs(v, ns) for k, v in obj.items()}
    return obj


def _ranges(d):
    out = []
    for x in sorted(set(d)):
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def _cadf(regions: dict, spec, body=None, depth=0):
    if isinstance(spec, str):
        return _cadf(regions, regions[spec], body, depth + 1) if spec in regions and depth < 20 else None
    if not isinstance(spec, dict) or "faces" not in spec or (spec.get("body", body) or "PART") != "PART":
        return None
    return np.array(sorted({int(x) for x in spec["faces"]}), dtype=np.int64)


def _compile_setup(su: dict) -> dict:
    an = su.get("analysis", "static")
    if an not in ("static", "modal", "buckle"):
        raise ValueError(f"no deck for a {an} analysis (static, modal and buckle only)")
    if su.get("shell"):
        raise ValueError("no shell meshes (solid elements only)")
    bcs = su.get("bcs", [])
    plain_bcs = [(i, b) for i, b in enumerate(bcs) if "coupling" not in b]
    coupling_bcs = [(i, b) for i, b in enumerate(bcs) if "coupling" in b]
    cn = su.get("connections", [])
    stp = su.get("steps") or [{"name": "static", "loads": su.get("loads", [])}]
    if an == "modal":
        stp = [{"name": "modal", "loads": []}]
    bolted = an == "static" and any(c["type"] == "bolt" for c in cn)
    if bolted:
        stp = [{"name": PRE, "loads": []}] + stp
    has_remote = any(l["type"] == "remote" for st in stp for l in st["loads"])
    has_cx = bool(cn or coupling_bcs or has_remote)

    parts = su.get("mating_parts") or []
    mats = {"PART": su["material"], **{mp["name"]: mp["material"] for mp in parts}}
    matname = {b: "MAT" if b == "PART" else "MAT_" + b for b in mats}
    inertia = an == "modal" or any(l["type"] == "centrifugal" for st in stp for l in st["loads"])
    header = ["*INCLUDE, INPUT=mesh.inp"]
    for b, mat in mats.items():
        header += [f"*MATERIAL, NAME={matname[b]}", "*ELASTIC", f"{mat['E_MPa']:.8g}, {mat['nu']:.8g}"]
        if inertia and mat.get("density_t_mm3"):
            header += ["*DENSITY", f"{mat['density_t_mm3']:.8g}"]
    header += [f"*SOLID SECTION, ELSET={'EALL' if len(mats) == 1 else b}, MATERIAL={matname[b]}" for b in mats]

    regions = su.get("regions") or {}
    load_cadf = []
    for st in stp:
        st_cf = []
        for l in st["loads"]:
            st_cf.append(_cadf(regions, l["region"]) if "region" in l else None)
        load_cadf.append(st_cf)

    probes = [
        (n_, p_["region"])
        for n_, p_ in (su.get("probes") or {}).items()
        if "region" in p_ and p_.get("field") not in ("F", "BF")
    ]
    keep_regs = (su.get("topology") or {}).get("keep", [])
    return {
        "su": su,
        "an": an,
        "regions": regions,
        "plain_bcs": plain_bcs,
        "coupling_bcs": coupling_bcs,
        "cn": cn,
        "stp": stp,
        "bolted": bolted,
        "has_cx": has_cx,
        "header": header,
        "E": {b: m["E_MPa"] for b, m in mats.items()},
        "scale": {"PART": 1.0, **{mp["name"]: mp.get("mesh_scale", 1.0) for mp in parts}},
        "load_cadf": load_cadf,
        "probes": probes,
        "keep_regs": keep_regs,
        "modes": su.get("modes"),
        "buckle": su.get("buckle"),
    }


def build_post_state(setup: dict) -> dict:
    """Pre-parse static setup metadata once per chain (outside timed mesh() calls)."""
    raw = copy.deepcopy(setup)
    has_exprs = any(_has_exprs(raw.get(k)) for k in ("regions", "loads", "bcs", "steps", "connections", "topology"))
    compiled = None if has_exprs else _compile_setup(raw)
    return {
        "raw_setup": raw,
        "has_exprs": has_exprs,
        "compiled": compiled,
    }


# ---------------------------------------------------------------------------
# Vectorized Conn (distributing/kinematic couplings, remote loads, bolts, pins)
# ---------------------------------------------------------------------------
_f6 = lambda x: f"{x:.8e}"
_EQ_SCR = np.zeros(0, dtype=np.float64)
_EQ_POS = np.empty(0, dtype=np.int32)  # positions within one equation: int32 halves this 3n buffer
_CONN_BLK = np.zeros((0, 3), dtype=bool)
_CONN_DEP = np.zeros((0, 3), dtype=bool)
_CONN_NEAR = np.zeros(0, dtype=bool)


def _get_eq_scr(n3: int) -> np.ndarray:
    global _EQ_SCR
    if len(_EQ_SCR) < n3:
        _EQ_SCR = np.zeros(n3, dtype=np.float64)
    return _EQ_SCR


def _get_eq_pos(n3: int) -> np.ndarray:
    global _EQ_POS
    if len(_EQ_POS) < n3:
        _EQ_POS = np.empty(n3, dtype=np.int32)
    return _EQ_POS


def _get_conn_bufs(n: int):
    global _CONN_BLK, _CONN_DEP, _CONN_NEAR
    if len(_CONN_BLK) < n:
        _CONN_BLK = np.zeros((n, 3), dtype=bool)
        _CONN_DEP = np.zeros((n, 3), dtype=bool)
        _CONN_NEAR = np.zeros(n, dtype=bool)
    return _CONN_BLK[:n], _CONN_DEP[:n], _CONN_NEAR[:n]


class _FastConn:
    """Vectorized drop-in equivalent of app/connections.py Conn using 0-based arrays."""

    def __init__(self, X, conn_gmsh, bf_el, bf_k, bf_c3, bf_m3, ecnt=None, wc=None, reg=None):
        self.X = X
        self.t_pick = 0.0; self.t_fmt = 0.0
        self.wc = wc  # kept connectivity: {id(mask): (mask, faces, mids per face, node ids, inverse)} of named regions
        self.reg = reg
        self.conn_gmsh = conn_gmsh
        self.n_mesh = len(X)
        self.bel = bf_el
        self.bk = bf_k
        self.bc3 = bf_c3
        self.bm3 = bf_m3
        self.nid = self.n_mesh + 1  # 1-based next extra node id
        self.extra = []  # [(nid_1b, xyz)]
        self.blocks = []  # pre-formatted deck chunks (lines or multi-line *EQUATION blocks)
        self.sel = []
        self.sets = {}  # {NAME: int64 0-based ndarray}
        self.bc = []
        self.fixed = []
        self.pre = []
        self.rem = {}
        self.items = []
        self.ties = []  # (name, tied nodes)
        self.eid = len(conn_gmsh)

        self.blocked, self.dep, self.near = _get_conn_bufs(self.n_mesh)
        self._blk_t = []
        self._dep_t = []
        self._near_t = []
        self._near_dirty = False
        self._eqs = []  # reduced coupling equations so far (Python fallback)
        self._pos = None
        self._scr = None
        if kernels.NATIVE_AVAILABLE:
            kernels.eq_reset(self.n_mesh)
        self.ecnt = ecnt  # (n_mesh,) int64 or None (lazy bincount)

    def cleanup(self):
        for m in self._blk_t:
            self.blocked[m] = False
        self._blk_t.clear()
        for r, c in self._dep_t:
            self.dep[r, c] = False
        self._dep_t.clear()
        if self._near_dirty:
            self.near[:] = False
            self._near_dirty = False
        else:
            for nc in self._near_t:
                self.near[nc] = False
        self._near_t.clear()

    def new(self, xyz) -> int:
        nid = self.nid
        self.extra.append((nid, np.asarray(xyz, dtype=np.float64)))
        self.nid = nid + 1
        return nid

    def block(self, m, dofs=(1, 2, 3)):
        cols = [d - 1 for d in dofs if 1 <= d <= 3]
        if cols:
            if len(cols) == 3:
                self.blocked[m] = True
            else:
                self.blocked[np.ix_(m, cols)] = True
            self._blk_t.append(m)

    def area(self, s):
        p = self.X[self.bc3[s]]
        return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)

    def weights(self, m):
        """Vectorized equivalent of connections.Conn.weights(m); returns (ids_0b, wt, centroid)."""
        ent = self.wc.get(id(m)) if self.wc is not None else None
        if ent is not None and ent[0] is m:  # same region mask as on the last step: only the areas are new
            _, s, cnt_s, ids, inv = ent
            if s is not None:
                if kernels.NATIVE_AVAILABLE:
                    wt, c = kernels.conn_weights_cached(self.X, self.bc3, s, cnt_s, inv, ids)
                    return ids, wt, c
                wt = np.bincount(inv, weights=np.repeat(self.area(s) * (1.0 / 3.0), cnt_s))
                wt /= wt.sum()
                return ids, wt, (wt[:, None] * self.X[ids]).sum(axis=0)
            wt = np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
            return ids, wt, (wt[:, None] * self.X[ids]).sum(axis=0)
        keep = self.wc is not None and self.reg is not None and any(v is m for v in self.reg.values())
        im = m[self.bm3]
        cnt = im.sum(axis=1)
        s = np.flatnonzero(cnt >= 2)
        if len(s):
            A = self.area(s)
            im_s = im[s]
            ms_sel = self.bm3[s][im_s]
            wt_sel = np.repeat(A * (1.0 / 3.0), cnt[s])
            ids, inv = np.unique(ms_sel, return_inverse=True)
            if len(ids) >= 3:
                if keep:
                    self.wc[id(m)] = (
                        m,
                        np.ascontiguousarray(s, dtype=np.int64),
                        np.ascontiguousarray(cnt[s], dtype=np.int64),
                        np.ascontiguousarray(ids, dtype=np.int64),
                        np.ascontiguousarray(inv, dtype=np.int64),
                    )
                wt = np.bincount(inv, weights=wt_sel)
                wt /= wt.sum()
                return ids, wt, (wt[:, None] * self.X[ids]).sum(axis=0)
        ids = np.ascontiguousarray(np.flatnonzero(m), dtype=np.int64)
        if keep:
            self.wc[id(m)] = (m, None, None, ids, None)
        wt = np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
        return ids, wt, (wt[:, None] * self.X[ids]).sum(axis=0)

    def _rot_tensor(self, ids, wt):
        """Compute centroid c, C (K,3,3) = (Iv @ S) * wt without building S, and threshold thr (K,)."""
        if kernels.NATIVE_AVAILABLE:
            return kernels.conn_rot_tensor(self.X, np.ascontiguousarray(ids, dtype=np.int64), np.ascontiguousarray(wt, dtype=np.float64))
        Xi = self.X[ids]
        c = (wt[:, None] * Xi).sum(axis=0)
        r = Xi - c
        rx, ry, rz = r[:, 0], r[:, 1], r[:, 2]
        r2_sum = float((wt * (rx * rx + ry * ry + rz * rz)).sum())
        I = r2_sum * np.eye(3, dtype=np.float64) - (r.T * wt) @ r
        Iv = np.linalg.pinv(I, rcond=1e-9)
        K = len(ids)
        C = np.empty((K, 3, 3), dtype=np.float64)
        for a in (0, 1, 2):
            vx, vy, vz = float(Iv[a, 0]), float(Iv[a, 1]), float(Iv[a, 2])
            C[:, a, 0] = wt * (vy * rz - vz * ry)
            C[:, a, 1] = wt * (vz * rx - vx * rz)
            C[:, a, 2] = wt * (vx * ry - vy * rx)
        thr = 1e-12 * np.maximum(np.abs(C).max(axis=(1, 2)), 1e-300)
        return c, C, thr

    def _terms_from_cache(self, ids, wt, at, dof, c, C, thr):
        """Return (nodes_1b (M,), dofs_1b (M,) int32, coefs (M,) float64) for one dof 1..6."""
        at = np.asarray(at, dtype=np.float64)
        off = np.abs(at - c)  # a last digit of offset between the point and the centroid is none: it would write every node of the region into the equation twice more
        at = np.where(off <= 1e-12 * (np.abs(c).max() + np.abs(self.X[ids[0]] - c).max()), c, at)
        if kernels.NATIVE_AVAILABLE:
            return kernels.conn_emit_terms(np.ascontiguousarray(ids, dtype=np.int64), np.ascontiguousarray(wt, dtype=np.float64), at, c, C, thr, dof)
        if dof >= 4:
            a = dof - 4
            keep = np.abs(C[:, a, :]) > thr[:, None]
            ii, jj = np.nonzero(keep)
            return ids[ii] + 1, (jj + 1).astype(np.int32), np.ascontiguousarray(C[ii, a, jj], dtype=np.float64)
        d = at - c
        K = len(ids)
        val = np.zeros((K, 3), dtype=np.float64)
        present = np.zeros((K, 3), dtype=bool)
        val[:, dof - 1] = wt
        present[:, dof - 1] = True
        for k, s in ((dof % 3, d[(dof + 1) % 3]), ((dof + 1) % 3, -d[dof % 3])):
            if s != 0.0:
                mk = np.abs(C[:, k, :]) > thr[:, None]
                val[mk] += s * C[:, k, :][mk]
                present |= mk
        # Emit primary dof column first, then secondary columns (matches connections.py dict insertion order)
        cols = [dof - 1] + [j for j in range(3) if j != dof - 1]
        ns_parts, ds_parts, cs_parts = [], [], []
        for j in cols:
            ii = np.flatnonzero(present[:, j])
            if len(ii):
                ns_parts.append(ids[ii] + 1)
                ds_parts.append(np.full(len(ii), j + 1, dtype=np.int32))
                cs_parts.append(val[ii, j])
        if len(ns_parts) == 1:
            return ns_parts[0], ds_parts[0], np.ascontiguousarray(cs_parts[0], dtype=np.float64)
        return np.concatenate(ns_parts), np.concatenate(ds_parts), np.concatenate(cs_parts)

    def _mark_near(self, tn_):
        """Mark the nodes of the elements at node tn_ as near a dependent node."""
        nc_ = self.wc.get(("near", tn_)) if self.wc is not None else None
        if nc_ is None:
            nc_ = kernels.touching_nodes_list(self.conn_gmsh, tn_, self.near) if kernels.NATIVE_AVAILABLE else None
            if nc_ is None and self.wc is None:
                kernels.mark_touching_nodes(self.conn_gmsh, tn_, self.near)
                self._near_dirty = True
                return
            if nc_ is None:
                tmp_ = np.zeros(self.n_mesh, dtype=bool)
                kernels.mark_touching_nodes(self.conn_gmsh, tn_, tmp_)
                nc_ = np.flatnonzero(tmp_)
            if self.wc is not None:
                self.wc[("near", tn_)] = nc_
        self.near[nc_] = True
        self._near_t.append(nc_)

    @staticmethod
    def _no_dof(label):
        raise ValueError(
            f"no free dependent dof for coupling equation{f' ({label})' if label else ''} "
            "(every node already has an SPC or tie/other constraint)"
        )

    def equation(self, nodes_1b, dofs_1b, coefs, ref=None, label=""):
        if ref:
            rn0 = int(ref[0][0]) - 1
            rd0 = int(ref[0][1]) - 1
            if 0 <= rn0 < self.n_mesh and 0 <= rd0 < 3:
                self.dep[rn0, rd0] = True
                self._dep_t.append((rn0, rd0))
            self.blocks.append(kernels.format_equation_terms(nodes_1b, dofs_1b, coefs, first_idx=-1, ref=ref))
            return

        _t0 = time.perf_counter()
        if kernels.NATIVE_AVAILABLE and (not _POST_PAR_FMT or len(nodes_1b) < 1500):
            if len(nodes_1b) >= 300 and self.ecnt is None:
                self.ecnt = kernels.bincount_conn(self.conn_gmsh, self.n_mesh)
            ok, blk, tn_, td_ = kernels.eq_step_fmt(
                nodes_1b, dofs_1b, coefs, self.n_mesh,
                self.blocked.view(np.uint8), self.dep.view(np.uint8), self.near.view(np.uint8),
                self.ecnt if len(nodes_1b) >= 300 else None,
            )
            if not ok:
                self._no_dof(label)
            self._dep_t.append((tn_, td_))
            if len(nodes_1b) >= 300:
                self._mark_near(tn_)
            self.blocks.append(blk)
            self.t_pick += time.perf_counter() - _t0
            return
        if kernels.NATIVE_AVAILABLE:
            if len(nodes_1b) >= 300 and self.ecnt is None:
                self.ecnt = kernels.bincount_conn(self.conn_gmsh, self.n_mesh)
            ok, nodes_1b, dofs_1b, coefs, pick_idx = kernels.eq_step(
                nodes_1b, dofs_1b, coefs, self.n_mesh,
                self.blocked.view(np.uint8), self.dep.view(np.uint8), self.near.view(np.uint8),
                self.ecnt if len(nodes_1b) >= 300 else None,
            )
            if not ok:
                self._no_dof(label)
            tn_ = int(nodes_1b[pick_idx]) - 1
            td_ = int(dofs_1b[pick_idx]) - 1
            self._dep_t.append((tn_, td_))
            if len(nodes_1b) >= 300:
                self._mark_near(tn_)
            _t1 = time.perf_counter(); self.t_pick += _t1 - _t0
            if _POST_PAR_FMT and len(nodes_1b) >= 1500:
                self.blocks.append(_post_pool().submit(kernels.format_equation_terms, nodes_1b, dofs_1b, coefs, pick_idx, None))
            else:
                self.blocks.append(kernels.format_equation_terms(nodes_1b, dofs_1b, coefs, first_idx=pick_idx, ref=None))
            self.t_fmt += time.perf_counter() - _t1
            return

        # terms under 1e-9 of the largest are numerical zeros: drop them
        nodes_1b = np.asarray(nodes_1b); dofs_1b = np.asarray(dofs_1b); coefs = np.asarray(coefs, dtype=np.float64)
        if len(coefs):
            keep = np.abs(coefs) >= 1e-9 * float(np.abs(coefs).max())
            if not keep.all():
                nodes_1b, dofs_1b, coefs = nodes_1b[keep], dofs_1b[keep], np.ascontiguousarray(coefs[keep])
        n0 = nodes_1b - 1
        d0 = dofs_1b - 1
        key = n0 * 3 + d0
        if self._scr is None:
            self._scr = _get_eq_scr(self.n_mesh * 3)
        scr = self._scr
        scr[key] = coefs
        touched = [key]
        for dk, ek, ec in self._eqs:
            f = scr[dk]
            if f != 0.0:
                scr[ek] -= f * ec
                scr[dk] = 0.0
                touched.append(ek)
        red = np.abs(scr[key])
        ok_mask = (~self.blocked[n0, d0]) & (~self.dep[n0, d0])
        ok_idx = np.flatnonzero(ok_mask)
        if not len(ok_idx):
            scr[np.concatenate(touched)] = 0.0
            self._no_dof(label)
        abs_ok = np.abs(coefs[ok_idx])
        red_ok = red[ok_idx]
        sound = red_ok >= np.maximum(1e-3 * abs_ok, 1e-6 * float(red_ok.max()))
        if not sound.any():
            sound = red_ok >= red_ok.max()
        best_rel = int(np.argmax(np.where(sound, abs_ok, -1.0)))
        pick_idx = int(ok_idx[best_rel])
        max_abs = float(abs_ok[best_rel])
        if len(nodes_1b) >= 300:
            if self.ecnt is None:
                self.ecnt = kernels.bincount_conn(self.conn_gmsh, self.n_mesh)
            far_rel = np.flatnonzero(sound & (abs_ok >= 0.9 * max_abs) & (~self.near[n0[ok_idx]]))
            if len(far_rel):
                far_idx = ok_idx[far_rel]
                ec = self.ecnt[n0[far_idx]]
                min_ec = ec.min()
                tied = far_idx[ec == min_ec]
                pick_idx = int(tied[np.argmax(np.abs(coefs[tied]))])
            tn_ = int(n0[pick_idx])
            self._mark_near(tn_)
        self.dep[n0[pick_idx], d0[pick_idx]] = True
        self._dep_t.append((int(n0[pick_idx]), int(d0[pick_idx])))
        if len(touched) > 1:
            tk = np.concatenate(touched)
            if self._pos is None:
                self._pos = _get_eq_pos(self.n_mesh * 3)
            ar = np.arange(len(tk), dtype=np.int32)
            self._pos[tk] = ar
            tk = tk[self._pos[tk] == ar]
        else:
            tk = key
        tv = scr[tk]
        piv_key = int(key[pick_idx]); piv = float(scr[piv_key])
        scr[tk] = 0.0
        nz = (tv != 0.0) & (tk != piv_key)
        self._eqs.append((piv_key, tk[nz], tv[nz] / piv))
        _t1 = time.perf_counter(); self.t_pick += _t1 - _t0
        if _POST_PAR_FMT and len(nodes_1b) >= 1500:
            self.blocks.append(_post_pool().submit(kernels.format_equation_terms, nodes_1b, dofs_1b, coefs, pick_idx, None))
        else:
            self.blocks.append(kernels.format_equation_terms(nodes_1b, dofs_1b, coefs, first_idx=pick_idx, ref=None))
        self.t_fmt += time.perf_counter() - _t1

    def faces(self, m):
        """Boundary faces with all 3 corners in the node mask."""
        return np.flatnonzero(m[self.bc3].all(axis=1))

    def surface(self, name, s):
        el, k = self.bel[s] + 1, self.bk[s] + 1
        self.blocks.append(f"*SURFACE, NAME={name}, TYPE=ELEMENT\n" + "\n".join(f"{e}, S{f}" for e, f in zip(el.tolist(), k.tolist())))

    def fnorm(self, s):
        """Unit outward normals of the boundary faces s."""
        p = self.X[self.bc3[s]]
        opp = self.X[self.conn_gmsh[self.bel[s], OPP_ARR[self.bk[s]]]]
        v = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        v = np.where((((opp - p[:, 0]) * v).sum(axis=1) > 0)[:, None], -v, v)
        return v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None]

    def sides(self, name, ma, mb):
        """(slave mask, its faces, master mask, its faces): the slave side is the one with the smaller faces."""
        fa, fb = self.faces(ma), self.faces(mb)
        for side, f in (("a", fa), ("b", fb)):
            if not len(f):
                raise ValueError(f"connection {name!r}: region {side} has no boundary element faces")
        return (ma, fa, mb, fb) if self.area(fa).mean() <= self.area(fb).mean() * (1 + 1e-9) else (mb, fb, ma, fa)  # equal areas: side a, whatever the last digit says

    def ring(self, fm, cos=0.866):
        """fm and the boundary faces that share a node with it and face within 30 degrees of its normal there."""
        n = len(self.X)
        nm = self.fnorm(np.arange(len(self.bc3)))
        rows = self.bc3[fm].ravel()
        acc = np.stack([np.bincount(rows, weights=np.repeat(nm[fm, j], 3), minlength=n) for j in range(3)], axis=1)
        hit = np.zeros(n, dtype=bool)
        hit[rows] = True
        near = np.flatnonzero(hit[self.bc3].any(axis=1))
        c = self.bc3[near]
        u = acc[c] / np.maximum(np.linalg.norm(acc[c], axis=2), 1e-300)[:, :, None]
        ok = near[(hit[c] & ((u * nm[near][:, None]).sum(axis=2) > cos)).any(axis=1)]
        return np.union1d(ok, fm)

    def cover(self, ids, fm, k=12):
        """Per node of ids: (distance to the faces fm, whether it projects inside one of them, distance to their nearest edge).
        Each quadratic face counts as the 4 flat triangles on its corner and middle nodes."""
        c, m = self.X[self.bc3[fm]], self.X[self.bm3[fm]]
        A, B, C, AB, BC, AC = c[:, 0], c[:, 1], c[:, 2], m[:, 0], m[:, 1], m[:, 2]
        T = np.concatenate([np.stack(t, axis=1) for t in ((A, AB, AC), (AB, B, BC), (AC, BC, C), (AB, BC, AC))])
        v0 = T[:, 0]
        e1, e2 = T[:, 1] - v0, T[:, 2] - v0
        n = np.cross(e1, e2)
        nn = np.linalg.norm(n, axis=1)
        good = nn > 1e-12
        n = n / np.where(good, nn, 1.0)[:, None]
        d11, d12, d22 = (e1 * e1).sum(axis=1), (e1 * e2).sum(axis=1), (e2 * e2).sum(axis=1)
        den = np.where(good, d11 * d22 - d12 ** 2, 1.0)

        def calc(p, near):
            w = p[:, None] - v0[near]
            a1, a2 = (w * e1[near]).sum(axis=2), (w * e2[near]).sum(axis=2)
            u, v = (d22[near] * a1 - d12[near] * a2) / den[near], (d11[near] * a2 - d12[near] * a1) / den[near]
            ins = good[near] & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            de = np.full(len(p), np.inf)
            for i, j in ((0, 1), (1, 2), (2, 0)):
                a, ab = T[near, i], T[near, j] - T[near, i]
                t = (((p[:, None] - a) * ab).sum(axis=2) / np.maximum((ab * ab).sum(axis=2), 1e-300)).clip(0, 1)
                de = np.minimum(de, np.linalg.norm(p[:, None] - a - t[..., None] * ab, axis=2).min(axis=1))
            return np.where(ins, np.abs((w * n[near]).sum(axis=2)), np.inf).min(axis=1).clip(max=de), ins.any(axis=1), de

        from scipy.spatial import cKDTree  # its import costs 0.4 s that a part without connections never needs
        P = self.X[ids]
        d, ins, de = np.zeros(len(P)), np.zeros(len(P), dtype=bool), np.zeros(len(P))
        cen = T.mean(axis=1)
        near = cKDTree(cen).query(P, k=min(k, len(cen)), workers=-1)[1].reshape(len(P), -1)
        for i in range(0, len(P), 4096):
            q = slice(i, i + 4096)
            d[q], ins[q], de[q] = calc(P[q], near[q])
        out = np.flatnonzero(~ins)  # a node only counts as outside when it is outside every face, not only the nearest ones
        step = max(1, 100000 // len(T))
        for i in range(0, len(out), step):
            q = out[i:i + step]
            d[q], ins[q], de[q] = calc(P[q], np.broadcast_to(np.arange(len(T)), (len(q), len(T))))
        return d, ins, de

    def tie(self, name, ma, mb, tol):
        """Bonded: the nodes of the slave faces follow the master faces. A slave node past the master's rim stays free."""
        _, fs, _, fm0 = self.sides(name, ma, mb)
        ids = np.unique(np.concatenate([self.bc3[fs].ravel(), self.bm3[fs].ravel()]))
        fm = self.ring(fm0)  # one ring of faces more, so that the master does not stop at the slave's rim
        d, ins, de = self.cover(ids, fm)
        if not ins.all():
            fm = self.ring(fm)
            d, ins, de = self.cover(ids, fm)
        cap = 0.05 * math.sqrt(2 * float(self.area(fm0).mean()) / 0.866)  # 5 % of the element size: the faces of a curved interface sag that far off each other
        ok = ins & (d <= cap)
        need = float(d[ok].max()) if ok.any() else 0.0
        if need > tol:
            tol = min(cap, 1.5 * need)
        out = ~ins & (de > tol)
        keep = ids[~out]
        if not len(keep):
            raise ValueError(f"connection {name!r}: no node of one region lies on the faces of the other; the regions do not touch")
        for other, nodes in self.ties:  # the solver stops without naming the connection when a node is tied twice
            twice = int(np.isin(keep, nodes).sum())
            if twice:
                raise ValueError(f"connection {name!r}: {twice} tied node(s) are also tied by {other!r}; make the two regions disjoint")
        self.ties.append((name, keep))
        self.surface(f"{name}_M", fm)
        if out.any():
            self.blocks.append(f"*SURFACE, NAME={name}_S, TYPE=NODE\n" + "\n".join(map(str, (keep + 1).tolist())))
        else:
            self.surface(f"{name}_S", fs)
        self.block(keep)
        self.blocks += [f"*TIE, NAME={name}, POSITION TOLERANCE={tol:g}, ADJUST=NO", f"{name}_S, {name}_M"]

    def contact(self, name, ma, mb, K, mu, ba, bb, adjust=True):
        """Penalty contact (K N/mm3, friction mu) of the regions ma on body ba and mb on body bb."""
        s, fs, _, fm = self.sides(name, ma, mb)
        self.surface(f"{name}_S", fs)
        self.surface(f"{name}_M", fm)
        adj = ""
        if adjust:  # the flat faces of a curved interface leave small gaps and overlaps that are not in the CAD: those nodes start in touch
            c, m = self.X[self.bc3[fm]], self.X[self.bm3[fm]]
            sag = max(float(np.linalg.norm(m[:, k] - 0.5 * (c[:, i] + c[:, j]), axis=1).max()) for k, (i, j) in enumerate(((0, 1), (1, 2), (0, 2))))
            T = min(0.3 * sag, 0.05 * math.sqrt(2 * float(self.area(fm).mean()) / 0.866))
            if T > 1e-9:  # a flat master has no sag, so a gap in the design is never closed there
                ids = np.unique(np.concatenate([self.bc3[fs].ravel(), self.bm3[fs].ravel()]))
                d, ins, _ = self.cover(ids, fm)
                near = ins & (d <= T)
                if near.any() and d[near].max() > 1e-6:
                    self.sets[f"CA_{name}"] = ids[near]
                    adj = f", ADJUST=CA_{name}"
        self.blocks += [f"*SURFACE INTERACTION, NAME=SI_{name}", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", _f6(K)]
        if mu:
            self.blocks += ["*FRICTION", f"{mu:g}, {_f6(0.01 * K)}"]
        self.blocks += [f"*CONTACT PAIR, INTERACTION=SI_{name}, TYPE=NODE TO SURFACE{adj}", f"{name}_S, {name}_M"]
        sb, mb_ = (ba, bb) if s is ma else (bb, ba)
        self.items.append({"name": name, "type": "contact", "surf": f"{name}_S", "sb": sb, "mb": mb_})

    def rigid(self, name, m, at):
        R, Q = self.new(at), self.new(at)
        self.sets[f"RB_{name}"] = np.flatnonzero(m)
        self.block(m, (1, 2, 3))
        self.blocks.append(f"*RIGID BODY, NSET=RB_{name}, REF NODE={R}, ROT NODE={Q}")
        return R, Q

    def support(self, name, m, dofs, at, kind):
        ids, wt, c = self.weights(m)
        at_arr = c if at is None else np.asarray(at, dtype=np.float64)
        if kind == "kinematic":
            R, Q = self.rigid(name, m, at_arr)
            self.bc += [
                f"{R if d <= 3 else Q}, {d if d <= 3 else d - 3}, {d if d <= 3 else d - 3}"
                for d in dofs
            ]
            ns = f"RBN_{name}"
            self.sets[ns] = np.array([R - 1, Q - 1], dtype=np.int64)
            self.items.append({"name": name, "type": "support", "nset": ns})
        else:
            c_, C, thr = self._rot_tensor(ids, wt)
            if kernels.NATIVE_AVAILABLE and (not _POST_PAR_FMT or len(ids) * 3 < 1500):
                ids_c = np.ascontiguousarray(ids, dtype=np.int64)
                wt_c = np.ascontiguousarray(wt, dtype=np.float64)
                if len(ids_c) * 3 >= 300 and self.ecnt is None:
                    self.ecnt = kernels.bincount_conn(self.conn_gmsh, self.n_mesh)
                blk_u8 = self.blocked.view(np.uint8)
                dep_u8 = self.dep.view(np.uint8)
                near_u8 = self.near.view(np.uint8)
                for d in dofs:
                    _t0 = time.perf_counter()
                    ok, blk, tn_, td_, k_terms = kernels.conn_emit_eq_fmt(
                        ids_c, wt_c, at_arr, c_, C, thr, d,
                        self.n_mesh, blk_u8, dep_u8, near_u8, self.ecnt,
                    )
                    if not ok:
                        self._no_dof(f"support {name!r} dof {d}")
                    self._dep_t.append((tn_, td_))
                    if k_terms >= 300:
                        self._mark_near(tn_)
                    self.blocks.append(blk)
                    self.t_pick += time.perf_counter() - _t0
            else:
                for d in dofs:
                    nd, df, cf = self._terms_from_cache(ids, wt, at_arr, d, c_, C, thr)
                    self.equation(nd, df, cf, label=f"support {name!r} dof {d}")
            self.sets[f"SUP_{name}"] = ids
            self.items.append({"name": name, "type": "support", "nset": f"SUP_{name}"})

    def remote(self, name, m, at, kind, dofs):
        if name not in self.rem:
            ids, wt, c = self.weights(m)
            at_arr = c if at is None else np.asarray(at, dtype=np.float64)
            r = {"m": m, "ids": ids, "wt": wt, "at": at_arr, "kind": kind, "dofs": set()}
            if kind == "kinematic":
                r["R"], r["Q"] = self.rigid(name, m, at_arr)
            else:
                r["R"], r["Q"] = self.new(at_arr), self.new(at_arr)
            self.rem[name] = r
            self.sets[f"RM_{name}"] = np.array([r["R"] - 1, r["Q"] - 1], dtype=np.int64)
            self.items.append({"name": name, "type": "remote", "nset": f"RM_{name}"})
        r = self.rem[name]
        at2 = r["at"] if at is None else np.asarray(at, dtype=np.float64)
        if kind != r["kind"] or not np.allclose(at2, r["at"], atol=1e-6) or not np.array_equal(m, r["m"]):
            raise ValueError(
                f"remote load {name!r} is used again with a different 'at', region or coupling"
            )
        r["dofs"] |= set(dofs)
        return r

    def bolt(self, name, mh, mt, d, E, P):
        ih, wh, ah = self.weights(mh)
        it, wt, at = self.weights(mt)
        dv = ah - at
        a = dv / np.linalg.norm(dv)
        idx = int(np.argmax(np.abs(dv)))
        u = np.zeros(3, dtype=np.float64)
        u[idx] = np.sign(dv[idx])
        if float(a @ u) > 0.966:
            a = u
        L = float(dv @ a)
        at = ah - a * L
        k = E * math.pi / 4.0 * (0.9 * d) ** 2 / L
        H, T, C_nd, p = self.new(ah), self.new(at), self.new(ah), self.new(ah)
        ch, Ch, thr_h = self._rot_tensor(ih, wh)
        ct, Ct, thr_t = self._rot_tensor(it, wt)
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_f64 = np.empty(0, dtype=np.float64)
        for dof in (1, 2, 3):
            nd, df, cf = self._terms_from_cache(ih, wh, ah, dof, ch, Ch, thr_h)
            self.equation(nd, df, cf, ref=[(H, dof, -1.0)])
            nd, df, cf = self._terms_from_cache(it, wt, at, dof, ct, Ct, thr_t)
            self.equation(nd, df, cf, ref=[(T, dof, -1.0)])
            ref_c = [(C_nd, dof, 1.0), (H, dof, -1.0)]
            if abs(a[dof - 1]) > 1e-12:
                ref_c.append((p, 1, -float(a[dof - 1])))
            self.equation(empty_i64, empty_i32, empty_f64, ref=ref_c)
        self.eid += 1
        self.sel.append(("SPRINGA", name, [(self.eid, C_nd, T)]))
        self.blocks += [f"*SPRING, ELSET={name}", _f6(k)]
        self.sets[f"BN_{name}"] = np.array([C_nd - 1, T - 1], dtype=np.int64)
        self.fixed.append(p)
        self.pre.append(f"{p}, 1, {P:g}")
        self.items.append({"name": name, "type": "bolt", "nset": f"BN_{name}"})

    def pin(self, name, ma, mb, dofs, k):
        ia, wa, ca = self.weights(ma)
        ib, wb, cb = self.weights(mb)
        m = 0.5 * (ca + cb)
        ca_, Ca, thr_a = self._rot_tensor(ia, wa)
        cb_, Cb, thr_b = self._rot_tensor(ib, wb)
        if k is None:
            for d in dofs:
                na, da, fa = self._terms_from_cache(ia, wa, m, d, ca_, Ca, thr_a)
                nb, db, fb = self._terms_from_cache(ib, wb, m, d, cb_, Cb, thr_b)
                self.equation(
                    np.concatenate([na, nb]),
                    np.concatenate([da, db]),
                    np.concatenate([fa, -fb]),
                    label=f"pin {name!r} dof {d}",
                )
            self.sets[f"PN_{name}"] = ia
            self.items.append({"name": name, "type": "pin", "nset": f"PN_{name}"})
        else:
            A, B = self.new(m), self.new(m)
            for d in dofs:
                na, da, fa = self._terms_from_cache(ia, wa, m, d, ca_, Ca, thr_a)
                nb, db, fb = self._terms_from_cache(ib, wb, m, d, cb_, Cb, thr_b)
                self.equation(na, da, fa, ref=[(A, d, -1.0)])
                self.equation(nb, db, fb, ref=[(B, d, -1.0)])
                self.eid += 1
                self.sel.append(("SPRING2", f"{name}_{d}", [(self.eid, A, B)]))
                self.blocks += [f"*SPRING, ELSET={name}_{d}", f"{d}, {d}", _f6(k)]
            self.sets[f"PN_{name}"] = np.array([A - 1], dtype=np.int64)
            self.items.append({"name": name, "type": "pin", "nset": f"PN_{name}"})

    def finish(self):
        for name, r in self.rem.items():
            if r["kind"] == "kinematic":
                continue
            c_, C, thr = self._rot_tensor(r["ids"], r["wt"])
            for d in sorted(r["dofs"]):
                nd, df, cf = self._terms_from_cache(r["ids"], r["wt"], r["at"], d, c_, C, thr)
                ref = [((r["R"] if d <= 3 else r["Q"]), d if d <= 3 else d - 3, -1.0)]
                self.equation(nd, df, cf, ref=ref, label=f"remote {name!r} dof {d}")

    def print_sets(self, typ=("bolt", "pin", "support")):
        return list(dict.fromkeys(it["nset"] for it in self.items if it["type"] in typ))


# ---------------------------------------------------------------------------
# Rare unsewn CAD seam merge helper (only triggered if check_seams > 0)
# ---------------------------------------------------------------------------
def _merge_seams_full(X, conn_gmsh, fn, tol=1e-6):
    q = np.ascontiguousarray(np.round(X / tol).astype(np.int64))
    _, first, inv = np.unique(
        q.view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel(),
        return_index=True,
        return_inverse=True,
    )
    nd = len(X) - len(first)
    if nd == 0:
        return X, conn_gmsh, fn, 0
    if nd > max(10, 1e-4 * len(X)):
        raise RuntimeError(f"non-conformal mesh: {nd} distinct node ids share coordinates")
    # Re-index nodes to compact 0..n_new-1 preserving first occurrence order
    order = np.argsort(first)
    rank = np.empty(len(first), dtype=np.int64)
    rank[order] = np.arange(len(first), dtype=np.int64)
    remap = rank[inv.ravel()]
    keep_rows = first[order]
    X_new = np.ascontiguousarray(X[keep_rows], dtype=np.float64)
    conn_new = np.ascontiguousarray(remap[conn_gmsh], dtype=np.int64)
    fn_new = None
    if fn is not None:
        fn_new = {}
        for k, v in fn.items():
            arr = v if isinstance(v, np.ndarray) else np.fromiter(v, dtype=np.int64, count=len(v))
            fn_new[k] = np.unique(remap[arr])
    return X_new, conn_new, fn_new, nd


def _straighten(X, conn_gmsh, bad):
    """X with the middle nodes of the inverted elements `bad` (and of those they invert in turn) back on the straight sides."""
    X = X.copy()
    for _ in range(6):
        ch_n = np.zeros(len(X), dtype=bool)
        for (i, j), k in MID.items():
            mk = conn_gmsh[bad, k]
            X[mk] = 0.5 * (X[conn_gmsh[bad, i]] + X[conn_gmsh[bad, j]])
            ch_n[mk] = True
        cand = np.flatnonzero(ch_n[conn_gmsh[:, 4:]].any(axis=1))
        bad = cand[np.flatnonzero(kernels.inverted_subset(X, conn_gmsh, cand))] if len(cand) else cand
        if not len(bad):
            return X
    raise RuntimeError(f"{len(bad)} tet10 still inverted after straightening")


def _boundary(X, conn_gmsh, fn, conformal, n_surf=0, surf_mask=None):
    """(X, conn, fn, boundary faces) of one body; nodes at one place are joined where the mesher did not promise a joined mesh."""
    *bf, mask = kernels.boundary_faces_c10(conn_gmsh, len(X), n_surf=n_surf, surf_mask=surf_mask)
    if not conformal:
        nd = kernels.check_seams(X, np.flatnonzero(mask), 1e-6)
        if nd > max(10, 1e-4 * len(X)):
            raise RuntimeError(f"non-conformal mesh: {nd} distinct node ids share coordinates")
        if nd > 0:
            X, conn_gmsh, fn, _ = _merge_seams_full(X, conn_gmsh, fn, 1e-6)
            *bf, _ = kernels.boundary_faces_c10(conn_gmsh, len(X))
    return X, conn_gmsh, fn, bf


def stack_bodies(meshes):
    """The other bodies of an assembly as one block that post_mesh puts behind the part.

    meshes: [(name, mesh dict of a mesher)]. Every body keeps its own nodes, also where it touches another one: the
    connections of the setup hold them together, not the mesh. The arrays are copies."""
    Xs, cs, bfs, nodes, elems, fns = [], [], [], {}, {}, {}
    n = m = 0
    for name, M in meshes:
        X = np.array(M["X"], dtype=np.float64)
        conn = np.array(M["conn_gmsh"], dtype=np.int64)
        bad = np.flatnonzero(kernels.inverted_and_quality(X, conn, want_quality=False)[0])
        if len(bad):
            X = _straighten(X, conn, bad)
        X, conn, fn, (el, k, c3, m3) = _boundary(X, conn, M["fn"], bool(M.get("conformal")))
        Xs.append(X)
        cs.append(conn + n)
        bfs.append((el + m, k, c3 + n, m3 + n))
        nodes[name], elems[name] = (n, n + len(X)), (m, m + len(conn))
        fns[name] = {f: np.asarray(v if isinstance(v, np.ndarray) else sorted(v), dtype=np.int64) + n for f, v in (fn or {}).items()}
        n += len(X)
        m += len(conn)
    return {"X": np.concatenate(Xs), "conn": np.concatenate(cs), "bf": [np.concatenate(a) for a in zip(*bfs)],
            "nodes": nodes, "elems": elems, "fn": fns}


def _check_held(X, brow, anch, cn, reg, bodyof, diag):
    """Raise where only contact pairs that start apart hold a body: they can never close, and the solver gives up without naming the cause.

    anch: bodies with a support of their own. A bonded tie, a bolt or three pins that are not in line pass the support on."""
    link = lambda c, k: bodyof(reg(c, k))
    pins = {}
    for c in cn:
        if c["type"] == "pin" and set(c["dofs"]) == {1, 2, 3}:
            ma, mb = reg(c, "a"), reg(c, "b")
            pins.setdefault((bodyof(ma), bodyof(mb)), []).append((X[ma].mean(axis=0) + X[mb].mean(axis=0)) / 2)
    held = {k for k, p in pins.items() if len(p) >= 3 and np.linalg.matrix_rank(np.array(p) - np.mean(p, axis=0), tol=1e-3 * diag) >= 2}
    pairs = [(link(c, "head"), link(c, "thread")) if c["type"] == "bolt" else (link(c, "a"), link(c, "b")) for c in cn]
    for _ in brow:
        for c, pr in zip(cn, pairs):
            if (c["type"] in ("bonded", "bolt") or (c["type"] == "pin" and pr in held)) and (pr[0] in anch) != (pr[1] in anch):
                anch |= set(pr)
    for b in brow:
        ln = [c for c, pr in zip(cn, pairs) if c["type"] in ("contact", "pin") and b in pr]
        if b in anch or not ln or any(c["type"] != "contact" for c in ln):
            continue
        from scipy.spatial import cKDTree
        gaps = [(c["name"], float(cKDTree(X[reg(c, "b")]).query(X[reg(c, "a")])[0].min())) for c in ln]
        if min(g for _, g in gaps) > 0.1:
            raise ValueError(f"body {b} has no support, bonded tie, bolt or pins to a held body and its contact region(s) start apart ("
                             + ", ".join(f"{n_} {g:.3g} mm" for n_, g in gaps) + "): the contact can never close under load")


_POST_NT = max(1, min(8, (os.cpu_count() or 2) // 2))
_POST_PAR_MIN = int(os.environ.get("FM_POST_PAR_MIN", "60000"))
_POST_PAR_FMT = os.environ.get("FM_POST_PAR_FMT", "1") != "0"  # big *EQUATION blocks formatted on pool threads (0 = in line)
_POST_REUSE = os.environ.get("FM_POST_REUSE", "1") != "0"  # kept connectivity: node sets, region masks and face picks of the last step are used again (0 = map the regions on every step)
_POST_POOL = None
_POST_PROF = os.environ.get("FM_POST_PROF", "0") == "1"  # extra stage entries: the parts of `loads`


def _post_pool():
    global _POST_POOL
    if _POST_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POST_POOL = ThreadPoolExecutor(max_workers=_POST_NT)
    return _POST_POOL


def _region_prim(k, v, t, tl, X):
    """Node mask of one geometric region primitive over the rows of X (any slice of the mesh nodes)."""
    if kernels.NATIVE_AVAILABLE:
        if k == "plane":
            return kernels.region_prim_mask(X, 0, (float(AX[v["axis"]]), float(v["at"]), float(tl)))
        if k == "cylinder":
            a = AX[v["axis"]]
            u, w = (1, 2) if a == 0 else ((0, 2) if a == 1 else (0, 1))
            c = v["center"]
            rad = float(v["radius"])
            if v.get("inside"):
                return kernels.region_prim_mask(X, 2, (float(u), float(w), float(c[u]), float(c[w]), rad + float(tl)))
            ctol = 2e-3 * rad if t is None else float(tl)
            return kernels.region_prim_mask(X, 1, (float(u), float(w), float(c[u]), float(c[w]), rad, ctol))
        if k == "ellipse":
            a = AX[v["axis"]]
            u, w = (1, 2) if a == 0 else ((0, 2) if a == 1 else (0, 1))
            c = v["center"]
            etol = 1e-4 if t is None else float(tl)
            return kernels.region_prim_mask(X, 4, (float(u), float(w), float(c[0]), float(c[1]), 1.0 / float(v["a"]), 1.0 / float(v["b"]), etol))
        # box
        b = [-1e300, 1e300, -1e300, 1e300, -1e300, 1e300]
        for ax_s, (lo, hi) in v.items():
            ai = AX[ax_s]
            b[2 * ai] = float(lo) - float(tl)
            b[2 * ai + 1] = float(hi) + float(tl)
        return kernels.region_prim_mask(X, 3, b)
    if k == "plane":
        return np.abs(X[:, AX[v["axis"]]] - v["at"]) <= tl
    if k == "cylinder":
        a = AX[v["axis"]]
        u, w = (1, 2) if a == 0 else ((0, 2) if a == 1 else (0, 1))
        c = v["center"]
        du = X[:, u] - c[u]
        dw = X[:, w] - c[w]
        r = np.sqrt(du * du + dw * dw)
        rad = v["radius"]
        if v.get("inside"):
            return r <= rad + tl
        return np.abs(r - rad) <= (2e-3 * rad if t is None else tl)
    if k == "ellipse":
        a = AX[v["axis"]]
        u, w = (1, 2) if a == 0 else ((0, 2) if a == 1 else (0, 1))
        c = v["center"]
        du = (X[:, u] - c[0]) / v["a"]
        dw = (X[:, w] - c[1]) / v["b"]
        return np.abs(du * du + dw * dw - 1.0) <= (1e-4 if t is None else tl)
    m = np.ones(len(X), dtype=bool)  # box
    for ax_s, (lo, hi) in v.items():
        col = X[:, AX[ax_s]]
        m &= (col >= lo - tl) & (col <= hi + tl)
    return m


def _checked(X, conn_gmsh, fn, job, same_conn, prev_cache, inv_qual, conformal, conn_ccx_pre, conn_is_ccx, bf_pre, n_surf, surf_mask, mates):
    """The mesh of one step, checked: inverted elements straightened, seam nodes joined, `mates` behind the part.

    -> (X, conn_gmsh, fn, (bf_el, bf_k, bf_c3, bf_m3), ecnt, conn_ccx, bf_fid_cache, reuse, n_part, m_part, brow). reuse: what prev_cache
    holds for this connectivity counts. ecnt, conn_ccx, bf_fid_cache: None until somebody makes them. brow: None for one body."""
    from . import t10_fast as _t10
    _v = _t10.VERIFIED  # cold_mesher's tet10 step already ran the same inversion test on these very arrays
    verified = inv_qual is None and _v is not None and _v[0] is X and _v[1] is conn_gmsh
    _t10.VERIFIED = _v = None  # single use: do not keep the cold X10/conn10 alive through the warm steps
    X = np.ascontiguousarray(X, dtype=np.float64)
    conn_gmsh = np.ascontiguousarray(conn_gmsh, dtype=np.int64)
    n_mesh = len(X)
    m_elems = len(conn_gmsh)

    reuse = bool(
        same_conn
        and prev_cache is not None
        and job.get("kind") != "cold"
        and prev_cache.get("n_mesh") == n_mesh
        and prev_cache.get("m") == m_elems
    )
    if conn_is_ccx:
        # conn_gmsh came in CalculiX order (warm state keeps one connectivity copy). A clean reuse step touches it only through
        # order-free kernels and the corner columns 0-3 (same in both orders); anything else gets the gmsh-order copy here.
        clean = verified or (inv_qual is not None and not np.any(inv_qual[0]))
        if not (reuse and clean and prev_cache.get("conn_ccx") is conn_gmsh):
            if conn_ccx_pre is None:
                conn_ccx_pre = conn_gmsh
            conn_gmsh = np.ascontiguousarray(conn_gmsh[:, kernels.GMSH2CCX])  # the swap is its own inverse

    # 1a. Curved tet inversion check & straightening (matches engine.py:1150-1165)
    if verified:
        inv = ()
    elif inv_qual is not None:
        inv = inv_qual[0]
    else:
        inv, _ = kernels.inverted_and_quality(X, conn_gmsh, want_quality=False)

    bad = () if verified else np.flatnonzero(inv)
    if len(bad):
        X = _straighten(X, conn_gmsh, bad)

    # 1b. Boundary faces + boundary-only seam check (skipped on same_conn)
    if reuse:
        bf_el, bf_k, bf_c3, bf_m3 = prev_cache["bf"]
        ecnt = prev_cache.get("ecnt")
        conn_ccx = prev_cache.get("conn_ccx")
        bf_fid_cache = prev_cache.get("bf_fid")
    elif bf_pre is not None and conformal:
        bf_el, bf_k, bf_c3, bf_m3, bf_fid_cache = bf_pre
        ecnt = None
        conn_ccx = conn_ccx_pre
    else:
        X, conn_gmsh, fn, (bf_el, bf_k, bf_c3, bf_m3) = _boundary(X, conn_gmsh, fn, conformal, n_surf, surf_mask)
        n_mesh = len(X)
        ecnt = None
        conn_ccx = conn_ccx_pre
        bf_fid_cache = None

    # 1c. The other bodies, behind the part
    n_part, m_part, brow = n_mesh, m_elems, None
    if mates is not None:
        if reuse:
            conn_gmsh = prev_cache["conn_all"]
        else:
            conn_gmsh = np.concatenate([conn_gmsh, mates["conn"] + n_part])
            el, k, c3, m3 = mates["bf"]
            if bf_fid_cache is not None:
                bf_fid_cache = np.concatenate([bf_fid_cache, np.full(len(el), -1, dtype=bf_fid_cache.dtype)])
            bf_el, bf_k = np.concatenate([bf_el, el + m_part]), np.concatenate([bf_k, k])
            bf_c3, bf_m3 = np.concatenate([bf_c3, c3 + n_part]), np.concatenate([bf_m3, m3 + n_part])
            conn_ccx = None
        X = np.concatenate([X, mates["X"]])
        n_mesh, m_elems = len(X), len(conn_gmsh)
        brow = {"PART": (0, n_part), **{b: (r0 + n_part, r1 + n_part) for b, (r0, r1) in mates["nodes"].items()}}
    return X, conn_gmsh, fn, (bf_el, bf_k, bf_c3, bf_m3), ecnt, conn_ccx, bf_fid_cache, reuse, n_part, m_part, brow


def _tri_fids(bf_c3, fid_keys, fid_vals):
    """The CAD face id of every boundary triangle, -1 for none (a cut)."""
    if isinstance(fid_keys, dict):
        s3 = np.sort(bf_c3, axis=1)
        return np.fromiter((fid_keys.get((int(r[0]), int(r[1]), int(r[2])), -1) for r in s3), dtype=np.int64, count=len(bf_c3))
    keys_bf = kernels.pack_face_keys(bf_c3)
    pos = np.searchsorted(fid_keys, keys_bf)
    valid = pos < len(fid_keys)
    pos_safe = np.where(valid, pos, 0)
    matched = valid & (fid_keys[pos_safe] == keys_bf)
    return np.where(matched, fid_vals[pos_safe], -1)


def checked_mesh(X, conn_gmsh, fn, fid_keys, fid_vals, job, same_conn=False, prev_cache=None, inv_qual=None, repeatable=True,
                 note="", cold_stages=None, conformal=False, conn_ccx_pre=None, conn_is_ccx=False, bf_pre=None, n_surf=0, surf_mask=None):
    """post_mesh without a setup: the checked mesh of one body, no regions and no deck. Arguments as there.

    -> ({"X", "conn" (CalculiX order), "tri" (the outside triangles, corner rows of X), "tri_fid" (the CAD face of each, -1 for a cut), "fn",
    "same_conn", "stages", "repeatable", "note"}, cache for the next step)"""
    t0 = time.perf_counter()
    X, conn_gmsh, fn, bf, _, conn_ccx, fids, *_ = _checked(X, conn_gmsh, fn, job, same_conn, prev_cache, inv_qual, conformal, conn_ccx_pre, conn_is_ccx,
                                                           bf_pre, n_surf, surf_mask, None)
    if fids is None:
        fids = _tri_fids(bf[2], fid_keys, fid_vals)
    if conn_ccx is None:
        conn_ccx = kernels.copy_gmsh_to_ccx(conn_gmsh)
    stages = {**(cold_stages or {}), "checks": time.perf_counter() - t0}
    cache = {"n_mesh": len(X), "m": len(conn_ccx), "conn_all": None, "bf": bf, "ecnt": None, "conn_ccx": conn_ccx, "bf_fid": fids}
    return {"X": X, "conn": conn_ccx, "tri": bf[2], "tri_fid": fids, "fn": fn, "same_conn": bool(same_conn), "stages": stages,
            "repeatable": bool(repeatable), "note": note}, cache


# ---------------------------------------------------------------------------
# Main post_mesh pipeline
# ---------------------------------------------------------------------------
def post_mesh(
    post_state,
    X,
    conn_gmsh,
    fn,
    fid_keys,
    fid_vals,
    job,
    same_conn=False,
    prev_cache=None,
    inv_qual=None,
    repeatable=True,
    note="",
    cold_stages=None,
    conformal=False,
    conn_ccx_pre=None,
    conn_is_ccx=False,
    bf_pre=None,
    n_surf=0,
    surf_mask=None,
    mates=None,
):
    """Run checks, regions, loads, couplings, deck assembly, and result packing in memory.

    Args:
        post_state: dict from build_post_state(setup)
        X: float64 (n, 3) 0-based mesh node coordinates (without extra coupling nodes)
        conn_gmsh: int64 (m, 10) 0-based connectivity in gmsh tet10 order
        fn: dict {cad_face_id: int64 ndarray or set of 0-based node ids} (or None)
        fid_keys: sorted int64 packed face keys (s0<<42)|(s1<<21)|s2 (or dict, or None)
        fid_vals: int64 CAD face ids parallel to fid_keys (or None)
        job: dict {"step", "kind", "T", "topo", "size_mm", "work"}
        same_conn: bool, True when connectivity & mesh node count match previous step
        prev_cache: cache dict returned by previous post_mesh call (or None)
        inv_qual: optional precomputed (inv_bool, q_float64) for (X, conn_gmsh)
        repeatable: bool
        note: str
        cold_stages: optional dict of upstream stage times (seconds)
        mates: the other bodies (stack_bodies). Their nodes and elements come behind the part's in the result; everything above is the part's own

    Returns:
        (result_dict, new_prev_cache)
    """
    pc = time.perf_counter
    stages = dict(cold_stages) if cold_stages else {}

    # -----------------------------------------------------------------------
    # 1. CHECKS: inversion straightening + boundary faces + boundary-only seam check
    # -----------------------------------------------------------------------
    t0 = pc()
    X, conn_gmsh, fn, (bf_el, bf_k, bf_c3, bf_m3), ecnt, conn_ccx, bf_fid_cache, reuse, n_part, m_part, brow = _checked(
        X, conn_gmsh, fn, job, same_conn, prev_cache, inv_qual, conformal, conn_ccx_pre, conn_is_ccx, bf_pre, n_surf, surf_mask, mates)
    n_mesh = len(X)
    stages["checks"] = pc() - t0

    # -----------------------------------------------------------------------
    # 2. REGIONS: evaluate expressions (if any) & region masks
    # -----------------------------------------------------------------------
    t0 = pc()
    if post_state["has_exprs"]:
        ns = dict(_MATH_NS)
        if "T" in job and job["T"] is not None:
            ns["T"] = float(job["T"])
        su = copy.deepcopy(post_state["raw_setup"])
        for k in ("regions", "loads", "bcs", "steps", "connections", "topology"):
            if k in su:
                su[k] = _eval_exprs(su[k], ns)
        cfg = _compile_setup(su)
    else:
        cfg = post_state["compiled"]

    regions = cfg["regions"]
    # big meshes: the per-node region tests run in slices on a few threads (numpy frees the GIL); same values
    nt_post = min(_POST_NT, kernels.get_threads()) if n_mesh >= _POST_PAR_MIN else 1
    if nt_post > 1:
        step_ = -(-n_mesh // nt_post)
        par_chunks = [(i_, min(n_mesh, i_ + step_)) for i_ in range(0, n_mesh, step_)]
    else:
        par_chunks = None
    _dg = []

    def diag_():  # bounding-box diagonal, on first use only (a kept-connectivity step with cached regions needs none)
        if not _dg:
            if kernels.NATIVE_AVAILABLE:
                _dg.append(kernels.bbox_diag(X))
            elif par_chunks is not None:
                mm_ = list(_post_pool().map(lambda lh: (X[lh[0]:lh[1]].min(axis=0), X[lh[0]:lh[1]].max(axis=0)), par_chunks))
                xmin = np.min([a_ for a_, _ in mm_], axis=0)
                xmax = np.max([b_ for _, b_ in mm_], axis=0)
                _dg.append(float(np.linalg.norm(xmax - xmin)))
            else:
                xmin = X.min(axis=0)
                xmax = X.max(axis=0)
                _dg.append(float(np.linalg.norm(xmax - xmin)))
        return _dg[0]

    if not _POST_REUSE:
        diag_()
    # kept connectivity: a named region holds the same nodes as on the last step (the nodes moved with their faces),
    # so its mask, its node list and the boundary faces picked from it are taken from the last step's cache
    keep_reg = bool(reuse and _POST_REUSE and prev_cache.get("reg") is not None)
    reg_cache = prev_cache["reg"] if keep_reg else {}
    idx_cache = prev_cache["idx"] if keep_reg else {}
    sel_cache = prev_cache["sel"] if keep_reg else {}
    w_cache = prev_cache["wc"] if keep_reg else {}

    def bmask(b):  # nodes of body b ("*": all bodies)
        if b == "*":
            return np.ones(n_mesh, dtype=bool)
        if b not in brow:
            raise ValueError(f"a region names the unknown body {b!r}")
        m = np.zeros(n_mesh, dtype=bool)
        m[brow[b][0]:brow[b][1]] = True
        return m

    def bodyof(m):
        i = int(np.argmax(m))
        return next(b for b, (r0, r1) in brow.items() if r0 <= i < r1) if brow else "PART"

    def rm(spec, body=None):
        """Node mask of a region: nodes of the part unless the region, or the one that holds it, says "body": a name or "*"."""
        if isinstance(spec, dict):
            body = spec.get("body", body)
        if brow is None:
            return rg(spec, body)
        b = body or "PART"  # a named region brings its own body
        return rg(spec, b) if isinstance(spec, str) and spec != "ALL" else rg(spec, b) & bmask(b)

    def rg(spec, body):
        if isinstance(spec, str):
            if spec == "ALL":
                return np.ones(n_mesh, dtype=bool)
            key = spec if brow is None or body == "PART" else (spec, body)
            hit = reg_cache.get(key)
            if hit is None:
                hit = rm(regions[spec], body)
                reg_cache[key] = hit
            return hit
        k = next(k_ for k_ in spec if k_ not in ("tol", "body"))
        v = spec[k]
        t = spec.get("tol")
        tl = 1e-6 * diag_() if t is None else float(t)
        if k in ("plane", "cylinder", "ellipse", "box"):
            if par_chunks is None or kernels.NATIVE_AVAILABLE:
                return _region_prim(k, v, t, tl, X)
            m = np.empty(n_mesh, dtype=bool)

            def job(lh):
                m[lh[0]:lh[1]] = _region_prim(k, v, t, tl, X[lh[0]:lh[1]])

            list(_post_pool().map(job, par_chunks))
            return m
        if k == "point":
            pt = np.asarray(v, dtype=np.float64)
            d2 = ((X - pt) ** 2).sum(axis=1)
            if brow is not None:
                d2[~bmask(body)] = np.inf
            i = int(d2.argmin())
            d_min = math.sqrt(float(d2[i]))
            if d_min > 1e-3 * diag_():
                raise ValueError(f"point {v} is {d_min:.3g} mm from nearest node (limit {1e-3 * diag_():.3g})")
            m = np.zeros(n_mesh, dtype=bool)
            m[i] = True
            return m
        if k == "faces":
            other = mates is not None and body in mates["fn"]  # its own face ids, its nodes counted from the first other body
            fb = mates["fn"][body] if other else fn
            if fb is None:
                raise ValueError(f"faces region {v} requested but fn is None")
            m = np.zeros(n_mesh, dtype=bool)
            for fid_i in v:
                if fid_i not in fb:
                    raise ValueError(f"faces region uses unknown face id {fid_i}" + (f" of body {body}" if other else ""))
                nodes_f = fb[fid_i]
                if other:
                    m[nodes_f + n_part] = True
                elif isinstance(nodes_f, np.ndarray):
                    m[nodes_f] = True
                elif len(nodes_f):
                    m[np.fromiter(nodes_f, dtype=np.int64, count=len(nodes_f))] = True
            return m
        ms = [rm(s, body) for s in v]
        if k == "and":
            return np.logical_and.reduce(ms)
        if k == "or":
            return np.logical_or.reduce(ms)
        return ~np.logical_or.reduce(ms)

    sets = {}  # {name: int64 0-based ndarray}

    def nset(spec, hint):
        m = rm(spec)
        name = spec if isinstance(spec, str) else hint
        idx = idx_cache.get(name) if isinstance(spec, str) else None
        if idx is None:
            idx = np.flatnonzero(m)
            if isinstance(spec, str):
                idx_cache[name] = idx
        if not len(idx):
            raise ValueError(f"region {name!r} has no nodes")
        sets[name] = idx
        return name, m

    for p_name, p_reg in (() if keep_reg else cfg["probes"]):
        if not rm(p_reg).any():
            raise ValueError(f"probe {p_name!r} region has no nodes")

    stages["regions"] = pc() - t0

    # -----------------------------------------------------------------------
    # 3. LOADS & CONNECTIONS
    # -----------------------------------------------------------------------
    t0 = pc()
    an = cfg["an"]
    plain_bcs = cfg["plain_bcs"]
    coupling_bcs = cfg["coupling_bcs"]
    cn = cfg["cn"]
    stp = cfg["stp"]
    bolted = cfg["bolted"]

    cx = _FastConn(X, conn_gmsh, bf_el, bf_k, bf_c3, bf_m3, ecnt=ecnt, wc=(w_cache if _POST_REUSE else None), reg=reg_cache) if cfg["has_cx"] else None

    try:
        bc_lines = []
        tr_lines = []
        rb_lines = []
        extra = []
        nid_plain = n_mesh + 1

        cyl_ = False
        if plain_bcs:
            eqrf = idx_cache.get(("EQ_RF",)) if keep_reg else None  # held nodes of named regions: the same on kept connectivity
            rfm1 = np.zeros(n_mesh, dtype=bool) if eqrf is None else None
            for i, b in plain_bcs:
                nm, m_ = nset(b["region"], f"BC{i}")
                cyl_ |= "cyl" in b
                cols = [d_ - 1 for d_ in b["dofs"] if d_ <= 3]
                if cols and rfm1 is not None:
                    rfm1 |= m_
                bc_lines += [f"{nm}, {a}, {z}" for a, z in _ranges(b["dofs"])]
                if cx is not None:
                    cx.block(m_, b["dofs"])
                if "cyl" in b:
                    c = np.asarray(b["cyl"]["center"], dtype=np.float64)
                    e_ = np.zeros(3, dtype=np.float64)
                    e_[AX[b["cyl"]["axis"]]] = 100.0
                    tr_lines += [
                        f"*TRANSFORM, NSET={nm}, TYPE=C",
                        ", ".join(f"{v:.9g}" for v in (*c, *(c + e_))),
                    ]
            if an == "static" and not cyl_:
                if eqrf is None and rfm1.any():
                    eqrf = np.flatnonzero(rfm1)
                    if all(isinstance(b["region"], str) for _, b in plain_bcs):
                        idx_cache[("EQ_RF",)] = eqrf
                if eqrf is not None:
                    sets["EQ_RF"] = eqrf

        for i_, k_ in enumerate(cfg["keep_regs"]):
            nset(k_, f"KEEP{i_}")

        def newn(c):
            nonlocal nid_plain
            if cx is not None:
                return cx.new(c)
            nid = nid_plain
            extra.append((nid, np.asarray(c, dtype=np.float64)))
            nid_plain = nid + 1
            return nid

        # Lazy mapping from boundary face index -> CAD face id (only if a load uses a pure faces region)
        def get_bf_fids():
            nonlocal bf_fid_cache
            if bf_fid_cache is not None:
                return bf_fid_cache
            if fid_keys is None:
                return None
            bf_fid_cache = _tri_fids(bf_c3, fid_keys, fid_vals)
            return bf_fid_cache

        def select_bf(m, cf, key=None):
            named = key is not None and reg_cache.get(key[0]) is m
            if named:
                sel = sel_cache.get(key)
                if sel is not None:
                    return sel
                sel = _select_bf(m, cf)
                sel_cache[key] = sel
                return sel
            return _select_bf(m, cf)

        def _select_bf(m, cf):
            sel = np.flatnonzero(m[bf_c3].all(axis=1))
            if cf is not None and len(sel):
                fids = get_bf_fids()
                if fids is not None:
                    keep = np.isin(fids[sel], cf)
                    if keep.any():
                        sel = sel[keep]
            return sel

        def rcen(m, nm=None):
            named = nm is not None and reg_cache.get(nm) is m
            sel = sel_cache.get(("C", nm)) if named else None
            if sel is None:
                sel = np.flatnonzero(m[bf_c3].all(axis=1))
                if named:
                    sel_cache[("C", nm)] = sel
            if len(sel):
                p = X[bf_c3[sel]]
                v = 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
                a = np.linalg.norm(v, axis=1)
                A = float(a.sum())
                if A > 0.0:
                    return (a[:, None] * p.mean(axis=1)).sum(axis=0) / A
            return X[m].mean(axis=0)

        rbs = {}
        sl = []
        t_ld1 = pc()
        load_cadf = cfg["load_cadf"]

        for si, st in enumerate(stp):
            cl = []
            dl = []
            st_cf = load_cadf[si]
            for i, l in enumerate(st["loads"]):
                ltype = l["type"]
                if ltype != "centrifugal":
                    nm, m = nset(l["region"], f"LD{si}_{i}")
                else:
                    nm, m = None, None

                if ltype == "centrifugal":
                    w_ = l["omega_rad_s"] if "omega_rad_s" in l else l["rpm"] * math.pi / 30.0
                    ax_ = np.asarray(l["axis"], dtype=np.float64)
                    ax_ = ax_ / np.linalg.norm(ax_)
                    c_ = np.asarray(l.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
                    dl.append(f"{l['body'] if l.get('body') and brow else 'EALL'}, CENTRIF, {w_ * w_:.9g}, " + ", ".join(f"{v:.9g}" for v in (*c_, *ax_)))
                elif ltype == "force":
                    if nm not in rbs:
                        c = rcen(m, nm)
                        rbs[nm] = newn(c)
                        newn(c)
                        rb_lines.append(f"*RIGID BODY, NSET={nm}, REF NODE={rbs[nm]}, ROT NODE={rbs[nm] + 1}")
                        if cx is not None:
                            cx.block(m)
                    r_nid = rbs[nm]
                    vec = l["vector"]
                    for d_idx, fv in enumerate(vec):
                        if fv:
                            cl.append(f"{r_nid}, {d_idx + 1}, {fv}")
                elif ltype == "distributed":
                    sel = select_bf(m, st_cf[i], (nm, si, i))
                    if not len(sel):
                        raise ValueError(f"distributed load region {nm!r} has no element faces with all 3 corners inside")
                    p = X[bf_c3[sel]]
                    A = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
                    tot = float(A.sum())
                    mids = bf_m3[sel]
                    node_w = np.bincount(mids.ravel(), weights=np.repeat(A * (1.0 / (3.0 * tot)), 3))
                    nz = np.flatnonzero(node_w)
                    w_nz = node_w[nz]
                    vec = l["vector"]
                    nz_1b = nz + 1
                    for d_idx, fv in enumerate(vec):
                        if fv:
                            d_arr = np.full(len(nz_1b), d_idx + 1, dtype=np.int32)
                            cl.append(kernels.format_cload_lines(nz_1b, d_arr, w_nz * float(fv)))
                elif ltype == "remote":
                    f_ = l.get("force", [0, 0, 0])
                    mo = l.get("moment", [0, 0, 0])
                    if any(f_) or any(mo):
                        r_ = cx.remote(l.get("name", nm), m, l.get("at"), l.get("coupling", "distributing"), range(1, 7))
                        for d_idx, v in enumerate(f_):
                            if v:
                                cl.append(f"{r_['R']}, {d_idx + 1}, {v:.9g}")
                        for d_idx, v in enumerate(mo):
                            if v:
                                cl.append(f"{r_['Q']}, {d_idx + 1}, {v:.9g}")
                elif ltype == "bearing":
                    F_ = np.asarray(l["force"], dtype=np.float64)
                    F_norm = float(np.linalg.norm(F_))
                    if F_norm > 0.0:
                        Fh = F_ / F_norm
                        sel = select_bf(m, st_cf[i], (nm, si, i))
                        if not len(sel):
                            raise ValueError(f"bearing load region {nm!r} has no loaded faces")
                        if kernels.NATIVE_AVAILABLE:
                            nz_1b, w_nz = kernels.bearing_load_weights(X, conn_gmsh, bf_el, bf_k, bf_c3, bf_m3, sel, Fh, F_norm)
                            if not len(nz_1b):
                                raise ValueError(f"bearing load region {nm!r} has no loaded faces")
                        else:
                            p = X[bf_c3[sel]]
                            v = 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
                            p_opp = X[conn_gmsh[bf_el[sel], OPP_ARR[bf_k[sel]]]]
                            flip = ((p_opp - p[:, 0]) * v).sum(axis=1) > 0.0
                            v[flip] = -v[flip]
                            wA = -(v @ Fh)
                            pos = wA > 0.0
                            if not pos.any():
                                raise ValueError(f"bearing load region {nm!r} has no loaded faces")
                            wA_pos = wA[pos]
                            mids = bf_m3[sel[pos]]
                            sc = F_norm / float(wA_pos.sum())
                            node_w = np.bincount(mids.ravel(), weights=np.repeat(wA_pos * (sc / 3.0), 3))
                            nz = np.flatnonzero(node_w)
                            w_nz = node_w[nz]
                            nz_1b = nz + 1
                        for d_idx in range(3):
                            fh_d = float(Fh[d_idx])
                            if fh_d != 0.0:
                                d_arr = np.full(len(nz_1b), d_idx + 1, dtype=np.int32)
                                cl.append(kernels.format_cload_lines(nz_1b, d_arr, w_nz * fh_d))
                else:  # pressure
                    sel = select_bf(m, st_cf[i], (nm, si, i))
                    if not len(sel):
                        raise ValueError(f"pressure region {nm!r} has no element faces with all 3 corners inside")
                    p_val = l["p_MPa"]
                    el_1b = (bf_el[sel] + 1).tolist()
                    fk_1b = (bf_k[sel] + 1).tolist()
                    n_s = len(el_1b)
                    flat = [None] * (2 * n_s)
                    flat[0::2] = el_1b
                    flat[1::2] = fk_1b
                    fmt = f"%d, P%d, {p_val}\n"
                    dl.append(((fmt * n_s) % tuple(flat))[:-1])
            sl.append((cl, dl))

        nl = False
        t_ld2 = pc()
        if cx is not None:
            def creg(c_, k):
                m_ = rm(c_[k])
                if not m_.any():
                    raise ValueError(f"connection {c_['name']!r}: region {c_[k]!r} has no nodes")
                return m_

            anch = set()  # bodies held by a support
            for i, b in coupling_bcs:
                nm, m_ = nset(b["region"], f"BC{i}")
                anch.add(bodyof(m_))
                cx.support(b.get("name", nm), m_, b["dofs"], b.get("at"), b["coupling"])
            for c_ in cn:
                t_, nm = c_["type"], c_["name"]
                if t_ == "bonded":
                    cx.tie(nm, creg(c_, "a"), creg(c_, "b"), c_.get("tol_mm", 0.05))
                elif t_ == "contact":
                    ma, mb = creg(c_, "a"), creg(c_, "b")
                    ba, bb = bodyof(ma), bodyof(mb)
                    E, sc = cfg["E"], cfg["scale"]
                    # default stiffness 30 E / h: E of the softer body, h the setup's smaller element size, the same on every level
                    K = c_.get("stiffness") or 30 * min(E[ba], E[bb]) / (cfg["su"]["mesh"]["size_mm"] * min(sc[ba], sc[bb]))
                    cx.contact(nm, ma, mb, K, c_.get("friction", 0.0), ba, bb, c_.get("adjust", True))
                    nl = True
                elif t_ == "bolt":
                    cx.bolt(nm, creg(c_, "head"), creg(c_, "thread"), c_["d_mm"], c_.get("E_MPa", 200000.0), c_["preload_N"])
                elif t_ == "pin":
                    cx.pin(nm, creg(c_, "a"), creg(c_, "b"), c_["dofs"], c_.get("k_N_per_mm"))
                else:
                    raise ValueError(f"connection {nm!r}: unknown type {t_!r}")
            if brow is not None and an != "modal":
                for _, b in plain_bcs:
                    if any(d_ <= 3 for d_ in b["dofs"]):
                        m_ = rm(b["region"])
                        anch |= {n_ for n_, (r0, r1) in brow.items() if m_[r0:r1].any()}
                _check_held(X, brow, anch, cn, creg, bodyof, diag_())
            cts = [it for it in cx.items if it["type"] == "contact"]
            for it in cts:  # a body with one contact pair: the contact force is its total reaction
                it["fb"] = next((b for b in (it["sb"], it["mb"]) if sum(b in (o["sb"], o["mb"]) for o in cts) == 1), None)
                for b in (it["sb"], it["mb"]):
                    sets[f"BODY_{b}"] = np.arange(*(brow[b] if brow else (0, n_mesh)), dtype=np.int64)
            cx.finish()
            extra += cx.extra
            sets.update(cx.sets)
            bc_lines += cx.bc
            if bolted:
                sl[0] = (cx.pre, [])
    finally:
        if cx is not None:
            cx.cleanup()

    stages["loads"] = pc() - t0
    if _POST_PROF:  # parts of `loads` (they are inside it, not beside it)
        stages["ld_bcs"] = t_ld1 - t0; stages["ld_steps"] = t_ld2 - t_ld1; stages["ld_couple"] = pc() - t_ld2
        if cx is not None: stages["ld_eq_pick"] = cx.t_pick; stages["ld_eq_fmt"] = cx.t_fmt

    # -----------------------------------------------------------------------
    # 4. DECK: pure in-memory CalculiX job.inp string assembly
    # -----------------------------------------------------------------------
    t0 = pc()
    aC = any(c for c, _ in sl)
    aD = any(d_ for _, d_ in sl)
    new_opt = ", OP=NEW" if len(sl) > 1 else ""
    fallback_cload = f"{next(iter(rbs.values()), 1)}, 1, 0"

    def loadlines(cl_chunks, dl_chunks):
        out = []
        if aC:
            out.append(f"*CLOAD{new_opt}")
            if cl_chunks:
                out.extend(cl_chunks)
            else:
                out.append(fallback_cload)
        if aD:
            out.append(f"*DLOAD{new_opt}")
            if dl_chunks:
                out.extend(dl_chunks)
            else:
                out.append("1, P1, 0")
        return out

    if an == "modal":
        body = ["*STEP", "*FREQUENCY", str(cfg["modes"]), "*NODE FILE", "U", "*END STEP"]
    elif an == "buckle":
        def _scale(chunks):
            out = []
            for ch in chunks:
                for ln in ch.splitlines():
                    ps = ln.split(", ")
                    out.append(", ".join((ps[0], ps[1], f"{float(ps[2]) * BS:.9g}", *ps[3:])))  # CENTRIF: a point and an axis follow
            return out
        body = ["*STEP", "*BUCKLE", str(cfg["buckle"]), *loadlines(_scale(sl[0][0]), _scale(sl[0][1])), "*NODE FILE", "U", "*END STEP"]
    else:
        pr = []
        if cx is not None:
            for n_ in cx.print_sets(("remote",)):
                pr.append(f"*NODE PRINT, NSET={n_}, FREQUENCY=1000\nU")
            for n_ in cx.print_sets():
                pr.append(f"*NODE PRINT, NSET={n_}, FREQUENCY=1000\nRF")
            cts = [it for it in cx.items if it["type"] == "contact"]
            pr += [f"*SECTION PRINT, SURFACE={it['surf']}, NAME=SP_{it['name']}\nSOF, SOM, SOAREA" for it in cts]
            if cts:
                pr.append("*CONTACT PRINT, FREQUENCY=1000\nCSTR")
            pr += [f"*NODE PRINT, NSET=BODY_{b}, TOTALS=ONLY, FREQUENCY=1000\nRF" for b in dict.fromkeys(it["fb"] for it in cts if it["fb"])]
        if "EQ_RF" in sets:
            pr.append("*NODE PRINT, NSET=EQ_RF, FREQUENCY=1000\nRF")
        fq = ", FREQUENCY=1000" if cx is not None else ""
        body = []
        for k_, (cl_c, dl_c) in enumerate(sl):
            body.append("*STEP, INC=200" if nl else "*STEP")
            body.append("*STATIC")
            if nl:
                body.append("0.1, 1., 1e-5, 0.5")
            if bolted and k_ == 1:
                body.append("*BOUNDARY, FIXED")
                body.extend(f"{p_}, 1, 1" for p_ in cx.fixed)
            body.extend(loadlines(cl_c, dl_c))
            body.extend(pr)
            body.append("*NODE FILE" + fq)
            body.append("U")
            body.append("*EL FILE" + fq)
            body.append("S")
            body.append("*END STEP")

    deck_parts = [cfg["header"][0]]
    if brow is not None:  # what mesh.inp (all elements in EALL) does not say: the elements of each body, and the springs
        deck_parts.append(f"*ELSET, ELSET=PART, GENERATE\n1, {m_part}")
        deck_parts.extend(f"*ELSET, ELSET={b}, GENERATE\n{e0 + m_part + 1}, {e1 + m_part}" for b, (e0, e1) in mates["elems"].items())
    if cx is not None:
        deck_parts.extend("\n".join([f"*ELEMENT, TYPE={typ}, ELSET={nm}"] + [f"{e}, {i}, {j}" for e, i, j in els]) for typ, nm, els in cx.sel)
    deck_parts.extend(cfg["header"][1:])
    if cx is not None:
        deck_parts.extend(b_ if isinstance(b_, str) else b_.result() for b_ in cx.blocks)
    if tr_lines:
        deck_parts.extend(tr_lines)
    deck_parts.append("*BOUNDARY")
    if bc_lines:
        deck_parts.extend(bc_lines)
    if rb_lines:
        deck_parts.extend(rb_lines)
    deck_parts.extend(body)
    deck_parts.append("")
    deck = "\n".join(deck_parts)

    stages["deck"] = pc() - t0

    # -----------------------------------------------------------------------
    # 5. PACK: assemble contract result dict + warm cache
    # -----------------------------------------------------------------------
    t0 = pc()
    if extra:
        extra_xyz = np.array([c for _, c in extra], dtype=np.float64).reshape(-1, 3)
        X_out = kernels.x_append_in_place(X, extra_xyz)
        if X_out is None:
            X_out = np.vstack([X, extra_xyz])
    else:
        X_out = X

    if conn_ccx is None:
        conn_ccx = kernels.copy_gmsh_to_ccx(conn_gmsh)

    new_cache = {
        "n_mesh": n_part,
        "m": m_part,
        "conn_all": conn_gmsh if brow is not None else None,
        "bf": (bf_el, bf_k, bf_c3, bf_m3),
        "ecnt": cx.ecnt if (cx is not None and cx.ecnt is not None) else ecnt,
        "conn_ccx": conn_ccx,
        "bf_fid": bf_fid_cache,
        "reg": reg_cache,
        "idx": idx_cache,
        "sel": sel_cache,
        "wc": w_cache,
    }
    stages["pack"] = pc() - t0

    result = {
        "X": X_out,
        "conn": conn_ccx,
        "nsets": sets,
        "deck": deck,
        "same_conn": bool(same_conn),
        "stages": stages,
        "repeatable": bool(repeatable),
        "note": note,
    }
    return result, new_cache
