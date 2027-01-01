"""The driver of the mesher: a new mesh of a shape, or the last mesh moved onto the next shape.

The bench calls init() and mesh() and gets the mesh with the deck of a setup; the
program (link.py) calls load(), warm() and mesh() without a setup and gets the checked mesh alone. cold = prism or stepped sweep, else cold_mesher.cold_mesh (own_surf, own_tet, t10_fast) + post_fast.post_mesh.
update = move_fast.try_move on the last new mesh + post_fast.post_mesh; a rejected or failed move gives a new mesh.
Several bodies (the setup's `mating_parts`): each one is read from its STEP file in ctx["part_dir"] (default <work>/part), meshed on its own
and kept until the element size changes; post_fast puts them behind the part and writes the ties and contact pairs between them.
A step that cannot be meshed raises NotMeshed with the reason. Kind `cold` drops all mesh state.
"""
import os, sys, gc, time
import numpy as np

_S = {"ctx": None, "post": None, "anchor": None, "cache": None, "mesh": None, "curv": 0, "split": (), "local": (), "bodies": [], "mates": None, "mates_size": None,
      "cm": None, "mv": None, "pf": None, "kn": None, "tp": None, "ly": None, "sw": None, "ssw": None, "topo_min": 20000, "moved": False}  # post None: no setup, so no regions and no deck. moved: the last result was made from the one before


def _curv_pts(cp, rf=1.0):  # app/engine.py curv_pts
    if not cp: return 0
    base = max(int(round(cp)), 1)
    return base if rf == 1.0 or base < 16 else max(int(round(base * rf)), base + 1)


class NotMeshed(RuntimeError):
    """This step has no mesh; the text says why."""


def load():
    """The mesher's modules and their start-up, once per process."""
    fm = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    if fm not in sys.path: sys.path.insert(0, fm)
    import hq; hq.optout()
    _S["topo_min"] = int(os.environ.get("FM_TOPO_MIN", 20000))  # A/B switch: fewest elements for the local remesh
    from fast import kernels, post_fast, cold_mesher, move_fast, topo_fast, layer_fast, sweep_fast, stepped_sweep
    _S.update(kn=kernels, pf=post_fast, cm=cold_mesher, mv=move_fast, tp=topo_fast, ly=layer_fast, sw=sweep_fast, ssw=stepped_sweep)
    cold_mesher.init_mesher()


def init(ctx):
    load()
    _S.update(ctx=ctx, anchor=None, cache=None, mesh=None, mates=None)
    mh = ctx["setup"].get("mesh", {}); cp = mh.get("curvature_pts", 0)
    _S["curv"] = _curv_pts(cp, 1.0 if ctx["cls"] == "preview" else mh.get("refine", 1.5))
    _S["split"] = mh.get("split_planes", [])
    _S["local"] = [(l.get("box") or l["faces"], l["size_mm"] / mh["size_mm"]) for l in mh.get("local") or []]  # sizes as parts of the global size: every level scales them like it
    _S["post"] = _S["pf"].build_post_state(ctx["setup"])
    _S["bodies"] = _read_bodies(ctx)
    warm({"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9},
          "mesh": {"size_mm": 2.0, "refine": 1.5, "curvature_pts": 16},
          "regions": {"ROOT": {"plane": {"axis": "x", "at": 0}}, "TIP": {"plane": {"axis": "x", "at": 20}}},
          "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [100, 0, 0]}]})


def _read_bodies(ctx):
    """[(name, shape, size as a part of the global size)] of the setup's mating parts."""
    from fast.link import read_shape
    d = ctx.get("part_dir") or os.path.join(ctx["work"], "part"); out = []
    for mp in ctx["setup"].get("mating_parts") or []:
        f = os.path.join(d, mp["step"])
        if not os.path.isfile(f): raise NotMeshed(f"mating part {mp['name']}: no file {f}")
        out.append((mp["name"], read_shape(f), float(mp.get("mesh_scale", 1.0))))
    return out


def warm(setup=None):
    """New and moved meshes of a plain box through the whole fast path (never the chain's part), with the deck of `setup` or as meshes alone."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    box = lambda t: BRepPrimAPI_MakeBox(gp_Pnt(0, -5, -t / 2), 20, 10, t).Shape()
    hole = lambda t: BRepAlgoAPI_Cut(box(t), BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 0, -6), gp_Dir(0, 0, 1)), 1.5, 12).Shape()).Shape()
    keep = {k: _S[k] for k in ("post", "curv", "split", "local", "anchor", "cache", "mesh", "topo_min", "bodies")}
    try:
        _S.update(post=setup and _S["pf"].build_post_state(setup), curv=16, split=[], local=[], bodies=[], anchor=None, cache=None, mesh=None, topo_min=0)
        for i, (k, t) in enumerate((("cold", 5.0), ("update", 5.05), ("update", 5.2), ("update", -5.2))):  # the last one: a hole (local remesh path)
            try: _run(box(t) if t > 0 else hole(-t), {"step": f"w{i}", "kind": k, "T": abs(t), "topo": False, "size_mm": 2.0})
            except Exception: pass
    finally:
        _S.update(keep); _S.update(anchor=None, cache=None, mesh=None)


def mesh(shape, job):
    was = gc.isenabled()  # no collection pauses inside one mesh; a caller that switched the collector off keeps it off
    gc.disable()
    try:
        r = _run(shape, job)
        ln = _S["kn"].load_note() if _S["kn"] is not None else ""
        if ln: r["note"] = (str(r.get("note", "")) + "; " + ln).lstrip("; ")
        return r
    finally:
        if was: gc.enable()


def _drop():
    _S.update(anchor=None, cache=None, mesh=None, anchor_lazy=None)


def _release():
    """_drop() that also empties the dropped dicts, so frames still holding them do not keep their arrays alive."""
    old = [_S.get(k) for k in ("mesh", "anchor", "cache")]
    _drop()
    for d in old:
        if isinstance(d, dict):
            d.clear()


def _run(shape, job):
    size = float(job["size_mm"]); st = {}; reason = ""; _S["moved"] = False
    if job["kind"] == "cold": _drop(); _S["mates"] = None
    try:
        _mates(size, st)
        if job["kind"] == "update" and _S["mesh"] is not None:
            try:
                r, reason = _update(shape, job, size, st)
                if r is not None: _S["moved"] = True; return r
            except Exception as ex: reason = f"update failed ({type(ex).__name__}: {ex})"[:160]
        return _new(shape, job, size, st, reason)
    except Exception as ex:
        _drop()
        raise ex if isinstance(ex, NotMeshed) else NotMeshed(f"not meshed: {type(ex).__name__}: {ex}") from ex


def _mates(size, st):
    """The setup's other bodies at this element size, each meshed on its own, in the form post_mesh takes them."""
    if not _S["bodies"] or (_S["mates"] is not None and _S["mates_size"] == size): return
    _drop(); t = time.perf_counter(); done = []  # the kept mesh holds the old ones
    for name, shape, scale in _S["bodies"]:
        try: done.append((name, _mesh_shape(shape, size * scale, (), [(w, s * size) for w, s in _S["local"] if isinstance(w, dict)])))  # face ids and split planes are the part's own
        except Exception as ex: raise NotMeshed(f"not meshed: body {name}: {type(ex).__name__}: {ex}") from ex
    _S.update(mates=_S["pf"].stack_bodies(done), mates_size=size)
    st["mates"] = time.perf_counter() - t


def _mesh_shape(shape, size, split, local):
    """A new mesh of one body: prism sweep, stepped sweep, or the general mesher."""
    C = None
    for m, f in ((_S["sw"], "try_sweep_cold"), (_S["ssw"], "try_stepped_cold")):
        if C is None and not (split or local):
            try: C = getattr(m, f)(shape, size, _S["curv"])
            except Exception: C = None
    return C if C is not None else _S["cm"].cold_mesh(shape, size, _S["curv"], split=split, local=local)


def _post(*a, **k):
    if _S["post"] is None: return _S["pf"].checked_mesh(*a, **k)
    return _S["pf"].post_mesh(_S["post"], *a, mates=_S["mates"], **k)


def _update(shape, job, size, st):
    """The last mesh moved or partly remeshed onto the new shape. -> (result, "") or (None, why a new mesh is needed)."""
    pc = time.perf_counter; mv, kn = _S["mv"], _S["kn"]
    sw = _S["sw"]; ssw = _S["ssw"]; reason = ""
    # Fast path for 2-slab stepped extrusions (piecewise-linear axial scale keeping connectivity)
    prev_st = _S["mesh"].get("stepped")
    if prev_st is not None and not (_S["split"] or _S["local"]):
        try:
            ssu_res = ssw.try_stepped_update(prev_st, _S["mesh"], shape, size, _S["curv"], release=_release)
        except Exception:
            ssu_res = None
        if ssu_res is not None:
            if ssu_res[0] == "moved":
                _, Xn, inv_s, qual_s, new_st, ust = ssu_res
                st.update(ust)
                M = _S["mesh"]
                r, cache = _post(Xn, M["conn_gmsh"], M["fn"], M["fid_keys"], M["fid_vals"], job, same_conn=True,
                                 prev_cache=_S["cache"], inv_qual=(inv_s, qual_s), repeatable=True, note="stepped axial scale", cold_stages=st,
                                 conn_is_ccx=bool(M.get("conn_is_ccx")))
                if _keep_moved(r, cache, Xn, shape, stepped=new_st, qual=qual_s): return r, ""
            else:
                skind, C = ssu_res
                st.update(C.get("stages") or {})
                return _take(C, shape, job, size, st, "stepped " + skind, True, C.get("qual"), need_keys=False), ""

    # Fast path for swept-prism extrusions (axial scale keeping connectivity, cached-cap re-extrude, or prism topo)
    prev_prism = (_S["mesh"] or {}).get("prism")
    if prev_prism is not None and not (_S["split"] or _S["local"]):
        try:
            su_res = sw.try_sweep_update(prev_prism, _S["mesh"], shape, size, _S["curv"])
        except Exception:
            su_res = None
        if su_res is not None:
            if su_res[0] == "moved":
                _, Xn, inv_s, qual_s, new_p, ust = su_res
                st.update(ust)
                M = _S["mesh"]
                r, cache = _post(Xn, M["conn_gmsh"], M["fn"], M["fid_keys"], M["fid_vals"], job, same_conn=True,
                                 prev_cache=_S["cache"], inv_qual=(inv_s, qual_s), repeatable=True, note="prism axial scale", cold_stages=st)
                if _keep_moved(r, cache, Xn, shape, prism=new_p, qual=qual_s): return r, ""
            else:
                skind, C = su_res
                st.update(C.get("stages") or {})
                return _take(C, shape, job, size, st, "prism " + skind, True, C.get("qual")), ""

    if _S["anchor"] is None and _S.get("anchor_lazy") is not None:
        _lazy_anchor(size)
    if _S["anchor"] is not None and _S["mesh"] is not None:
        Xn = None; t = pc()
        try:
            Xn, reason, info = mv.try_move(_S["anchor"], shape, size)
        except Exception as ex:
            Xn, reason, info = None, f"move failed ({type(ex).__name__}: {ex})"[:120], {}
        fm = (info or {}).get("face_map")
        if _S["post"] is None and fm is not None and not np.array_equal(fm, np.arange(len(fm))):  # the kept mesh carries the old face numbers, and the caller reads the new ones
            Xn, reason, info = None, "the faces of the new shape come in another order", {}
        st["move"] = pc() - t
        Xn_qmean_cand = None
        if Xn is not None:  # the limits for a kept mesh (q_mean 0.8 x ref, q_min min(0.15, 0.6 x ref)) taken against the last new mesh, with a small margin
            try:
                prep = _S["anchor"].get("_prep") or {}; q0m, q0n = prep.get("q0_mean"), prep.get("q0_min"); qm, qn = info.get("q_mean"), info.get("q_min")
                if q0m and qm is not None and qm < 0.88 * q0m:
                    Xn_qmean_cand = Xn
                    Xn, reason = None, f"moved q_mean {qm:.3f} < 0.88 x {q0m:.3f}"
                elif qn is not None and qn < min(0.15, 0.6 * q0n if q0n else 0.15): Xn, reason = None, f"moved q_min {qn:.3f} too low (new mesh {q0n})"
            except Exception: pass
        if Xn is None and Xn_qmean_cand is None and isinstance(info, dict) and info.get("X_moved") is not None:
            Xn_qmean_cand = info["X_moved"]
        if Xn is not None:
            M = _S["mesh"]
            try:
                iq = (info["inv"], info["qual"]) if info.get("inv") is not None and info.get("qual") is not None else None
                r, cache = _post(Xn, M["conn_gmsh"], M["fn"], M["fid_keys"], M["fid_vals"], job, same_conn=True,
                                 prev_cache=_S["cache"], inv_qual=iq, repeatable=M["repeatable"], note="moved", cold_stages=st)
                if _keep_moved(r, cache, Xn, shape, **({"qual": info["qual"]} if info.get("qual") is not None else {})): return r, ""
                reason = "the moved mesh's numbering changed in the post step"
            except Exception as ex:
                reason = f"post of the moved mesh failed ({type(ex).__name__}: {ex})"[:120]
        if Xn is None and Xn_qmean_cand is not None and not (_S["split"] or _S["local"]) and os.environ.get("FM_LAYER", "1") != "0":
            try:
                L = _S["ly"].try_stretch_bisect(_S["anchor"], Xn_qmean_cand, info, size)
            except Exception:
                L = None
            if L is not None:
                st.update(L["stages"])
                r, cache = _post(L["X"], L["conn_gmsh"], L["fn"], L["fid_keys"], L["fid_vals"], dict(job, kind="cold"),
                                 same_conn=False, prev_cache=None, inv_qual=(L["inv"], L["qual"]), repeatable=True, note=L["note"], cold_stages=st)
                r["same_conn"] = False; r["changed"] = L["changed"]; r["repeatable"] = True
                n_mesh = len(L["X"])
                try:
                    _S["anchor"] = mv.build_move_anchor(shape, np.asarray(r["X"])[:n_mesh], L["conn_gmsh"], L["fn"], size,
                                                        qual0=L["qual"], edge_pairs=L["edge_pairs"], n4=L["n4"], face_tris=L["face_tris"])
                except Exception:
                    _S["anchor"] = None
                _S["mesh"] = {"conn_gmsh": L["conn_gmsh"], "fn": L["fn"], "fid_keys": L["fid_keys"], "fid_vals": L["fid_vals"], "repeatable": True,
                              "conn_out": r["conn"], "n_out": len(r["X"]), "X": np.asarray(r["X"])[:n_mesh], "shape": shape, "face_bb": None,
                              "topo_ok": bool(r["conn"].shape == L["conn_gmsh"].shape and np.array_equal(r["conn"], L["conn_gmsh"][:, kn.GMSH2CCX]))}
                _S["cache"] = cache
                return r, ""
        if Xn is None and "count changed" in reason and not (_S["split"] or _S["local"]) and len(_S["mesh"]["conn_gmsh"]) >= _S["topo_min"]:
            # new faces: local cavity remesh. Not under 20k elements: there a new mesh takes 50 to 100 ms and the local one 200 ms with fewer nodes than a new mesh has
            t = pc()
            try: r, why = _topo(shape, job, size, st)
            except Exception as ex: r, why = None, f"{type(ex).__name__}: {ex}"[:120]
            if r is not None:
                r["stages"]["topo"] = pc() - t - r["stages"].get("post_all", 0.0); r["stages"].pop("post_all", None)
                _drop(); return r, ""
            reason = "local remesh rejected (" + str(why) + ")"
    return None, reason


def _keep_moved(r, cache, Xn, shape, **new):
    """The moved mesh becomes the kept one, unless the post step changed its numbering. -> whether it did."""
    M = _S["mesh"]; pv = M.get("conn_out")
    if pv is None or r["conn"].shape != pv.shape or not (r["conn"] is pv or np.array_equal(r["conn"], pv)) or len(r["X"]) != M["n_out"]: return False
    _S["cache"] = cache; M.update(X=np.asarray(r["X"])[:len(Xn)], shape=shape, face_bb=None, **new)
    return True


def _new(shape, job, size, st, reason):
    _drop()
    C = _mesh_shape(shape, size, _S["split"], [(w, s * size) for w, s in _S["local"]])
    st.update(C.get("stages") or {})
    tag_note = "prism sweep" if C.get("prism") else ("stepped sweep" if C.get("stepped") else "new mesh")
    q0 = C.get("qual") if os.environ.get("FM_QUAL0", "1") != "0" else None  # the new mesh's quality when the mesher has it: one quality pass less in the first move
    return _take(C, shape, job, size, st, tag_note + (": " + reason if reason else ""), bool(C.get("repeatable", False)),
                 q0 if q0 is not None and len(q0) == len(C["conn_gmsh"]) else None, n_surf=int(C.get("n_surf") or 0))


def _take(C, shape, job, size, st, note, rep, qual0, n_surf=0, need_keys=True):
    """The post step of the new mesh C, which becomes the kept one. -> result"""
    kn = _S["kn"]
    r, cache = _post(C["X"], C["conn_gmsh"], C["fn"], C["fid_keys"], C["fid_vals"], dict(job, kind="cold"), same_conn=False,
                     prev_cache=None, repeatable=rep, note=note, cold_stages=st, conformal=bool(C.get("conformal")),
                     conn_ccx_pre=C.get("conn_ccx"), bf_pre=C.get("bf_pre"), n_surf=n_surf)
    r["same_conn"] = False
    n_mesh = len(C["X"])
    try:
        _S["anchor"] = None if _want_lazy(C) else _S["mv"].build_move_anchor(shape, np.asarray(r["X"])[:n_mesh], C["conn_gmsh"], C["fn"], size, qual0=qual0,
                                                                             edge_pairs=C.get("edge_pairs"), n4=C.get("n4"), face_tris=C.get("face_tris"))
    except Exception:
        _S["anchor"] = None
    _S["mesh"] = {"conn_gmsh": C["conn_gmsh"], "fn": C["fn"], "fid_keys": C["fid_keys"], "fid_vals": C["fid_vals"], "repeatable": rep,
                  "conn_out": r["conn"], "n_out": len(r["X"]), "X": np.asarray(r["X"])[:n_mesh], "shape": shape, "face_bb": C.get("face_bb"),
                  "prism": C.get("prism"), "stepped": C.get("stepped"), "qual": C.get("qual"),
                  "topo_ok": (C.get("fid_keys") is not None or not need_keys) and bool(r["conn"].shape == C["conn_gmsh"].shape and (C.get("conn_ccx") is r["conn"] or np.array_equal(r["conn"], C["conn_gmsh"][:, kn.GMSH2CCX])))}
    _S["cache"] = cache
    _keep_ccx_only(C, cache)
    return r


def _keep_ccx_only(C, cache):
    """Stepped sweeps: keep one connectivity copy (the CalculiX-order output) in the warm state instead of two. The gmsh-order
    copy and the move anchor are rebuilt from it only if a later step leaves the stepped fast path (_lazy_anchor)."""
    if not _want_lazy(C):
        return
    M = _S["mesh"]
    _S["anchor_lazy"] = {"fn": C["fn"], "edge_pairs": C.get("edge_pairs"), "n4": C.get("n4"), "face_tris": C.get("face_tris")}
    cc = M["conn_out"]
    if M.get("topo_ok") and cache is not None and cache.get("conn_ccx") is cc:
        M["conn_gmsh"] = cc; M["conn_is_ccx"] = True


def _want_lazy(C):
    return bool(C.get("stepped")) and os.environ.get("FM_CCX_ONLY", "1") != "0"


def _lazy_anchor(size):
    """Gmsh-order connectivity and move anchor for a warm state that _keep_ccx_only slimmed down."""
    M, L = _S["mesh"], _S.get("anchor_lazy")
    if M is None or L is None:
        return
    _S["anchor_lazy"] = None
    if M.get("conn_is_ccx"):
        M["conn_gmsh"] = np.ascontiguousarray(M["conn_gmsh"][:, _S["kn"].GMSH2CCX]); M["conn_is_ccx"] = False
    q0 = M.get("qual")
    try:
        _S["anchor"] = _S["mv"].build_move_anchor(M["shape"], M["X"], M["conn_gmsh"], L["fn"], size,
                                            qual0=(q0 if q0 is not None and len(q0) == len(M["conn_gmsh"]) else None),
                                            edge_pairs=L["edge_pairs"], n4=L["n4"], face_tris=L["face_tris"])
        sp = M.get("stepped") or {}
        if sp.get("q0_mean"):  # M["X"] may already have moved: the quality limits stay relative to the last new mesh, so they cannot compound
            _S["anchor"]["q_ref"] = (float(sp["q0_min"]), float(sp["q0_mean"]))
    except Exception:
        _S["anchor"] = None


def _topo(shape, job, size, st):
    """Extra faces on a kept body: topo_fast.try_topo on the last mesh, then the regions hand-over (fid_keys, fid_vals, fn)
    in the new numbering and post_fast. -> (result, "") or (None, why)."""
    pc = time.perf_counter; M = _S["mesh"]; tp, kn = _S["tp"], _S["kn"]
    if not M.get("topo_ok") or M.get("X") is None or M.get("shape") is None: return None, "no usable previous mesh"
    prep = (_S["anchor"] or {}).get("_prep") or {}; q0m, q0n = prep.get("q0_mean"), prep.get("q0_min")
    kw = {k: float(v) for k, v in (kv.split("=") for kv in os.environ.get("FM_TOPO_KW", "").split(",") if "=" in kv)}  # A/B switch: margin, max_share, refill
    R = tp.try_topo({"X": M["X"], "conn": M["conn_out"], "shape": M["shape"], "q_min": q0n}, shape, size, curv=_S["curv"], **kw)
    if R is None: return None, tp.try_topo.last_reject
    X = R["X"]; cg = kn.copy_gmsh_to_ccx(R["conn"]); o2n = R["node_old2new"]; f2 = np.asarray(R["face_old2new"], dtype=np.int64)
    nz = f2[f2 > 0]
    if len(np.unique(nz)) != len(nz): return None, "two previous faces match one new face"
    ok = np.asarray(M["fid_keys"], dtype=np.int64); ov = np.asarray(M["fid_vals"], dtype=np.int64); mk = (1 << 21) - 1
    if len(X) > mk or ov.max() > len(f2): return None, "face table out of range"
    tri = o2n[np.stack([ok >> 42, (ok >> 21) & mk, ok & mk], axis=1)]; kp = (tri >= 0).all(axis=1)
    kv = f2[ov[kp] - 1]
    pos = np.minimum(np.searchsorted(ok, kn.pack_face_keys(R["mod_surf_old"])), len(ok) - 1)
    mv_ = f2[ov[pos] - 1]
    if (kv == 0).any() or (mv_ == 0).any() or (ok[pos] != kn.pack_face_keys(R["mod_surf_old"])).any(): return None, "a kept boundary triangle lies on a face with no match"
    keys = np.concatenate([kn.pack_face_keys(tri[kp]), kn.pack_face_keys(R["mod_surf_tris"]), kn.pack_face_keys(R["new_surf_tris"])])
    vals = np.concatenate([kv, mv_, np.asarray(R["new_surf_fid"], dtype=np.int64)])
    keys, ui = np.unique(keys[::-1], return_index=True); vals = vals[::-1][ui]  # a remeshed triangle wins over a stale kept key
    fn = {}
    for f, nodes in M["fn"].items():
        nf = int(f2[int(f) - 1]) if 0 < int(f) <= len(f2) else 0
        if nf:
            m = o2n[np.asarray(nodes if not isinstance(nodes, (set, frozenset)) else sorted(nodes), dtype=np.int64)]
            fn[nf] = m[m >= 0]
    nk = int(R["n_kept_elems"]); cn = cg[nk:]
    bf_el, bf_k, bf_c3 = kn.boundary_faces(np.ascontiguousarray(cn[:, :4]), len(X))
    kb = kn.pack_face_keys(bf_c3); p2 = np.minimum(np.searchsorted(keys, kb), len(keys) - 1); hit = keys[p2] == kb
    fb = vals[p2[hit]]; nb = np.concatenate([bf_c3[hit], cn[bf_el[hit][:, None], kn.FMID_GMSH[bf_k[hit]]]], axis=1)
    for f in np.unique(fb):
        add = nb[fb == f].ravel(); old = fn.get(int(f))
        fn[int(f)] = np.unique(add if old is None else np.concatenate([old, add]))
    prev_q = M.get("qual")
    keep_el_idx = R.get("kept_elem_idx")
    q_new = R.get("q_new")
    if prev_q is not None and keep_el_idx is not None and len(prev_q) > 0 and (len(keep_el_idx) == 0 or int(keep_el_idx.max()) < len(prev_q)):
        inv = np.zeros(len(cg), dtype=bool)
        q = np.empty(len(cg), dtype=np.float64)
        q[:nk] = prev_q[keep_el_idx]
        if nk < len(cg):
            if q_new is not None and len(q_new) == len(cg) - nk:
                q[nk:] = q_new
            else:
                inv_n, q_n = kn.inverted_and_quality(X, np.ascontiguousarray(cn), want_quality=True)
                inv[nk:] = inv_n
                q[nk:] = q_n
    else:
        inv, q = kn.inverted_and_quality(X, cg, want_quality=True)
    qlim = min(0.15, 0.6 * q0n if q0n else 0.15)  # kept elements are the last accepted step's (a moved mesh may sit at this limit): no margin on them
    if float(q.min()) < qlim: return None, f"q_min {float(q.min()):.3f} < {qlim:.3f}"
    if nk < len(q) and float(q[nk:].min()) < 1.03 * qlim: return None, f"new q_min {float(q[nk:].min()):.3f} < {1.03 * qlim:.3f}"
    if q0m and float(q.mean()) < 0.97 * q0m: return None, f"q_mean {float(q.mean()):.3f} < 0.97 x {q0m:.3f}"
    t = pc()
    sm_topo = None
    if len(keys):
        sm_topo = np.zeros(len(X), dtype=np.uint8)
        sm_topo[keys >> 42] = 1
        sm_topo[(keys >> 21) & mk] = 1
        sm_topo[keys & mk] = 1
    rep = bool(M["repeatable"])
    r, _ = _post(X, cg, fn, keys, vals.astype(np.int32), dict(job, kind="cold"), same_conn=False, prev_cache=None,
                 inv_qual=(inv, q), repeatable=rep, note="local remesh around the new faces (margin %s)" % R["stages"].get("margin"),
                 cold_stages=st, conformal=True, conn_ccx_pre=R["conn"], surf_mask=sm_topo)
    r["same_conn"] = False; r["changed"] = {k: float(v) for k, v in R["changed"].items()}; r["repeatable"] = rep
    r["stages"]["post_all"] = pc() - t
    for k, v in (R.get("stages") or {}).items():
        if k not in ("margin", "total"): r["stages"]["tp_" + k] = float(v) * 1e-3
    return r, ""
