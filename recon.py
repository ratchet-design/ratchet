"""Recon: the topology layout (fea/topo/density.json on the topo mesh) -> a manufacturable, analysable Part with the DFM limits built into the geometry.
Usage: python recon.py <part_dir> [--allow-mesh-3d] [--allow-unconverged]
Exit: 0 ok, 2 tool failure, 5 invalid input (no topo result, mesh does not match density.json, no setup),
  6 refused: mesh_3d (a faceted, uneditable solid) for a process that is not additive (nothing is written); --allow-mesh-3d overrides,
  7 refused: the layout's keep/bc/load regions sit in more than one disconnected shell (nothing is silently dropped), or topo.py stopped at max_iter
    without converging (nothing is written; --allow-unconverged overrides).
Any non-zero exit after cad/ was touched puts cad/ back byte for byte (main -> run, restore on SystemExit != 0 or any exception).
profile_2d (setup topology.extrude, or a profile_2d process): densities projected on the sketch plane, iso contour, cutouts made DFM-clean
  (corner radius, slot, web, hole, clearance to keep/bc/load regions and the domain edge), one cyclic sector patterned (or one mirror half),
  base = native sketch + extrude when the mid-thickness section reproduces the domain, else an import of cad/domain.step.
mesh_3d: Taubin-smoothed boundary of the solid set, sewn into a solid (additive only).
cad/part.py (written here) calls build() below with cad/params.json, so the engine and size.py rebuild the same geometry and cad/features.json every run."""
import sys, os, re, json, math, subprocess, datetime, traceback
import oskit  # first: puts the environment's DLL folders on PATH, or numpy's BLAS/LAPACK dies (oskit.fix_dll_path)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
from contract import KNOBS, PART_PY, TOPO_LAYOUT_LINE, log_line, splice_report
AX = "xyz"
v3 = lambda V: np.array([V.X, V.Y, V.Z], float)

# ---------------------------------------------------------------- part side: cad/part.py -> build(P), cwd = cad/
def build(P, cad="."):
    Z = np.load(os.path.join(cad, "recon.npz")); M = json.loads(str(Z["meta"]))
    P = {**M["params"], **P}
    if M["mode"] == "mesh_3d": part, ir, info = mesh_solid(Z, M, P)
    else: ir, info = profile_ir(Z, M, P); part = solid(ir, cad)
    ir["engine_step"] = "cad/part.step"
    json.dump(ir, open(os.path.join(cad, "features.json"), "w", encoding="utf-8"), indent=1)
    import export
    vol = export.volume_of(part)
    rj = os.path.join(cad, "..", "recon.json"); R = json.load(open(rj, encoding="utf-8")) if os.path.exists(rj) else {}
    R.update(info, params=P, warnings=M["warnings"] + info["warnings"], volume_fraction=vol / M["domain_volume_mm3"], volume_mm3=vol,
             mass_kg=M["rho"] * vol * 1000 if M["rho"] else None, solids=len(part.solids()))
    json.dump(R, open(rj, "w", encoding="utf-8"), indent=1)
    return part

def frame(pl):  # sketch plane -> origin, x_dir, y_dir (= normal x x_dir), normal
    import export
    return tuple(np.array(v, float) for v in export.frame(pl))

def loop_pts(loop):  # closed polyline (u, v) of one IR loop, for shapely
    import export
    out = []
    for s in loop:
        k = s["kind"]
        if k == "line": out.append(s["p0"])
        elif k == "spline":  # sampled on the curve itself: between few points the chords leave the curve by millimetres
            from build123d import Edge, PositionMode, Vector
            e = Edge.make_spline([Vector(*p) for p in s["points"]], periodic=bool(s.get("closed")))
            m = max(72, 4 * len(s["points"]))
            out += [[p.X, p.Y] for p in (e.position_at(i / m, position_mode=PositionMode.PARAMETER) for i in range(m + (0 if s.get("closed") else 1)))]
        elif k == "circle": out += [[s["center"][0] + s["r"] * math.cos(t), s["center"][1] + s["r"] * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 73)[:-1]]
        else:
            r, a0, sw, _ = export.arc_geo(s); m = max(2, int(abs(sw) / (math.pi / 36)) + 1)
            out += [[s["center"][0] + r * math.cos(a0 + sw * i / m), s["center"][1] + r * math.sin(a0 + sw * i / m)] for i in range(m)]
    return out

def loop_depths(loops):  # nesting depth of each loop: 0 = outer material, 1 = hole, 2 = island inside hole, ...
    from shapely.geometry import Polygon, Point
    pg = [Polygon(loop_pts(l)).buffer(0) for l in loops]; p0 = [Point(loop_pts(l)[0]) for l in loops]
    return [sum(pg[j].contains(p0[i]) for j in range(len(pg)) if j != i) for i in range(len(pg))]

def sketch_faces(nd, shift=0.0):  # IR sketch -> ([(build123d Face, depth)], normal, origin)
    import export
    o, _, _, n = frame(nd["plane"])
    return list(zip(export.sketch_faces(nd, shift), loop_depths(nd["loops"]))), n, o

def cut_done(before, after, sk, n, o, tool=None):  # False if a cutout of sketch sk still has material at a probe point that was material before the cut (OCC can drop a cut whose spline seam is bad, loop-16)
    from shapely.geometry import Polygon, Point
    from build123d import Vector
    pg, dp = [Polygon(loop_pts(l)).buffer(0) for l in sk["loops"]], loop_depths(sk["loops"]); _, xd, yd, _ = frame(sk["plane"])
    along = lambda pts: [float(np.dot(n, p) - np.dot(n, o)) for p in pts]
    bb = before.bounding_box(); d = along([(x, y, z) for x in (bb.min.X, bb.max.X) for y in (bb.min.Y, bb.max.Y) for z in (bb.min.Z, bb.max.Z)])
    lo, hi = min(d), max(d)
    if tool is not None:  # a blind cut may stop short of the body's middle: probe only where the tool reaches
        t = along([(v.X, v.Y, v.Z) for v in tool.vertices()]); lo, hi = max(lo, min(t)), min(hi, max(t))
    if lo >= hi: return True
    off = (lo + hi) / 2  # probe halfway through what the cut and the body share, along the sketch normal
    for i, g in enumerate(pg):
        if dp[i] % 2: continue
        for j, h in enumerate(pg):
            if dp[j] == dp[i] + 1 and g.contains(h): g = g.difference(h)
        x0, y0, x1, y1 = g.bounds
        for k in range(49):
            q = Point(x0 + (x1 - x0) * (k % 7 + 0.5) / 7, y0 + (y1 - y0) * (k // 7 + 0.5) / 7)
            if g.buffer(-0.3).contains(q):
                P = Vector(*(np.array(o) + q.x * xd + q.y * yd + off * np.array(n)))
                if before.is_inside(P) and after.is_inside(P): return False
    return True

def fuzzy_cut(a, b, fz=1e-3):  # OCC silently drops a cut of an extruded many-knot periodic B-spline at some seam positions (loop-16: 5 of 25 seams, 678 knots; no seam rule predicts them); a fuzzy tolerance of 1e-3 mm cut it at every one
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from build123d import Shape
    try: from OCP.OCP.collections import List_TopoDS_Shape as LS
    except ImportError: from OCP.collections import List_TopoDS_Shape as LS
    op, A, B = BRepAlgoAPI_Cut(), LS(), LS(); A.Append(a.wrapped); B.Append(b.wrapped); op.SetArguments(A); op.SetTools(B); op.SetFuzzyValue(fz); op.Build()
    return Shape.cast(op.Shape()) if op.IsDone() else a.cut(b)

def solid(ir, cad=".", picked=None):  # the Feature IR as built geometry: delegates to export.rebuild with fuzzy/seam retry for cuts
    import export
    def retry(before, after, tool, sk, n, o):
        if cut_done(before, after, sk, n, o, tool): return True, after
        after = fuzzy_cut(before, tool)
        return cut_done(before, after, sk, n, o, tool), after
    try: return export.rebuild(ir, base_dir=os.path.join(cad, ".."), cut_retry=retry, picked=picked)
    except export.Bad as e: raise ValueError(str(e)) from e

def sym_ops(M):  # 2D maps of the symmetry: rotations (k = 1..n-1) and in-plane mirrors
    from shapely import affinity
    c, f = M["cyclic"], []
    if c: f += [lambda g, k=k: affinity.rotate(g, 2 * math.pi * k / c["n"], origin=tuple(c["center"]), use_radians=True) for k in range(1, c["n"])]
    for m in M["mirror"]:
        f.append(lambda g, m=m: affinity.scale(g, -1, 1, origin=(m["at"], 0)) if m["i"] == 0 else affinity.scale(g, 1, -1, origin=(0, m["at"])))
    return f

def parts_of(g): return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 1e-9]

def profile_ir(Z, M, P):
    import shapely
    from shapely import affinity
    from shapely.geometry import Polygon, box
    from shapely.ops import polylabel
    L, dropped, applied, warn = M["limits"], [], [], []
    ax = M.get("uw") or "uw"; fmt = lambda p: f"({ax[0]}={p.x:.1f}, {ax[1]}={p.y:.1f})"  # sketch (u, w) named by model axis
    iso, web = float(P["iso"]), max(float(P["web_mm"]), L["min_web_mm"])
    rc = max(float(P["corner_r_mm"]), L["inside_corner_r_mm"] or 0); ro = max(rc, (L.get("min_slot_mm") or 0) / 2, 1e-3)
    hole = L.get("min_hole_d_mm") or 0
    D, K = shapely.from_wkb(Z["D"].tobytes()), shapely.from_wkb(Z["K"].tobytes()); syms = sym_ops(M)
    # allowed region: web clear of keep/bc/load elements, made exactly symmetric. A cutout may break out through the domain edge where the
    # layout is void there (an open notch, so no web at all); the band of 2 ro + 0.5 outside D lets the cut tool cross the edge cleanly
    s = min(max(0.4 * min(ro, web), 0.4), M["ms"] / 2)  # chord sag on an arc of radius r is s^2 / 8r = 0.02 r
    ro_b, web_b = 1.08 * ro, max(1.05 * web, web + 0.3 * s)  # built over the limits, so the periodic B-spline through the resampled points stays above them
    Kb = K.buffer(web_b)
    A = D.buffer(2 * ro_b + 0.5).difference(Kb)
    for f in syms: A = A.intersection(f(A))
    gu, gw, F = Z["gu"], Z["gw"], Z["F"]
    V = iso_region(gu, gw, F, float(min(F.min(), iso)) - 1, iso)
    raw = parts_of(V.intersection(D)); C = V.intersection(D).intersection(A)
    # material thinner than web: a bridge between two thick regions is on the load path, so it is thickened to web (both cutouts shrink by
    # (web - t) / 2); a dangling sliver (a tip where a cutout meets the edge, a peninsula) carries nothing and is cut away
    Mt = D.difference(C); thick = Mt.buffer(-0.5 * web_b).buffer(0.5 * web_b); grow, cut_away = [], []
    for g in parts_of(Mt.difference(thick.buffer(0.01 * web))):  # the 0.01 web skips numerical hairlines of the opening
        if g.distance(C) > 1e-6: continue
        if len(parts_of(g.buffer(0.05 * web).intersection(thick))) >= 2: grow.append(g)
        elif g.distance(D.boundary) < 1e-6 or g.length > 6 * web: cut_away.append(g)  # tips at the edge, long peninsulas; corner slivers stay (convex is fine)
    C = C.union(shapely.unary_union(cut_away)).difference(shapely.unary_union([g.buffer(max(web_b - 2 * g.area / g.length, 0) / 2 + 0.02 * web) for g in grow]))
    cs, out, pinch = parts_of(C), [], 0  # pinch points between two cutouts (corner to corner), which the opening test misses: both shrink by half the shortfall
    for i, c in enumerate(cs):
        for j, o in enumerate(cs):
            if i != j and (d := cs[i].distance(o)) < web_b: c = c.difference(o.buffer((web_b + d) / 2)); pinch += 1
        out.append(c)
    C = shapely.unary_union(out)
    C = C.union(C.intersection(D.boundary.buffer(0.05)).buffer(2 * ro_b + 0.5).difference(D)).intersection(A)  # carry notch mouths through the edge
    # a notch wall leaves the uncut domain edge square for web_b + 1.5 s (spline sag plus smooth_ring's reach at the corner below): a wall that leans,
    # hugs a round keepout or undercuts leaves a lip under the edge face that dfm's inward min_wall ray grazes (loop-01 topo 0.134 mm beside ZB6, loop-05 0.04 / 0.79 mm at a mouth)
    # ponytail: 1.5 s is empirical (1 s left loop-05 at 0.79 mm, 2 s tapered a loop-01 mouth under a fillet to 0.08 mm); a mouth whose real face sits inside D can still graze
    C = C.difference(shapely.line_merge(D.boundary.difference(C.buffer(1e-3))).buffer(web_b + 1.5 * s, cap_style="flat"))
    # opening by ro: every cutout corner (= concave material corner) gets radius >= ro, slots narrower than 2 ro vanish
    C = C.buffer(-ro_b, quad_segs=32).buffer(ro_b, quad_segs=32)
    cuts = []
    for g in parts_of(C):
        if g.intersection(D).area < 1e-3: continue  # only the outside band left
        isl = [r for r in g.interiors if Polygon(r).intersects(Kb)]
        if len(isl) < len(g.interiors): dropped.append({"what": f"{len(g.interiors) - len(isl)} floating island(s) inside a cutout near {fmt(g.centroid)}", "why": "not connected to the part: filled in as cutout"})
        if isl: warn.append(f"a keep/bc/load region near {fmt(g.centroid)} is surrounded by a cutout (disconnected material)")
        g = Polygon(g.exterior, isl)
        r_in = g.exterior.distance(polylabel(g, 0.05)) if not isl else ro
        if 2 * r_in < hole * 0.999: dropped.append({"what": f"cutout at {fmt(g.centroid)}, inscribed d {2 * r_in:.2f} mm", "why": f"smaller than min_hole_d_mm {hole}"}); continue
        cuts.append(g)
    for g in raw:  # layout voids that left no cutout
        if not any(g.intersects(c) for c in cuts):
            dropped.append({"what": f"layout void at {fmt(g.centroid)}, {g.area:.1f} mm2", "why": f"within {web:g} mm of a keep/bc/load region, or narrower than 2 x {ro:g} mm (slot/corner radius)"})
    # exact symmetry: one sector (or one mirror half) is the seed, the rest are copies
    cyc, mir = M["cyclic"], M["mirror"]
    if cyc:
        sec, c0 = 2 * math.pi / cyc["n"], cyc["center"]
        seeds, ctr_cuts, used = [], [], set()  # orbit-based selection: immune to boundary wrap at theta = 0 / sec
        for i, g in enumerate(cuts):
            if i in used: continue
            if math.hypot(g.centroid.x - c0[0], g.centroid.y - c0[1]) < 1e-3 * M["ms"]:
                ctr_cuts.append(g); used.add(i); continue
            orb = [i]
            for k in range(1, cyc["n"]):
                rot = affinity.rotate(g, sec * k, origin=tuple(c0), use_radians=True)
                for j, o in enumerate(cuts):
                    if j not in used and j not in orb and rot.intersection(o).area > 0.5 * min(rot.area, o.area):
                        orb.append(j)
            used.update(orb)
            seeds.append(min((cuts[j] for j in orb), key=lambda p: math.atan2(p.centroid.y - c0[1], p.centroid.x - c0[0]) % (2 * math.pi)))
        groups = [("cut", seeds, {"type": "circular_pattern", "axis": {"origin": cyc["center3"], "dir": cyc["dir3"]}, "n": cyc["n"]}), ("cutc", ctr_cuts, None)]
        final = [affinity.rotate(g, sec * k, origin=tuple(c0), use_radians=True) for k in range(cyc["n"]) for g in seeds] + ctr_cuts
    elif len(mir) == 1:
        m = mir[0]; b0 = D.bounds; big = 4 * max(b0[2] - b0[0], b0[3] - b0[1], abs(b0[0] - m["at"]), abs(b0[2] - m["at"]), abs(b0[1] - m["at"]), abs(b0[3] - m["at"]), 1.0)
        H = box(m["at"], min(b0[1], m["at"]) - big, max(b0[2], m["at"]) + big, max(b0[3], m["at"]) + big) if m["i"] == 0 else box(min(b0[0], m["at"]) - big, m["at"], max(b0[2], m["at"]) + big, max(b0[3], m["at"]) + big)
        side = lambda g: (g.centroid.x if m["i"] == 0 else g.centroid.y) - m["at"]; tol = 1e-3 * ro
        seeds = [g for g in cuts if side(g) > tol and not g.intersects(H.boundary)]
        mids = [p_ for g in cuts if g.intersects(H.boundary) for p_ in parts_of(g.intersection(H).union(syms[0](g.intersection(H))).buffer(0))]
        groups = [("cutm", seeds, {"type": "mirror", "plane": {"origin": m["origin3"], "normal": m["normal3"]}}), ("cut", mids, None)]
        final = seeds + [syms[0](g) for g in seeds] + mids
    else:
        groups, final = [("cut", cuts, None)], cuts
    U = shapely.unary_union(final)
    if abs(U.area - sum(g.area for g in final)) > 1e-6 * max(U.area, 1): warn.append("patterned cutouts overlap their copies (the seed sector is too wide)")
    # Feature IR: base + one cut sketch per group, closed splines through points resampled along each cutout
    ring = lambda g: cut_ring(g, D, rc, s)  # no cutout wall hugs the domain edge (slivers)
    nodes = [dict(n) for n in M["base_nodes"]]
    seed_rings, fp = [], []
    for gid, gs, pat in groups:
        if not gs: continue
        loops_ir, ps = [], []
        for g in gs:
            re_ = ring(g); ri_ = [smooth_ring(Polygon(h_), 0, s) for h_ in g.interiors]  # inner ring is a solid island: do not relax inward into Kb
            seed_rings.append(re_)
            loops_ir.append([{"kind": "spline", "points": re_, "closed": True}])
            for r_ in ri_: loops_ir.append([{"kind": "spline", "points": r_, "closed": True}])
            ps.append(Polygon(re_, ri_))
        nodes += [{"id": f"sk_{gid}", "type": "sketch", "plane": M["plane"], "loops": loops_ir},
                  {"id": gid, "type": "extrude", "sketch": f"sk_{gid}", "op": "cut", "end": "through_all", "both": True}]
        if pat: nodes.append({"id": f"{pat['type']}_{gid}", "seed": gid, **pat})
        if pat and pat["type"] == "circular_pattern":
            fp += [affinity.rotate(p_, sec * k, origin=tuple(c0), use_radians=True) for k in range(cyc["n"]) for p_ in ps]
        elif pat and pat["type"] == "mirror":
            fp += ps + [syms[0](p_) for p_ in ps]
        else:
            fp += ps
    mat_fin = D.difference(shapely.unary_union(fp)) if fp else D
    held_c = sum(p.intersects(K) for p in parts_of(mat_fin)) if not K.is_empty else 1
    dom_held_c = sum(p.intersects(K) for p in parts_of(D)) if not K.is_empty else 1
    # what the geometry now guarantees, measured on the final cutouts (actual OCC periodic spline curvature on the seeds)
    meas = {"min_web_mm": None, "min_corner_r_mm": None, "min_hole_d_mm": None}
    if fp:
        notch = [not D.contains(p) for p in fp]; meas["notches"] = sum(notch)  # notches open to the edge have no web to it
        dists = ([p.distance(K) for p in fp] if not K.is_empty else []) + [p.distance(D.boundary) for p, o in zip(fp, notch) if not o] + [fp[i].distance(fp[j]) for i in range(len(fp)) for j in range(i + 1, len(fp))]
        meas["min_web_mm"] = round(min(dists), 3) if dists else None
        meas["min_corner_r_mm"] = round(min(corner_r_in(r_, D) for r_ in seed_rings), 3)
        # a hole is a closed cutout; a notch open through the domain edge is no hole, its inscribed size is reported apart
        ins = [round(2 * p.exterior.distance(polylabel(p, 0.05)), 3) for p in fp]
        meas["min_hole_d_mm"] = min((d_ for d_, o in zip(ins, notch) if not o), default=None)
        if any(notch): meas["min_notch_inscribed_mm"] = min(d_ for d_, o in zip(ins, notch) if o)
        if meas["min_web_mm"] is not None and meas["min_web_mm"] < 0.98 * web: warn.append(f"measured web {meas['min_web_mm']} mm is under {web:g} mm")
        if meas["min_corner_r_mm"] < 0.98 * rc: warn.append(f"measured cutout corner radius {meas['min_corner_r_mm']} mm is under {rc:g} mm")
        if (dr := L.get("corner_r_depth_ratio")) and (t := L.get("thickness_mm")) and meas["min_corner_r_mm"] < 0.98 * dr * t / 2:  # through cutouts: a cutter reaching t (or t/2 from both sides) needs r >= ratio x reach
            warn.append(f"cutout corner radius {meas['min_corner_r_mm']} mm is under corner_r_depth_ratio {dr:.3g} x depth for {t:g} mm deep through cutouts: {dr * t:.3g} mm cut from one side, {dr * t / 2:.3g} mm from both; raise corner_r_mm or accept a long-reach cutter")
    applied += [{"rule": "inside_corner_r_mm", "limit": rc, "how": f"opening of every cutout by {ro:g} mm: all cutout corners (concave material corners) rounded", "measured": meas["min_corner_r_mm"]},
                {"rule": "min_slot_mm", "limit": L.get("min_slot_mm"), "how": f"the same opening removes any cutout narrower than {2 * ro:g} mm"},
                {"rule": "min_web_mm", "limit": web, "how": f"cutouts kept {web:g} mm clear of keep/bc/load elements; material thinner than {web:g} mm: {len(grow)} bridge(s) and {pinch // 2} pinch point(s) thickened (load path), "
                 f"{len(cut_away)} dangling sliver(s) cut away; {meas.get('notches', 0)} cutout(s) open through the domain edge where the layout is void there", "measured": meas["min_web_mm"]},
                {"rule": "min_hole_d_mm", "limit": hole, "how": "cutouts with a smaller inscribed circle dropped", "measured": meas["min_hole_d_mm"]}]
    if cyc: applied.append({"rule": "cyclic symmetry", "how": f"{len(groups[0][1])} seed cutout(s) in one {360 / cyc['n']:g} deg sector, circular pattern x{cyc['n']}"})
    elif len(mir) == 1: applied.append({"rule": "mirror symmetry", "how": f"{len(groups[0][1])} cutout(s) mirrored, {len(groups[1][1])} on the plane made symmetric"})
    return {"version": 1, "units": "mm", "source": "recon", "nodes": nodes}, {"loops": len(final), "seed_loops": sum(len(g[1]) for g in groups), "dropped": dropped, "dfm_applied": applied, "measured": meas, "warnings": warn, "held_components": held_c, "domain_held_components": dom_held_c}

def iso_region(gu, gw, F, lo, hi):  # shapely region where lo <= F < hi (F[i, j] at (gu[i], gw[j])), from contourpy filled contours
    import shapely, contourpy
    pts, offs = contourpy.contour_generator(gu, gw, F.T, fill_type="OuterOffset").filled(lo, hi)
    return shapely.unary_union([shapely.Polygon(p[o[0]:o[1]], [p[o[i]:o[i + 1]] for i in range(1, len(o) - 1)]) for p, o in zip(pts, offs) if o[1] - o[0] > 3]).buffer(0)

def tet_bnd(tets):  # boundary faces (appearing once) of a tet array
    F_all = np.concatenate([tets[:, f] for f in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])])
    _, ix, cnt = np.unique(np.sort(F_all, axis=1), axis=0, return_index=True, return_counts=True)
    return F_all[ix[cnt == 1]]

def keep_2d(ids, xyz, tets, sets, u, w, ms, FK, gu, gw):  # exact 2D keepout on (u, w) covering every keep/bc/load NSET (immune to Gaussian blur erasure and partial-depth dilution)
    import shapely
    from shapely.geometry import Polygon, LineString
    row = lambda a: np.searchsorted(ids, a)
    rFb = row(tet_bnd(tets))  # boundary faces of the solid only (avoids O(N^2) unions of stacked interior faces/edges)
    base = iso_region(gu, gw, FK, 0.5, 2.0)
    if not base.is_empty: shapely.prepare(base)
    parts = [base] if not base.is_empty else []
    eps = max(0.05, 0.05 * ms)
    for nm, ns in sets.items():
        if nm == "EQ_RF" or not len(ns): continue
        pts2 = xyz[row(ns)][:, [u, w]]
        if not base.is_empty and shapely.covers(base, shapely.points(pts2)).all(): continue
        in_n = np.isin(ids, ns); g = []
        rF_use = rFb[in_n[rFb].all(1)]
        if not len(rF_use):  # buried interior keep zone with no faces on the solid boundary: use its own outer tet faces
            sub = tets[in_n[row(tets)].sum(1) >= 3]
            if len(sub):
                rsf = row(tet_bnd(sub)); rF_use = rsf[in_n[rsf].all(1)]
        if len(rF_use):
            tri2 = xyz[rF_use][:, :, [u, w]]
            a2 = 0.5 * np.abs((tri2[:, 1, 0] - tri2[:, 0, 0]) * (tri2[:, 2, 1] - tri2[:, 0, 1]) - (tri2[:, 1, 1] - tri2[:, 0, 1]) * (tri2[:, 2, 0] - tri2[:, 0, 0]))
            if (a2 > 1e-6).any():
                ts = tri2[a2 > 1e-6]
                if not base.is_empty: ts = ts[~shapely.covers(base, shapely.points(ts.mean(1)))]
                if len(ts): g.append(shapely.unary_union([Polygon(t) for t in ts]).buffer(0))
            deg = tri2[a2 <= 1e-6]  # walls parallel to the extrude axis: project to unique 2D segments
            if len(deg):
                segs = np.concatenate([deg[:, [0, 1]], deg[:, [1, 2]], deg[:, [2, 0]]], axis=0)
                segs = segs[np.hypot(segs[:, 1, 0] - segs[:, 0, 0], segs[:, 1, 1] - segs[:, 0, 1]) > 1e-3]
                if len(segs):
                    sw = (segs[:, 0, 0] > segs[:, 1, 0]) | ((segs[:, 0, 0] == segs[:, 1, 0]) & (segs[:, 0, 1] > segs[:, 1, 1]))
                    segs[sw] = segs[sw][:, ::-1]
                    _, ui = np.unique(np.round(segs.reshape(-1, 4) / 0.05).astype(np.int64), axis=0, return_index=True)
                    segs = segs[ui]
                    if not base.is_empty: segs = segs[~shapely.covers(base, shapely.points(segs.mean(1)))]
                    if len(segs): g.append(shapely.unary_union([LineString(s).buffer(eps) for s in segs]).buffer(0))
        rg = shapely.unary_union(g).buffer(0) if g else shapely.Polygon()
        _, ui = np.unique(np.round(pts2 / 0.01).astype(np.int64), axis=0, return_index=True)
        p_u = shapely.points(pts2[ui])
        if not base.is_empty: p_u = p_u[~shapely.covers(base, p_u)]
        if len(p_u) and not rg.is_empty:
            shapely.prepare(rg); p_u = p_u[~shapely.covers(rg, p_u)]
        if len(p_u): rg = rg.union(shapely.unary_union(shapely.buffer(p_u, eps))).buffer(0)
        if not rg.is_empty: parts.append(rg)
    return shapely.unary_union(parts).buffer(0) if parts else shapely.Polygon()


def spline_curv(pts, h=0.1):  # actual OCC periodic B-spline sampled at h (same metric as dfm.py): (min R on convex turns, q, cr, R)
    from build123d import Edge, Vector, Wire
    from OCP.BRepAdaptor import BRepAdaptor_CompCurve
    from OCP.GCPnts import GCPnts_UniformAbscissa
    w = Wire([Edge.make_spline([Vector(0.0, float(p[0]), float(p[1])) for p in pts], periodic=True)])
    cc = BRepAdaptor_CompCurve(w.wrapped); n = max(16, int(math.ceil(w.length / h)))
    ua = GCPnts_UniformAbscissa(cc, n + 1, -1.0)
    q = np.array([(x.Y(), x.Z()) for x in (cc.Value(ua.Parameter(j)) for j in range(1, ua.NbPoints()))])
    p0, p2 = np.roll(q, 1, 0), np.roll(q, -1, 0); d1, d2 = q - p0, p2 - q
    cr = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    R = np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1) * np.linalg.norm(p2 - p0, axis=1) / np.maximum(2 * np.abs(cr), 1e-300)
    return (float(R[cr > 0].min()) if (cr > 0).any() else float("inf")), q, cr, R

def smooth_ring(g, rc, s):  # resample a cutout polygon to a closed periodic B-spline point ring with convex corner radius >= rc
    import shapely
    def sample_relax(poly):
        r = shapely.LineString(shapely.geometry.polygon.orient(poly).exterior.coords); n = max(12, int(r.length / s))
        q = np.array([[p.x, p.y] for p in shapely.line_interpolate_point(r, np.arange(n) * r.length / n)], float)
        # 1 pass of [0.25, 0.5, 0.25] removes the curvature jump where a straight edge meets an arc, preventing cubic-spline overshoot
        q = 0.25 * np.roll(q, 1, 0) + 0.5 * q + 0.25 * np.roll(q, -1, 0)
        if rc <= 0: return q, float("inf")
        best_r, best_q = -1.0, q
        for it in range(12):  # smooth Gaussian weight avoids step-cutoff kinks; track best_q so circular tips never shrink worse
            rmin, sq, cr, R = spline_curv(q)
            if rmin > best_r: best_r, best_q = rmin, q.copy()
            if rmin >= 1.05 * rc or it == 11: break  # margin: dfm.py measures the built Part's corner by a discrete circumradius that reads a few % under the spline's R
            bad_q = sq[(cr > 0) & (R < 1.08 * rc)]
            d2 = np.min(((q[:, None, :] - bad_q[None, :, :]) ** 2).sum(-1), axis=1)
            a_, b_, c_ = np.roll(q, 1, 0), q, np.roll(q, -1, 0)
            vcr = (b_ - a_)[:, 0] * (c_ - b_)[:, 1] - (b_ - a_)[:, 1] * (c_ - b_)[:, 0]
            w = 0.35 * np.exp(-0.5 * d2 / (2.5 * s) ** 2)
            if it < 6:  # first 6 passes move strictly inward (convex vertices only); later passes also damp concave kinks causing spline overshoot
                w = np.where(vcr > 0, w, 0.0)
                if w.max() < 1e-6: w = np.where(vcr > 0, 0.35, 0.0)
            q = (1 - w[:, None]) * q + w[:, None] * (0.5 * (a_ + c_))
        return best_q, best_r

    best_q, best_r = sample_relax(g)
    if rc > 0 and best_r < 1.05 * rc:
        # morphological opening by a larger radius strictly shrinks g (preserving min_web) and widens tight U-tips that Laplacian smoothing shrinks
        for mul in (1.15, 1.25, 1.4):
            ps = parts_of(g.buffer(-mul * rc, quad_segs=32).buffer(mul * rc, quad_segs=32))
            if not ps: break
            q2, r2 = sample_relax(max(ps, key=lambda p: p.area))
            if r2 > best_r: best_q, best_r = q2, r2
            if best_r >= 1.05 * rc: break
    return [[round(float(x), 4), round(float(y), 4)] for x, y in best_q]

def corner_r_in(ring, D):  # the smallest cutout corner radius where it shapes material: turns outside the domain (a notch's outer end) cut nothing
    import shapely
    _, q, cr, R = spline_curv(np.array(ring, float)); on = (cr > 0) & shapely.contains_xy(D.buffer(1e-6), q[:, 0], q[:, 1])
    return float(R[on].min()) if on.any() else float("inf")

def cut_ring(g, D, rc, s):  # the closed point ring of one cutout in the domain D, as profile_ir builds it (test_r45 calls this one function)
    return off_edge(smooth_ring(g, rc, s), D, 0.125 * s)  # eps is 1/8 of the sample step, so the moved points stay clear of the edge

def off_edge(pts, D, eps):
    """Ring points within eps of the domain edge go eps outside it. A cutout wall that runs along the edge (a notch mouth) left
    sliver faces where its spline wiggled across the edge, and bulged the part out of its domain; moving them only cuts material within
    eps (<= 0.05 web) of the edge, so web and keep clearances hold."""
    from shapely.geometry import Point
    B, out = D.boundary, []
    for x, y in pts:
        p = Point(x, y)
        if B.distance(p) >= eps: out.append([x, y]); continue
        t = B.project(p); b = B.interpolate(t); v = np.array([x - b.x, y - b.y]); L = float(np.hypot(*v))
        if L > 1e-9: n = v / L * (-1 if D.contains(p) else 1)
        else:  # on the edge: the normal of the edge there, pointing out of D
            a_, c_ = B.interpolate(max(t - 1e-3, 0)), B.interpolate(t + 1e-3); tv = np.array([c_.x - a_.x, c_.y - a_.y]); tv /= max(float(np.hypot(*tv)), 1e-12)
            n = np.array([-tv[1], tv[0]])
            if D.contains(Point(b.x + 1e-3 * n[0], b.y + 1e-3 * n[1])): n = -n
        out.append([round(float(b.x + eps * n[0]), 4), round(float(b.y + eps * n[1]), 4)])
    return out

def sec_loops(sec, o3, xd, yd):  # planar section shape -> chained IR loops (line/arc/circle/spline) in sketch-plane (u, v)
    q2 = lambda V: [round(float((v3(V) - o3) @ xd), 6), round(float((v3(V) - o3) @ yd), 6)]
    def seg(e):
        g = e.geom_type.name
        if g == "LINE": return {"kind": "line", "p0": q2(e @ 0), "p1": q2(e @ 1)}
        if g == "CIRCLE" and e.is_closed: return {"kind": "circle", "center": q2(e.arc_center), "r": round(e.radius, 6)}
        if g == "CIRCLE":
            c, a, m_, b = (np.array(q2(v)) for v in (e.arc_center, e @ 0, e @ 0.5, e @ 1)); ang = lambda p: math.atan2(p[1] - c[1], p[0] - c[0])
            return {"kind": "arc", "p0": a.tolist(), "p1": b.tolist(), "center": c.tolist(), "ccw": (ang(m_) - ang(a)) % (2 * math.pi) < (ang(b) - ang(a)) % (2 * math.pi)}
        return {"kind": "spline", "points": [q2(e @ t) for t in np.linspace(0, 1, 41)], "closed": False}
    def chain(segs):
        if len(segs) == 1: return segs
        ends = lambda s: (s["points"][0], s["points"][-1]) if s["kind"] == "spline" else (s["p0"], s["p1"])
        def rev(s):
            if s["kind"] == "spline": return {**s, "points": s["points"][::-1]}
            return {**s, "p0": s["p1"], "p1": s["p0"], **({"ccw": not s["ccw"]} if s["kind"] == "arc" else {})}
        out = [segs.pop(0)]
        while segs:
            end = np.array(ends(out[-1])[1]); d = [min(np.linalg.norm(np.array(ends(s)[0]) - end), np.linalg.norm(np.array(ends(s)[1]) - end)) for s in segs]
            s = segs.pop(int(np.argmin(d)))
            if np.linalg.norm(np.array(ends(s)[1]) - end) < np.linalg.norm(np.array(ends(s)[0]) - end): s = rev(s)
            out.append(s)
        for a, b in zip(out, out[1:] + out[:1]):  # snap the joints so the chain closes exactly
            p = ends(a)[1]
            if b["kind"] == "spline": b["points"][0] = p
            else: b["p0"] = p
        return out
    return [chain([seg(e) for e in wi.edges()]) for f in sec.faces() for wi in [f.outer_wire(), *f.inner_wires()] if wi.edges()]

def loops_poly(loops):  # IR loops -> 2D shapely polygon (even-odd nesting)
    import shapely
    if not loops: return shapely.Polygon()
    dp = loop_depths(loops)
    return shapely.unary_union([shapely.Polygon(loop_pts(l)).buffer(0) for l, d in zip(loops, dp) if d % 2 == 0]).difference(
        shapely.unary_union([shapely.Polygon(loop_pts(l)).buffer(0) for l, d in zip(loops, dp) if d % 2 == 1]))

def domain_2d(dom, pl, ea, lo3, hi3, D_mid):  # non-prismatic 3D domain -> (2D shadow D_union across depth ea, internal 3D step/hole keepout K3)
    import shapely
    from shapely.geometry import Polygon, LineString
    from build123d import Plane, Face
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopAbs import TopAbs_REVERSED
    o3, xd, yd, n = frame(pl); diag = float(np.linalg.norm(hi3 - lo3))
    lo, hi = float(lo3[ea]), float(hi3[ea]); mid = 0.5 * (lo + hi)
    # collect slice heights: midpoints between unique face bbox coordinates along ea, plus curved-face axis extrema
    ys = {round(lo, 4), round(hi, 4)}
    ext_y = []
    faces = dom.faces()
    for f in faces:
        fb = f.bounding_box(); ys.add(round(float(v3(fb.min)[ea]), 4)); ys.add(round(float(v3(fb.max)[ea]), 4))
        sf = BRepAdaptor_Surface(f.wrapped)
        if sf.GetType() == GeomAbs_Cylinder:
            a = sf.Cylinder().Axis(); ad = np.array([a.Direction().X(), a.Direction().Y(), a.Direction().Z()])
            if abs(ad @ n) < 0.998:
                ao = np.array([a.Location().X(), a.Location().Y(), a.Location().Z()])
                yc = float(ao[ea])
                if lo + 1e-3 < yc < hi - 1e-3: ext_y.append(yc)
    ys = sorted(ys); merged = [ys[0]]
    for y in ys[1:]:
        if y - merged[-1] > 0.2: merged.append(y)
    cand = sorted([0.5 * (a + b) for a, b in zip(merged, merged[1:])] + ext_y)
    sample_y = []
    for y in cand:
        if abs(y - mid) < 0.1: continue
        if not sample_y or y - sample_y[-1] > 0.1: sample_y.append(y)
    polys = [D_mid] if not D_mid.is_empty else []
    for y in sample_y:
        p3 = 0.5 * (lo3 + hi3); p3[ea] = y
        sec = dom & Face.make_rect(4 * diag, 4 * diag, Plane(origin=tuple(p3), x_dir=tuple(xd), z_dir=tuple(n)))
        sp = loops_poly(sec_loops(sec, o3, xd, yd))
        if not sp.is_empty: polys.append(sp)
    D_union = shapely.unary_union(polys).buffer(0) if polys else shapely.Polygon()
    # tessellate once to classify face normals and project internal step walls + concave transverse cylinders (holes/fillets)
    dom.mesh(max(0.02, 1e-4 * diag), 0.1)
    f_data, vol_sum = [], 0.0
    for f in faces:
        loc = TopLoc_Location(); poly = BRep_Tool.Triangulation_s(f.wrapped, loc)
        if poly is None: f_data.append(None); continue
        tr = loc.Transformation()
        V = np.array([(q.X(), q.Y(), q.Z()) for q in (poly.Node(j).Transformed(tr) for j in range(1, poly.NbNodes() + 1))], float)
        T = np.array([(x.Value(1), x.Value(2), x.Value(3)) for x in poly.Triangles()]) - 1
        if f.wrapped.Orientation() == TopAbs_REVERSED: T = T[:, [0, 2, 1]]
        tri = V[T]; c = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); cen = tri.mean(1)
        vol_sum += float((cen * c).sum())
        f_data.append((V, T, c, cen))
    sgn = -1.0 if vol_sum < 0 else 1.0
    step_geoms = []
    for f, fd in zip(faces, f_data):
        if fd is None: continue
        V, T, c, cen = fd; c = sgn * c; a2 = np.linalg.norm(c, axis=1)
        ok = a2 > 1e-12
        if not ok.any(): continue
        nrm = c[ok] / a2[ok, None]; dots = np.abs(nrm @ n)
        if dots.max() < 0.05:  # wall parallel to extrude axis: project its edges to 2D
            for e in f.edges():
                m = 2 if e.geom_type.name == "LINE" else 17
                pts = [[float((v3(e @ t) - o3) @ xd), float((v3(e @ t) - o3) @ yd)] for t in np.linspace(0, 1, m)]
                ln = LineString(pts)
                if ln.length > 1e-3: step_geoms.append(ln)
        elif dots.min() < 0.95:  # oblique/curved along extrude axis: protect concave transverse cylinders (holes, root fillets)
            sf = BRepAdaptor_Surface(f.wrapped)
            if sf.GetType() == GeomAbs_Cylinder:
                cyl = sf.Cylinder(); ax = cyl.Axis()
                ad = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
                ao = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
                rad = cen[ok] - ao; rad -= ((rad @ ad)[:, None] * ad)
                if (c[ok] * rad).sum() < 0:
                    V2 = np.stack([(V - o3) @ xd, (V - o3) @ yd], 1); T2 = V2[T]
                    ta = 0.5 * np.abs((T2[:, 1, 0] - T2[:, 0, 0]) * (T2[:, 2, 1] - T2[:, 0, 1]) - (T2[:, 1, 1] - T2[:, 0, 1]) * (T2[:, 2, 0] - T2[:, 0, 0]))
                    if (ta > 1e-6).any():
                        step_geoms.append(shapely.unary_union([Polygon(t) for t in T2[ta > 1e-6]]).buffer(0))
    K3 = shapely.unary_union(step_geoms).difference(D_union.boundary.buffer(0.1)) if step_geoms else shapely.Polygon()
    return D_union, K3

def mesh_solid(Z, M, P):  # Taubin-smoothed solid-set boundary, sewn into one solid with OCC
    from scipy.sparse import coo_matrix
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopoDS import TopoDS
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.gp import gp_Pnt
    from build123d import Solid
    V, T, pin = Z["verts"].copy(), Z["tris"], Z["pinned"]; e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr(); A = ((A + A.T) > 0).astype(float); deg = np.asarray(A.sum(1)).ravel()
    for _ in range(int(P["smooth"])):
        for lam in (0.5, -0.53): V[~pin] += lam * (A @ V / deg[:, None] - V)[~pin]
    sew, pts = BRepBuilderAPI_Sewing(1e-6 * float(np.ptp(V, 0).max())), [gp_Pnt(*map(float, v)) for v in V]
    for a, b, c in T:
        if np.linalg.norm(np.cross(V[b] - V[a], V[c] - V[a])) > 1e-12: sew.Add(BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakePolygon(pts[a], pts[b], pts[c], True).Wire(), True).Face())
    sew.Perform(); ex, sols = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL), []
    while ex.More():
        fx = ShapeFix_Solid(BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex.Current())).Solid()); fx.Perform(); sols.append(Solid(fx.Solid())); ex.Next()
    sols.sort(key=lambda s_: -abs(s_.volume))
    warn = ["mesh_3d: the Part is the smoothed facet surface of the layout (no editable features); it suits additive only, CNC or plate needs a re-model"]
    if len(sols) > 1: raise ValueError(f"the layout surface sews into {len(sols)} separate shells (they touch only at points or edges, or the layout is split); refusing to keep one and silently drop the rest, re-model by hand or re-run topo.py with a connectivity constraint")
    return sols[0], {"version": 1, "units": "mm", "source": "recon", "nodes": [{"id": "base", "type": "import", "step": "cad/part.step"}]}, \
        {"loops": 0, "dropped": [], "dfm_applied": [{"rule": "smoothing", "how": f"Taubin lambda 0.5 mu -0.53, {int(P['smooth'])} iterations, keep/bc/load and domain-surface nodes pinned"}], "measured": {}, "warnings": warn}

# ---------------------------------------------------------------- recon.py <part_dir>
SETUP_SKIP = ("mating_parts", "connections")  # other bodies: their STEP files, and so their face ids, do not change with the rebuild

def _is_ids(v): return isinstance(v, list) and all(isinstance(i, int) and not isinstance(i, bool) for i in v)

def face_refs(node, top=True):  # every face id the setup's region trees use (each "faces" list, nested in and/or/not too); mating-body entries excluded
    out = set()
    if isinstance(node, dict):
        if "body" in node: return out
        for k, v in node.items():
            if top and k in SETUP_SKIP: continue
            if k == "faces" and _is_ids(v): out.update(v)
            else: out |= face_refs(v, False)
    elif isinstance(node, list):
        for v in node: out |= face_refs(v, False)
    return out

def remap_setup(node, mp, top=True):  # copy of the setup with every region face id replaced by mp[id]
    if isinstance(node, dict):
        if "body" in node: return node
        return {k: v if top and k in SETUP_SKIP else ([mp[i] for i in v] if k == "faces" and v and _is_ids(v) else remap_setup(v, mp, False)) for k, v in node.items()}
    if isinstance(node, list): return [remap_setup(v, mp, False) for v in node]
    return node

def remap_faces(orig, new, needed):  # original face id -> rebuilt face id for each needed id; ValueError unless each has exactly one plausible match
    if not orig or not new: raise ValueError("no face list to match")
    by_id = {f["id"]: f for f in orig}
    lo = np.min([f["bbox"][:3] for f in orig], axis=0); hi = np.max([f["bbox"][3:] for f in orig], axis=0)
    tol = 0.05 * float(np.linalg.norm(hi - lo))  # centroid tolerance: 5% of the part's bounding-box diagonal
    mp = {}
    for o in sorted(needed):
        if o not in by_id: raise ValueError(f"face {o} is not a face of the original part")
        fo = by_id[o]; c0 = np.array(fo["centroid"], float); hits = []
        for fn in new:
            if not (fo["type"] == fn["type"] or (fo["type"] != "Plane" and fn["type"] != "Plane")): continue  # a plane stays a plane; curved faces may change their surface kind
            if np.linalg.norm(np.array(fn["centroid"], float) - c0) > tol: continue
            if fo["type"] == "Plane" and fo.get("normal") and fn.get("normal") and abs(np.dot(fo["normal"], fn["normal"])) < 0.99: continue
            if fo["area_mm2"] > 0 and not 0.7 <= fn["area_mm2"] / fo["area_mm2"] <= 1.4: continue
            hits.append(fn)
        if len(hits) > 1:  # e.g. a bore and an arc of the new outline around it: the face that did not change is the one
            same = [fn for fn in hits if np.abs(np.array(fn["bbox"], float) - np.array(fo["bbox"], float)).max() <= tol / 5 and abs(fn["area_mm2"] - fo["area_mm2"]) <= 0.05 * fo["area_mm2"]]
            if len(same) == 1: hits = same
        if len(hits) != 1: raise ValueError(f"face {o} ({fo['type']} at {[round(float(v), 2) for v in c0]} mm) matches {len(hits)} face(s) of the rebuilt part")
        mp[o] = hits[0]["id"]
    if len(set(mp.values())) != len(mp): raise ValueError("two original faces match the same rebuilt face")
    return mp

def corner_note(base, r, dr, reach, both):  # the rebuild's cutout corner radius raised to meet the depth rule; the built Part's measured radius is checked after the build (see run)
    return (f"the rebuild raised the cutout inside-corner radius to {r:g} mm (from {'the DFM minimum of ' + format(base, 'g') + ' mm' if base else 'no minimum'}) "
            f"so the cutter reach, {reach:g} mm, meets corner_r_depth_ratio {dr:.3g} ({'half the thickness, cut from both sides' if both else 'the full thickness, cut from one side'}); "
            "the rebuilt part uses this radius")

def built_checks(V):  # dfm.check_part violations of the built Part -> per-rule worst measured value, for the report table (the same numbers dfm.py writes)
    worst = {}
    for v in V: worst[v["rule"]] = min(worst.get(v["rule"], math.inf), v["value"])
    return worst

def fmtv(v): return f"{v:.4g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)  # report number: 4 significant figures

def run(PD, st):  # st['restore'] is armed once cad/ is about to change; main() calls it on every non-zero exit
    import viz, dfm
    path = lambda *a: os.path.join(PD, *a)
    def log(msg):
        log_line(path("log.jsonl"), "recon", msg)
        print(f"[recon] {msg}", flush=True)
    def die(code, msg): log(msg); sys.exit(code)
    try: S = json.load(open(path("setup.json"), encoding="utf-8"))
    except (OSError, ValueError): die(5, "setup.json missing or not valid JSON")
    try: B = json.load(open(path("brief.json"), encoding="utf-8")) if os.path.exists(path("brief.json")) else {}
    except (OSError, ValueError): die(5, "brief.json not valid JSON")
    if not isinstance(B, dict): die(5, "brief.json must be a JSON object")
    T = S.get("topology") or {}
    proc, ext = dfm.process(B), T.get("extrude")
    if not (ext or proc == "profile_2d") and not proc.startswith("am_") and "--allow-mesh-3d" not in sys.argv[2:]:
        die(6, f"refused: process {proc} is not additive and the setup has no topology.extrude, so recon would produce mesh_3d, a faceted solid with no editable features "
               "(cad/part.py, cad/features.json and the STEP would be a mesh, not machinable geometry). Re-model the layout by hand, or add topology.extrude for a 2D profile, "
               "or pass --allow-mesh-3d to accept the mesh anyway. Nothing was written.")
    if not os.path.exists(path("fea", "topo", "density.json")): die(5, "no topology result (fea/topo/density.json): run topo.py first")
    try: tj = json.load(open(path("fea", "topo", "topo.json"), encoding="utf-8"))
    except (OSError, ValueError): tj = {}
    if tj.get("converged") is False and "--allow-unconverged" not in sys.argv[2:]:  # loop-21: an unconverged layout is gray and ends in a late 'bad spline seam' failure
        die(7, f"refused: topo.py stopped at max_iter after {tj.get('iterations')} iterations without converging (setup max_iter {T.get('max_iter')}), so the layout is not settled. "
               "Re-run topo.py with a higher topology.max_iter, or pass --allow-unconverged to build from it anyway. Nothing was changed.")
    x = np.array(json.load(open(path("fea", "topo", "density.json"), encoding="utf-8"))) > 0
    # pick the mesh matching density.json: prefer fresh mesh/part-coarse.inp (handles re-running topo.py), else fall back to saved snapshot
    cands = [p_ for p_ in (path("mesh", "part-coarse.inp"), path("fea", "topo", "part-coarse.inp")) if os.path.exists(p_)]
    if not cands: die(5, "no topology mesh (mesh/part-coarse.inp or fea/topo/part-coarse.inp): run topo.py first")
    inp = None
    for cand in cands:
        ids, xyz, tets, *_ = viz.read_inp(cand)
        if len(tets) == len(x): inp = cand; break
    if inp is None: die(5, f"{os.path.relpath(cands[0], PD)} has {len(tets)} elements, density.json {len(x)}: an engine run overwrote the topo mesh; re-run topo.py on cad/domain.py")
    if inp == path("mesh", "part-coarse.inp"):
        import shutil; shutil.copy(inp, path("fea", "topo", "part-coarse.inp"))  # snapshot the mesh density.json belongs to, so recon can be re-run after engine/size
    # move the design domain to cad/domain.py once; if the user/agent later replaced cad/part.py with a new non-recon domain, refresh cad/domain.py
    part_py = path("cad", "part.py")
    fresh_domain = os.path.exists(part_py) and "written by recon.py" not in open(part_py, encoding="utf-8", errors="replace").read(400)
    moved = not os.path.exists(path("cad", "domain.py")) or fresh_domain
    snap = {f: (open(path(*f), "rb").read() if os.path.exists(path(*f)) else None) for f in (("cad", "part.py"), ("cad", "params.json"), ("cad", "domain.py"), ("cad", "domain-params.json"),
                                                                                         ("cad", "domain.step"), ("cad", "recon.npz"), ("recon.json",), ("cad", "features.json"), ("cad", "props.json"), ("cad", "faces.json"), ("cad", "facemap.json"), ("cad", "part.step"), ("setup.json",), ("setup-static.json",))}
    def restore():  # any failure after this point changes nothing: every file recon touches goes back byte for byte (or is removed when it did not exist)
        st["restore"] = None
        for f, b in snap.items():
            if b is None:
                if os.path.exists(path(*f)): os.remove(path(*f))
            else: open(path(*f), "wb").write(b)
        log("cad/ restored to its state before recon (failed run)")
    st["restore"] = restore
    if moved:
        if not os.path.exists(part_py): die(5, "cad/part.py (the design domain) missing")
        os.replace(part_py, path("cad", "domain.py"))
        if os.path.exists(path("cad", "params.json")): os.replace(path("cad", "params.json"), path("cad", "domain-params.json"))
        if os.path.exists(path("cad", "domain.step")): os.remove(path("cad", "domain.step"))
        log("design domain moved: cad/part.py -> cad/domain.py")
    if not os.path.exists(path("cad", "domain.step")):
        code = "import runpy, os, json, shutil\nfrom build123d import export_step\nif os.path.exists('domain-params.json'): shutil.copy('domain-params.json', 'params.json')\nexport_step(runpy.run_path('domain.py')['part'], 'domain.step')"
        r = subprocess.run([sys.executable, "-c", code], cwd=path("cad"), capture_output=True, text=True, timeout=300, encoding="utf-8", errors="replace")
        if os.path.exists(path("cad", "domain-params.json")) and os.path.exists(path("cad", "params.json")): os.remove(path("cad", "params.json"))
        if r.returncode: die(2, "cad/domain.py failed: " + " | ".join((r.stderr or r.stdout).strip().splitlines()[-4:]))
    from build123d import import_step, Plane, Face
    dom = import_step(path("cad", "domain.step")); bb = dom.bounding_box(); lo3, hi3 = v3(bb.min), v3(bb.max)
    warns = []
    mode = "profile_2d" if ext or proc == "profile_2d" else "mesh_3d"
    ea = AX.index(ext) if ext else int(np.argmin(hi3 - lo3))
    if mode == "profile_2d" and not ext: warns.append(f"process {proc} with no topology.extrude: profile taken along the thinnest axis {AX[ea]}")
    L = dfm.limits(B, S, thickness_mm=float(hi3[ea] - lo3[ea])) if mode == "profile_2d" else dfm.limits(B, S)
    if mode == "profile_2d" and (dr_ := L.get("corner_r_depth_ratio")):  # through cutouts: the DFM check's rule (dfm.py lim / eff_depth), so the rebuild passes the check it is judged by
        e_ = np.eye(3)[ea]; sd_ = [np.asarray(d, float) for d in L.get("setup_dirs") or []]
        both_ = any(d @ e_ > 0.98 * np.linalg.norm(d) for d in sd_) and any(d @ e_ < -0.98 * np.linalg.norm(d) for d in sd_)  # cut from both sides: the cutter reaches half the thickness
        reach_ = float(hi3[ea] - lo3[ea]) / (2 if both_ else 1)
        if dr_ * reach_ > (L.get("inside_corner_r_mm") or 0):
            base_ = L.get("inside_corner_r_mm"); L["inside_corner_r_base_mm"] = base_; L["inside_corner_r_mm"] = round(dr_ * reach_, 3)
            warns.append(corner_note(base_, L["inside_corner_r_mm"], dr_, reach_, both_))
    ms = float(S.get("mesh", {}).get("size_mm", 0)) or float(np.linalg.norm(hi3 - lo3)) / 50
    rho = S.get("material", {}).get("density_t_mm3")
    # elements kept solid by topo.py (keep regions, bc and load nodes): same rule as topo.py
    txt = open(inp, encoding="utf-8").read()
    sets = {m.group(1): np.array([int(t) for t in re.split(r"[,\s]+", m.group(2).strip()) if t]) for m in re.finditer(r"^\*NSET, NSET=([^\n,]+)\n(.*?)(?=^\*|\Z)", txt, re.S | re.M)}
    kn = {k if isinstance(k, str) else f"KEEP{i}" for i, k in enumerate(T.get("keep", []))}
    bcn, kpn = [v for n, v in sets.items() if n not in kn], [v for n, v in sets.items() if n in kn]
    kept = np.isin(tets, np.concatenate(bcn)).any(1) if bcn else np.zeros(len(tets), bool)
    if kpn: kept |= np.isin(tets, np.concatenate(kpn)).sum(1) >= 3
    row = lambda a: np.searchsorted(ids, a)
    import export
    dom_vol = export.volume_of(dom)
    meta = {"mode": mode, "limits": L, "rho": rho, "ms": ms, "domain_volume_mm3": dom_vol, "warnings": warns}
    arrays = {}
    if mode == "profile_2d":
        import shapely
        from scipy.ndimage import gaussian_filter, map_coordinates
        u, w = (ea + 1) % 3, (ea + 2) % 3; e3 = np.eye(3)
        meta["uw"] = AX[u] + AX[w]
        cyc = T.get("cyclic"); mirs = T.get("mirror"); mirs = ([mirs] if isinstance(mirs, dict) else list(mirs)) if mirs else []
        if cyc and AX.index(cyc["axis"]) != ea: warns.append(f"cyclic axis {cyc['axis']} is not the extrude axis {AX[ea]}: no circular pattern"); cyc = None
        c3 = np.array(cyc.get("center", [0, 0, 0]), float) if cyc else (lo3 + hi3) / 2; c2 = c3[[u, w]]
        meta["cyclic"] = {"n": int(cyc["n"]), "center": c2.tolist(), "center3": c3.tolist(), "dir3": e3[ea].tolist()} if cyc else None
        meta["mirror"] = [{"i": [u, w].index(AX.index(m["axis"])), "at": float(m.get("at", 0)), "origin3": (e3[AX.index(m["axis"])] * float(m.get("at", 0))).tolist(),
                           "normal3": e3[AX.index(m["axis"])].tolist()} for m in mirs if AX.index(m["axis"]) != ea]
        if meta["cyclic"] and meta["mirror"]: warns.append("cyclic and mirror together: the field is symmetrised by both, the IR patterns only the cyclic sector")
        # density field on the sketch plane: volume-weighted, Gaussian-smoothed (normalised convolution), then symmetrised
        X4 = xyz[row(tets)]; ctr = X4.mean(1); vol = np.abs(np.einsum("ij,ij->i", np.cross(X4[:, 1] - X4[:, 0], X4[:, 2] - X4[:, 0]), X4[:, 3] - X4[:, 0])) / 6
        h = ms / 2; k = int(np.ceil(np.abs(xyz[:, [u, w]] - c2).max() / h)) + 3; gu, gw = c2[0] + h * np.arange(-k, k + 1), c2[1] + h * np.arange(-k, k + 1)
        iu, iw = np.rint((ctr[:, u] - gu[0]) / h).astype(int), np.rint((ctr[:, w] - gw[0]) / h).astype(int)
        num, den = np.zeros((len(gu),) * 2), np.zeros((len(gu),) * 2); np.add.at(num, (iu, iw), vol * x); np.add.at(den, (iu, iw), vol)
        nk = np.zeros_like(num); np.add.at(nk, (iu, iw), vol * kept)
        num, den, nk = gaussian_filter(num, 1.0), gaussian_filter(den, 1.0), gaussian_filter(nk, 1.0); ok = den > 1e-9 * den.max()
        F, FK = np.where(ok, num / np.maximum(den, 1e-300), 1.0), np.where(ok, nk / np.maximum(den, 1e-300), 0.0)
        GU, GW = np.meshgrid(gu, gw, indexing="ij"); at = lambda qu, qw: map_coordinates(F, [(qu - gu[0]) / h, (qw - gw[0]) / h], order=1, mode="nearest")
        if cyc:
            n_ = int(cyc["n"]); F = np.mean([at(c2[0] + math.cos(2 * math.pi * j / n_) * (GU - c2[0]) - math.sin(2 * math.pi * j / n_) * (GW - c2[1]),
                                                c2[1] + math.sin(2 * math.pi * j / n_) * (GU - c2[0]) + math.cos(2 * math.pi * j / n_) * (GW - c2[1])) for j in range(n_)], 0)
        for m in meta["mirror"]: F = 0.5 * (F + (at(2 * m["at"] - GU, GW) if m["i"] == 0 else at(GU, 2 * m["at"] - GW)))
        # domain section at mid-thickness -> native sketch loops (line/arc/circle/spline) chained per wire
        o3 = np.zeros(3); o3[ea] = lo3[ea]; pl = {"origin": o3.tolist(), "normal": e3[ea].tolist(), "x_dir": e3[u].tolist()}; _, xd, yd, _ = frame(pl)
        mid = 0.5 * (lo3 + hi3); diag = float(np.linalg.norm(hi3 - lo3))
        sec = dom & Face.make_rect(4 * diag, 4 * diag, Plane(origin=tuple(mid), x_dir=tuple(xd), z_dir=tuple(e3[ea])))
        loops = sec_loops(sec, o3, xd, yd)
        base = [{"id": "sk_base", "type": "sketch", "plane": pl, "loops": loops}, {"id": "base", "type": "extrude", "sketch": "sk_base", "op": "new", "end": "blind", "depth": round(float(hi3[ea] - lo3[ea]), 6)}]
        try: vb = export.volume_of(solid({"nodes": base}, path("cad")))
        except Exception as ex: vb = None; warns.append(f"native base sketch failed to build ({ex}): import of cad/domain.step instead")
        native = vb is not None and abs(vb / dom_vol - 1) <= 1e-3
        meta.update(base="sketch" if native else "import", base_nodes=base if native else [{"id": "base", "type": "import", "step": "cad/domain.step"}], plane=pl)
        log(f"domain section: {len(loops)} loop(s), {sum(len(l) for l in loops)} segments; extruded volume {vb and round(vb, 1)} vs domain {dom_vol:.1f} mm3 -> base {meta['base']}")
        D, K3 = loops_poly(loops), shapely.Polygon()
        if not native:
            D_mid_area = D.area
            D, K3 = domain_2d(dom, pl, ea, lo3, hi3, D)
            log(f"non-prismatic domain 2D shadow: area {D.area:.1f} vs mid-plane {D_mid_area:.1f} mm2; internal 3D keepout area {K3.area:.1f} mm2, len {K3.length:.1f} mm")
        # keep/bc/load regions: exact 2D NSET projection unioned with FK >= 0.5 (so narrow or partial-depth keep regions are never blurred away), made symmetric
        K = keep_2d(ids, xyz, tets, sets, u, w, ms, FK, gu, gw)
        if not K3.is_empty: K = K.union(K3)
        meta["params"] = {"iso": 0.5, "web_mm": L["min_web_mm"], "corner_r_mm": L["inside_corner_r_mm"]}
        for f in sym_ops(meta): K = K.union(f(K))
        arrays = {"F": F, "gu": gu, "gw": gw, "D": np.frombuffer(shapely.to_wkb(D), np.uint8), "K": np.frombuffer(shapely.to_wkb(K.simplify(0.01)), np.uint8)}
        pj_ = path("cad", "params.json"); old_p = json.load(open(pj_, encoding="utf-8")) if os.path.exists(pj_) else None
        p_chk = {**meta["params"], **old_p} if old_p and set(old_p) <= set(meta["params"]) else meta["params"]
        _, info_chk = profile_ir(arrays, meta, p_chk)
        if info_chk["held_components"] > max(1, info_chk["domain_held_components"]):
            die(7, f"refused: the keep/bc/load regions are in {info_chk['held_components']} disconnected pieces of the profile; the load path is broken. Re-run topo.py with more volume or a load on the disconnected keep regions. Nothing was changed.")
    else:
        F_ = np.concatenate([tets[:, f] for f in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])]); O_ = np.concatenate([tets[:, o] for o in (3, 2, 1, 0)])
        def bnd(sel):  # tet faces used once by the selected elements, oriented outward
            Fs, Os = F_[np.tile(sel, 4)], O_[np.tile(sel, 4)]; _, ix, cnt = np.unique(np.sort(Fs, 1), axis=0, return_index=True, return_counts=True)
            Tt, Oo = Fs[ix[cnt == 1]], Os[ix[cnt == 1]]; a, b, c = (xyz[row(Tt[:, i])] for i in range(3)); d = xyz[row(Oo)]
            fl = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) > 0; Tt[fl] = Tt[fl][:, [0, 2, 1]]; return Tt
        x, n0, N = x.copy(), int(x.sum()), int(ids.max()) + 1  # elements touching only along an edge make a non-manifold surface gmsh cannot mesh: fill around those edges
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        # void pockets sealed inside the layout (no face on the domain boundary) would each make a separate inner shell, read below as a broken load path: fill them
        _, fi, fc = np.unique(np.sort(F_, 1), axis=0, return_inverse=True, return_counts=True); fi = fi.reshape(4, -1).T; vd = np.flatnonzero(~x); fv = fi[vd]
        _, lv = connected_components(coo_matrix((np.ones(fv.size), (np.repeat(np.arange(len(vd)), 4), len(vd) + fv.ravel())), shape=(len(vd) + len(fc),) * 2), directed=False)
        sealed = ~np.isin(lv[:len(vd)], lv[:len(vd)][(fc[fv] == 1).any(1)])
        if sealed.any(): x[vd[sealed]] = True; n0 = int(x.sum()); warns.append(f"mesh_3d: filled {int(sealed.sum())} void element(s) sealed inside the layout")
        key = lambda a, b: np.minimum(a, b) * N + np.maximum(a, b); TE = np.stack([key(tets[:, a], tets[:, b]) for a in range(4) for b in range(a + 1, 4)], 1)
        def nm_verts(Tr):  # surface vertices whose triangle fan falls apart (shells touching at a point): OCC sews those into separate solids
            Tr = Tr.astype(np.int64); t = np.repeat(np.arange(len(Tr)), 3); E = np.c_[t, Tr.ravel(), Tr[:, [1, 2, 0]].ravel()]
            E = E[np.argsort(key(E[:, 1], E[:, 2]), kind="stable")]; p, q = E[0::2], E[1::2]  # every edge used twice: rows pair up
            cid = np.unique(t * N + Tr.ravel()); lk = lambda tv: np.searchsorted(cid, tv)
            a_ = np.r_[lk(p[:, 0] * N + p[:, 1]), lk(p[:, 0] * N + p[:, 2])]; b_ = np.r_[lk(q[:, 0] * N + p[:, 1]), lk(q[:, 0] * N + p[:, 2])]
            _, lab = connected_components(coo_matrix((np.ones(len(a_)), (a_, b_)), shape=(len(cid),) * 2), directed=False)
            vv, cnt = np.unique(np.unique(np.c_[cid % N, lab], axis=0)[:, 0], return_counts=True); return vv[cnt > 1]
        for _ in range(20):
            Tr = bnd(x); ue, ce = np.unique(np.concatenate([key(Tr[:, a], Tr[:, b]) for a, b in ((0, 1), (1, 2), (2, 0))]), return_counts=True)
            nv = nm_verts(Tr) if (ce == 2).all() else []
            if (ce == 2).all() and not len(nv): break
            x |= np.isin(TE, ue[ce != 2]).any(1) | np.isin(tets, nv).any(1)
        if x.sum() > n0: warns.append(f"mesh_3d: {int(x.sum()) - n0} elements added around non-manifold edges and vertices of the layout")
        if not (ce == 2).all(): warns.append("mesh_3d: the layout surface is still non-manifold; the engine may fail to mesh it")
        uid, inv = np.unique(Tr, return_inverse=True); inv = inv.reshape(Tr.shape)
        nc, lab = connected_components(coo_matrix((np.ones(2 * len(inv)), (np.r_[inv[:, 0], inv[:, 0]], np.r_[inv[:, 1], inv[:, 2]])), shape=(len(uid),) * 2), directed=False)
        if nc > 1:  # disconnected shells: only floating ones (no keep/bc/load node on them) may go, and the report says so
            held = np.unique(lab[np.isin(uid, np.concatenate(list(sets.values())) if sets else [])])
            if len(held) > 1:
                die(7, f"refused: the keep/bc/load regions are in {len(held)} disconnected shells of the layout ({nc} shells in all); the load path is broken. Re-run topo.py with a connectivity constraint or more volume. Nothing was changed.")
            keep_c = held[0] if len(held) else np.bincount(lab[inv[:, 0]]).argmax()
            gone = lab[inv[:, 0]] != keep_c; warns.append(f"mesh_3d: dropped {nc - 1} floating shell(s) ({int(gone.sum())} facets) that carry no keep/bc/load region")
            Tr = Tr[~gone]
        used = np.unique(Tr)
        pin = np.isin(used, np.concatenate([*sets.values(), bnd(np.ones(len(tets), bool)).ravel()]))
        meta.update(params={"smooth": 10}, cyclic=None, mirror=[], base="import")
        arrays = {"verts": xyz[row(used)], "tris": np.searchsorted(used, Tr), "pinned": pin}
    np.savez(path("cad", "recon.npz"), meta=np.array(json.dumps(meta)), **arrays)
    pj = path("cad", "params.json"); keep_p = os.path.exists(pj) and set(json.load(open(pj, encoding="utf-8"))) <= set(meta["params"])
    if not keep_p: json.dump(meta["params"], open(pj, "w", encoding="utf-8"), indent=2)  # an earlier recon's (or size.py's) values stay
    open(path("cad", "part.py"), "w", encoding="utf-8").write(PART_PY.format(date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), mode=mode, process=L["process"],
                                                         knobs=KNOBS[mode], params=json.dumps(meta["params"]), app=HERE))
    json.dump({"mode": mode, "process": L["process"], "limits": L, "base": meta["base"], "topo_volume_fraction": tj.get("volume_fraction")},
              open(path("recon.json"), "w", encoding="utf-8"), indent=1)
    log(f"{mode}: process {L['process']}, limits web {L.get('min_web_mm')} corner r {L.get('inside_corner_r_mm')} slot {L.get('min_slot_mm')} hole {L.get('min_hole_d_mm')} mm; building cad/part.py")
    # the confirming solve reuses the setup's face ids: they name faces of the original part, so keep that setup and face list before cad/faces.json is rewritten
    import hashlib
    so_p = path("setup-static.json")
    if os.path.exists(so_p): SO = json.load(open(so_p, encoding="utf-8"))
    else:
        fp_ = path("cad", "faces.json")
        SO = {"setup": S, "faces": json.load(open(fp_, encoding="utf-8")) if os.path.exists(fp_) else None, "remapped_sha": None}
    if SO.get("remapped_sha") and hashlib.sha256(open(path("setup.json"), "rb").read()).hexdigest() != SO["remapped_sha"]:
        die(5, "refused: setup.json was changed after its face ids were remapped to the rebuilt part. Re-submit the topology job (optimize_topology keeps the original setup). Nothing was changed.")
    refs = face_refs(SO["setup"])
    r = subprocess.run([sys.executable, os.path.join(HERE, "engine.py"), PD, "faces"], cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode: die(2, f"cad/part.py build failed (engine faces rc={r.returncode}): " + " | ".join((r.stdout + r.stderr).strip().splitlines()[-3:]))
    if refs:
        if SO["faces"] is None: die(5, "refused: the setup uses face ids but the original cad/faces.json is missing. Re-inspect the part (inspect_part) and resubmit. Nothing was changed.")
        try: mp = remap_faces(SO["faces"], json.load(open(path("cad", "faces.json"), encoding="utf-8")), refs)
        except ValueError as ex_:
            die(5, f"refused: the confirming solve cannot reuse the setup's face ids on the rebuilt part ({ex_}). Re-inspect the rebuilt part (inspect_part), resubmit the setup with its face ids, and do not trust a pass on the old ids. Nothing was changed.")
        blob = json.dumps(remap_setup(SO["setup"], mp), indent=2).encode("utf-8"); oskit.save(path("setup.json"), blob)
        SO["remapped_sha"] = hashlib.sha256(blob).hexdigest(); SO["face_map"] = {str(k): int(v) for k, v in mp.items()}  # job_results names the changed ids
        log(f"setup face ids remapped to the rebuilt part: {len(mp)} face(s)" + ("; changed " + ", ".join(f"{k} -> {v}" for k, v in mp.items() if k != v) if any(k != v for k, v in mp.items()) else ", none changed"))
    open(so_p, "w", encoding="utf-8").write(json.dumps(SO, indent=1))
    built_sol = import_step(path("cad", "part.step")).solids()
    if len(built_sol) != 1: die(2, f"built Part has {len(built_sol)} solids: cad/part.step must be one solid. Nothing was kept.")
    bV, badv = dfm.check_part(built_sol[0], dict(L), B, json.load(open(path("setup.json"), encoding="utf-8")))  # the built Part's own DFM measurement (dfm.py), not recon's pre-build estimate
    bworst = built_checks(bV)
    R = json.load(open(path("recon.json"), encoding="utf-8"))
    mk = lambda v: f"{v:.4g} kg" if v is not None else "n/a"
    lay_vf, lay_m = tj.get("volume_fraction"), tj.get("mass_kg"); tgt = tj.get("volume_fraction_target")
    built_vf, built_m = R["volume_fraction"], R["mass_kg"]
    # one volume for the built Part everywhere: the written cad/part.step measured as export.py measures it for props.json
    # (the console Mass), not the in-memory solid before the STEP round trip (0.03 % apart); fraction and mass scale with it
    import export
    vs = export.volume_of(built_sol[0])
    try: vs = float(json.load(open(path("cad", "props.json"), encoding="utf-8"))["volume_mm3"]) or vs  # the engine's measurement of this STEP (the console Mass), exactly
    except (OSError, ValueError, KeyError, TypeError): pass
    if R.get("volume_mm3") and vs > 0:
        k = vs / R["volume_mm3"]; built_vf = built_vf * k if built_vf is not None else None; built_m = built_m * k if built_m is not None else None
        R.update(volume_mm3=vs, volume_fraction=built_vf, mass_kg=built_m)
    warns = list(R["warnings"])
    if tgt is not None and built_vf is not None and abs(built_vf / tgt - 1) > 0.02:  # plain warning: the Part is not the layout the optimiser gave
        warns.append(f"the built Part misses the volume fraction target: {built_vf:.4f} against {fmtv(tgt)} ({(built_vf / tgt - 1) * 100:+.1f}%, tolerance 2%); the Part is not the optimised layout")
    R["warnings"] = warns; json.dump(R, open(path("recon.json"), "w", encoding="utf-8"), indent=1)  # the console Recon card reads recon.json warnings, so the missed-target warning goes in too
    params = ", ".join(f"{k} {fmtv(v)}" for k, v in R["params"].items()) if isinstance(R["params"], dict) else fmtv(R["params"])
    t = ["## Recon (topology layout to Part)", "", f"Mode {mode}, process {L['process']}. DFM limits from dfm.py: web {fmtv(L.get('min_web_mm'))} mm, inside corner radius {fmtv(L.get('inside_corner_r_mm'))} mm, "
         f"slot {fmtv(L.get('min_slot_mm'))} mm, hole {fmtv(L.get('min_hole_d_mm'))} mm. Params: {params}.", "",
         f"Base body: {'native sketch + extrude (the mid-thickness section reproduces the domain within 0.1%)' if meta['base'] == 'sketch' else 'import of cad/domain.step'}. "
         f"{R['loops']} cutout(s) from {R.get('seed_loops', 0)} seed loop(s). Volume fraction {built_vf:.4f} of the domain (topology layout {fmtv(round(lay_vf, 4)) if lay_vf is not None else 'n/a'}), mass {mk(built_m)}, {R['solids']} solid(s).", "",
         f"Built Part against the layout: volume fraction {built_vf:.4f} against target {fmtv(tgt)} (layout {fmtv(round(lay_vf, 4)) if lay_vf is not None else 'n/a'}); mass {mk(built_m)} against layout {mk(lay_m)}.", ""]
    t += [f"Checked on the built Part with dfm.py (the DFM step's own checker): {'clean' if not bV else str(len(bV)) + ' violation(s)'}.", ""]
    t += ["| DFM rule | Limit | How | Measured on the built Part |", "|---|---|---|---|"] + [f"| {a['rule']} | {fmtv(a.get('limit', ''))} | {a['how']} | {fmtv(bworst.get(a['rule'][:-3], 'meets limit') if a['rule'].endswith('_mm') else 'n/a')} |" for a in R["dfm_applied"]] + [""]
    if R["dropped"]: t += ["| Dropped | Why |", "|---|---|"] + [f"| {d['what']} | {d['why']} |" for d in R["dropped"]] + [""]
    t += [f"Warning: {w_}" for w_ in warns] + ([""] if warns else [])
    t += ["The Part is rebuilt from the topology layout; its CAD files are in cad/."]  # no developer note, no stale Next step
    splice_report(path("report.md"), "recon", "\n".join(t), fix=lambda old: old.replace(TOPO_LAYOUT_LINE, "Rebuilt as a Part: see the Recon block below."))  # the layout is now a rebuilt, solved Part
    if tj: json.dump(dict(tj, built_volume_fraction=built_vf, built_mass_kg=built_m), open(path("fea", "topo", "topo.json"), "w", encoding="utf-8"), indent=2)  # topo_lines in mcp_server shows the built Part next to the layout
    for w_ in warns: log(f"WARNING: {w_}")
    log(f"done: {R['loops']} cutouts, volume fraction {built_vf:.4f}, mass {mk(built_m)}, {len(R['dropped'])} dropped, measured {R['measured']}")
    sys.exit(0)

def main(PD):  # structural cleanup: only exit 0 keeps the new part; die(), ValueError, any exception or Ctrl-C after cad/ was touched restores it
    st = {}
    try: run(PD, st)
    except BaseException as e:
        if st.get("restore") and not (isinstance(e, SystemExit) and not e.code):
            try: st["restore"]()
            except Exception as e2: print(f"[recon] restore failed: {e2!r}", flush=True)
        raise

if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # UTF-8 stdout whatever the Windows code page
    PD = os.path.abspath(sys.argv[1])
    try: main(PD)
    except SystemExit: raise
    except Exception:
        msg = "unexpected failure: " + " | ".join(traceback.format_exc().strip().splitlines()[-4:])
        log_line(os.path.join(PD, "log.jsonl"), "recon", msg)
        print(f"[recon] {msg}", flush=True); sys.exit(2)
