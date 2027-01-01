"""Recon check: synthetic unit tests (no FEA: spline corner relaxation + non-prismatic 3D domain_2d shadow/keepout), plus the BESO layout of
parts/recon-cantilever-01 (80 x 40 x 4 mm plate, vf 0.5, extrude z, laser cut) through recon.py run natively with pixi, in temp copies, when present.
Checks: exit 0, one solid, DFM limits met on the final cutouts (web, corner radius, hole), volume fraction near the layout's, native base sketch,
features.json rebuilds to exactly the analysed volume (no drift), the iso knob changes the geometry (size.py can drive it), coarse compliance within 15%
of the BESO layout's, and the mesh_3d path (SLS brief, no extrude) gives one solid with an import-only IR that the engine meshes and solves;
mesh_3d for a CNC brief is refused with exit 6 and nothing is written (cad/part.py untouched), --allow-mesh-3d overrides.
Usage (from the repository folder): pixi run python tests/test_recon.py [--unit]   (`--check <part_dir>` and `--run-unit` are called by the test itself)"""
import json, os, shutil, subprocess, sys, tempfile, time
import testkit

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(APP, "parts", "recon-cantilever-01")
FILES = ("brief.json", "setup.json", os.path.join("fea", "topo", "density.json"), os.path.join("fea", "topo", "part-coarse.inp"), os.path.join("fea", "topo", "topo.json"))

def check(d):  # subprocess side: geometry checks that need build123d
    sys.path.insert(0, APP); import recon, export
    R, ir, pr = (json.load(open(os.path.join(d, *f))) for f in (("recon.json",), ("cad", "features.json"), ("cad", "props.json")))
    v = export.volume_of(recon.solid(ir, os.path.join(d, "cad")))
    k = d + "-knob"; shutil.copytree(d, k)
    os.chdir(os.path.join(k, "cad")); vk = export.volume_of(recon.build({"iso": 0.35}))
    return {"R": R, "first_node": ir["nodes"][0]["type"], "engine_step": ir.get("engine_step"), "ir_vol_err": abs(v / pr["volume_mm3"] - 1), "iso035_vs_05": vk / pr["volume_mm3"]}

def run_unit():  # subprocess side: fast synthetic regression checks (no FEA, no external fixture)
    import numpy as np, shapely
    from shapely.geometry import Polygon, Point, box
    from build123d import Box, Cylinder, Align, Location, export_step, import_step, Plane, Face
    sys.path.insert(0, APP); import recon, dfm
    dfm.np = np
    # 1. Spline corner relaxation: must reach rc on sharp corners, tight U-tips, C-notches (concave kink overshoot) and larger mill radii
    ring_cases = [
        ("sharp_box_r1", box(0, 0, 10, 6), 1.0, 0.4),
        ("u_tongue_r1", Point(0, 0).buffer(1.08, quad_segs=32).union(Point(6, 0).buffer(1.08, quad_segs=32)).convex_hull, 1.0, 0.4),
        ("c_notch_r1", Polygon([(0, 0), (12, 0), (12, 3), (4, 3), (3.5, 5), (12, 5), (12, 10), (0, 10)]).buffer(-1.08, quad_segs=32).buffer(1.08, quad_segs=32), 1.0, 0.4),
        ("l_mill_r3175", box(0, 0, 30, 25).difference(box(14, 12, 31, 26)).buffer(-1.08 * 3.175, quad_segs=32).buffer(1.08 * 3.175, quad_segs=32), 3.175, 1.2),
    ]
    for name, poly, rc, s in ring_cases:
        pts = recon.smooth_ring(poly, rc, s)
        rmin = recon.spline_curv(np.array(pts, float))[0]
        assert rmin >= rc, f"{name}: rmin {rmin:.4f} < {rc}"
    print("smooth_ring corner relaxation (sharp, U-tongue, C-notch, R3.175): PASS")

    # 2. Non-prismatic 3D domain_2d: flange + twin side webs (absent at y=0) + transverse cable bore at y=0
    fl = Box(16, 80, 60, align=(Align.MIN, Align.CENTER, Align.CENTER))
    w1 = Box(40, 10, 40).moved(Location((35, 21, 0)))
    w2 = Box(40, 10, 40).moved(Location((35, -21, 0)))
    hole = Cylinder(8.0, 26, rotation=(0, 90, 0)).moved(Location((8, 0, 0)))
    dom = (fl + w1 + w2) - hole
    d = tempfile.mkdtemp(prefix="recon-unit-")
    try:
        cad_d = os.path.join(d, "cad"); os.makedirs(cad_d)
        step = os.path.join(cad_d, "domain.step"); export_step(dom, step); dom = import_step(step)
        bb = dom.bounding_box(); lo3, hi3 = recon.v3(bb.min), recon.v3(bb.max)
        ea, u, w = 1, 2, 0; e3 = np.eye(3)
        o3 = np.zeros(3); o3[ea] = lo3[ea]; pl = {"origin": o3.tolist(), "normal": e3[ea].tolist(), "x_dir": e3[u].tolist()}
        _, xd, yd, _ = recon.frame(pl); mid = 0.5 * (lo3 + hi3); diag = float(np.linalg.norm(hi3 - lo3))
        sec_mid = dom & Face.make_rect(4 * diag, 4 * diag, Plane(origin=tuple(mid), x_dir=tuple(xd), z_dir=tuple(e3[ea])))
        D_mid = recon.loops_poly(recon.sec_loops(sec_mid, o3, xd, yd))
        D_full, K3 = recon.domain_2d(dom, pl, ea, lo3, hi3, D_mid)
        # Full shadow must include the off-midplane side webs (x in [16, 55], z in [-20, 20], area +1560) and cable-bore backing (+256)
        assert D_full.area > D_mid.area + 1500, f"D_full {D_full.area:.1f} should exceed D_mid {D_mid.area:.1f}"
        assert not K3.is_empty and K3.area > 200, f"expected K3 to cover transverse cable bore + x=16 step, got area {K3.area:.1f}"
        # Synthetic density field with a void spanning across x=16 and the cable bore (z in [-18, 18], x in [4, 30])
        gu = np.linspace(-35, 35, 71); gw = np.linspace(-5, 60, 66); GU, GW = np.meshgrid(gu, gw, indexing="ij")
        F = np.where((np.abs(GU) < 18) & (GW > 4) & (GW < 30), 0.1, 1.0)
        L = {"min_web_mm": 0.8, "min_wall_mm": 0.8, "inside_corner_r_mm": 1.0, "min_slot_mm": 1.0, "min_hole_d_mm": 1.0}
        M = {"mode": "profile_2d", "limits": L, "rho": None, "ms": 4.0, "domain_volume_mm3": dom.volume, "warnings": [],
             "cyclic": None, "mirror": [], "base": "import", "base_nodes": [{"id": "base", "type": "import", "step": "cad/domain.step"}],
             "plane": pl, "params": {"iso": 0.5, "web_mm": 0.8, "corner_r_mm": 1.0}}
        Z = {"F": F, "gu": gu, "gw": gw, "D": np.frombuffer(shapely.to_wkb(D_full), np.uint8), "K": np.frombuffer(shapely.to_wkb(K3.simplify(0.01)), np.uint8)}
        ir, info = recon.profile_ir(Z, M, M["params"])
        assert info["loops"] >= 2, f"expected cutouts split cleanly across step/bore, got {info['loops']}"
        assert info["measured"]["min_corner_r_mm"] >= 1.0, info["measured"]
        assert info["measured"]["min_web_mm"] >= 0.8, info["measured"]
        part = recon.solid(ir, cad_d)
        assert len(part.solids()) == 1 and part.is_valid, f"invalid rebuilt solid: solids={len(part.solids())}"
        out_step = os.path.join(d, "part.step"); export_step(part, out_step); p2 = import_step(out_step)
        G = dfm.Geo(p2.solids()[0]); wc = dfm.wall_check(G, L, G.samples())
        assert len(wc) == 0, f"unexpected min_wall violations on non-prismatic recon: {wc}"
        print(f"domain_2d non-prismatic shadow + keepout (D {D_full.area:.0f} vs mid {D_mid.area:.0f}, {info['loops']} loops, rmin {info['measured']['min_corner_r_mm']}, web {info['measured']['min_web_mm']}, 0 min_wall): PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # 2b. Keep region whose boundary meets the domain edge curved (loop-01 ZB6 nodes on the x=16 face): a notch beside it must not leave an
    # overhanging lip at the edge that dfm's inward ray from the edge face grazes (was min_wall 0.134 mm on loop-01-spindle-bracket/analyses/topo)
    pl_e = {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]}
    bx = [[{"kind": "line", "p0": p0, "p1": p1} for p0, p1 in [([0, 0], [60, 0]), ([60, 0], [60, 40]), ([60, 40], [0, 40]), ([0, 40], [0, 0])]]]
    gu = np.linspace(-10, 70, 81); gw = np.linspace(-10, 50, 61); GU, GW = np.meshgrid(gu, gw, indexing="ij")
    L = {"min_web_mm": 0.8, "min_wall_mm": 0.8, "inside_corner_r_mm": 1.0, "min_slot_mm": 1.0, "min_hole_d_mm": 1.0}
    M = {"mode": "profile_2d", "limits": L, "rho": None, "ms": 4.0, "domain_volume_mm3": 24000.0, "warnings": [], "cyclic": None, "mirror": [], "base": "sketch", "plane": pl_e,
         "base_nodes": [{"id": "sk_base", "type": "sketch", "plane": pl_e, "loops": bx}, {"id": "base", "type": "extrude", "sketch": "sk_base", "op": "new", "end": "blind", "depth": 10.0}],
         "params": {"iso": 0.5, "web_mm": 0.8, "corner_r_mm": 1.0}}
    K_e = Point(30, 40.5).buffer(2.0, quad_segs=32).union(box(0, 0, 8, 40))  # disc bulging over the edge: HEAD 2dcb59c left a lip, min_wall 0.601 at mid-depth
    Z = {"F": np.where((GU > 30) & (GU < 45) & (GW > 22), 0.1, 1.0), "gu": gu, "gw": gw, "D": np.frombuffer(shapely.to_wkb(box(0, 0, 60, 40)), np.uint8), "K": np.frombuffer(shapely.to_wkb(K_e), np.uint8)}
    L.update(corner_r_depth_ratio=1 / 3, thickness_mm=10.0)  # cnc_3axis: r 1.08 < 10 / 3 / 2 must warn (loop-05 90 mm deep cutouts had warnings: [])
    ir, info = recon.profile_ir(Z, M, M["params"])
    d = tempfile.mkdtemp(); out_step = os.path.join(d, "part.step"); export_step(recon.solid(ir), out_step)  # dfm.py reads the exported STEP
    G = dfm.Geo(import_step(out_step).solids()[0]); S = G.samples(); shutil.rmtree(d, ignore_errors=True)
    m = np.abs(S[0][:, 2] - 5) < 4.5  # the lip runs the full depth; skip wall samples within 0.5 mm of top/bottom, where a tilted tessellation chord's ray exits the 10 mm plate early
    wc = dfm.wall_check(G, L, [a[m] for a in S])
    assert info["measured"].get("notches") and not wc, f"notch beside an edge keep region: {info['measured']}, min_wall {wc}"
    assert any("corner_r_depth_ratio" in w for w in info["warnings"]), info["warnings"]
    print(f"notch beside a keep region on the domain edge ({info['loops']} loop(s), {info['measured']['notches']} notch, 0 min_wall, depth-ratio warning): PASS")
    M2 = {**M, "uw": "zx", "limits": {k: v for k, v in L.items() if k not in ("corner_r_depth_ratio", "thickness_mm")}}  # extrude y: sketch (u, w) = (z, x)
    Z2 = {**Z, "F": np.where((np.abs(GU - 20) < 1) & (np.abs(GW - 15) < 1), 0.1, 1.0), "K": np.frombuffer(shapely.to_wkb(Point(50, 5).buffer(1.0)), np.uint8)}
    _, i2 = recon.profile_ir(Z2, M2, M2["params"]); what = " ".join(x["what"] for x in i2["dropped"])
    assert "(z=20.0, x=15.0)" in what, i2["dropped"]
    print(f"dropped void named by model axes ({what}): PASS")

    # 3. Narrow & partial-depth keepout preservation (keep_2d): Gaussian FK blur must never erase small keep bosses
    from scipy.ndimage import gaussian_filter
    xs = np.linspace(-30, 80, 23); ys = np.linspace(-25, 25, 11); zs = np.linspace(0, 20, 5)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij"); nx, ny, nz = gx.shape
    xyz = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]); ids = np.arange(1, len(xyz) + 1, dtype=np.int64)
    idx3 = lambda i, j, k: i * ny * nz + j * nz + k + 1
    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c000, c100, c010, c110 = idx3(i,j,k), idx3(i+1,j,k), idx3(i,j+1,k), idx3(i+1,j+1,k)
                c001, c101, c011, c111 = idx3(i,j,k+1), idx3(i+1,j,k+1), idx3(i,j+1,k+1), idx3(i+1,j+1,k+1)
                tets += [(c000,c100,c110,c111), (c000,c110,c010,c111), (c000,c010,c011,c111), (c000,c011,c001,c111), (c000,c001,c101,c111), (c000,c101,c100,c111)]
    tets = np.array(tets, dtype=np.int64); ms_u = 5.5
    # Big hub at (0,0) r<=15 + narrow boss at (65,0) r<=5 (z in [0,10], partial depth!)
    hub = ids[np.hypot(xyz[:, 0], xyz[:, 1]) <= 15.0]
    narrow = ids[(np.hypot(xyz[:, 0] - 65.0, xyz[:, 1]) <= 5.0) & (xyz[:, 2] <= 10.1)]
    sets = {"HUB": hub, "ZDW": narrow}
    kept_u = (np.isin(tets, hub).sum(1) >= 3) | (np.isin(tets, narrow).sum(1) >= 3)
    X4 = xyz[tets - 1]; ctr = X4.mean(1); vol = np.abs(np.einsum("ij,ij->i", np.cross(X4[:,1]-X4[:,0], X4[:,2]-X4[:,0]), X4[:,3]-X4[:,0])) / 6
    hu = ms_u / 2; ku = int(np.ceil(85 / hu)) + 3; gu_u = hu * np.arange(-ku, ku + 1); gw_u = hu * np.arange(-ku, ku + 1)
    iu, iw = np.rint((ctr[:, 0] - gu_u[0]) / hu).astype(int), np.rint((ctr[:, 1] - gw_u[0]) / hu).astype(int)
    den = np.zeros((len(gu_u),) * 2); nk = np.zeros_like(den); np.add.at(den, (iu, iw), vol); np.add.at(nk, (iu, iw), vol * kept_u)
    den_s, nk_s = gaussian_filter(den, 1.0), gaussian_filter(nk, 1.0)
    FK_u = np.where(den_s > 1e-9 * den_s.max(), nk_s / np.maximum(den_s, 1e-300), 0.0)
    K_blur = recon.iso_region(gu_u, gw_u, FK_u, 0.5, 2.0)
    assert Point(65.0, 0.0).distance(K_blur) > 5.0, f"expected Gaussian FK to erase narrow partial-depth ZDW, got dist {Point(65.0, 0.0).distance(K_blur)}"
    K_fix = recon.keep_2d(ids, xyz, tets, sets, 0, 1, ms_u, FK_u, gu_u, gw_u)
    zdw_d = max(Point(float(p[0]), float(p[1])).distance(K_fix) for p in xyz[narrow - 1])
    assert zdw_d == 0.0, f"keep_2d missed ZDW node by {zdw_d:.4f} mm"
    GU_u, GW_u = np.meshgrid(gu_u, gw_u, indexing="ij")
    D_u = box(-30, -25, 80, 25)
    L_u = {"min_web_mm": 0.8, "min_wall_mm": 0.8, "inside_corner_r_mm": 1.0, "min_slot_mm": 1.0, "min_hole_d_mm": 1.0}
    M_u = {"mode": "profile_2d", "limits": L_u, "rho": None, "ms": ms_u, "domain_volume_mm3": 1.0, "warnings": [], "cyclic": None, "mirror": [],
           "base": "import", "base_nodes": [], "plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
           "params": {"iso": 0.5, "web_mm": 0.8, "corner_r_mm": 1.0}}
    # Case 3a: connected web between HUB and ZDW (y in [-4, 4]) -> 1 held component, ZDW preserved with web >= 0.8
    F_conn = np.where((np.hypot(GU_u, GW_u) <= 18) | (np.hypot(GU_u - 65, GW_u) <= 8) | ((GU_u >= 0) & (GU_u <= 65) & (np.abs(GW_u) <= 4)), 1.0, 0.1)
    _, ic = recon.profile_ir({"F": F_conn, "gu": gu_u, "gw": gw_u, "D": np.frombuffer(shapely.to_wkb(D_u), np.uint8), "K": np.frombuffer(shapely.to_wkb(K_fix), np.uint8)}, M_u, M_u["params"])
    assert ic["held_components"] == 1 and ic["measured"]["min_web_mm"] >= 0.8, ic
    # Case 3b: ZDW surrounded by void -> preserved as island (web >= 0.8, never cut away) and flagged held_components == 2 (exit 7 in main)
    F_disc = np.where((np.hypot(GU_u, GW_u) <= 18) | (np.hypot(GU_u - 65, GW_u) <= 6), 1.0, 0.1)
    _, id_ = recon.profile_ir({"F": F_disc, "gu": gu_u, "gw": gw_u, "D": np.frombuffer(shapely.to_wkb(D_u), np.uint8), "K": np.frombuffer(shapely.to_wkb(K_fix), np.uint8)}, M_u, M_u["params"])
    assert id_["held_components"] == 2 and id_["measured"]["min_web_mm"] >= 0.8, id_
    print(f"keep_2d narrow+partial-depth keepout (blur dist {Point(65,0).distance(K_blur):.1f} -> fix {zdw_d:.1f}; conn hc={ic['held_components']} web={ic['measured']['min_web_mm']}; disc hc={id_['held_components']} web={id_['measured']['min_web_mm']}): PASS")

    # 4. Periodic B-spline cutout volume accuracy: export.volume_of() avoids OCCT BRepGProp drift
    import export
    pl_b = {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]}
    th = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    r_sp = 18.0 + 4.5 * np.cos(3 * th) + 2.0 * np.sin(5 * th)  # non-convex periodic B-spline pocket
    sp_pts = [[float(r_sp[i] * np.cos(th[i])), float(r_sp[i] * np.sin(th[i]))] for i in range(len(th))]
    # Exact area of closed spline estimated via fine 720-point curve sampling on the actual OCC BSpline edge
    ir_b = {"version": 1, "units": "mm", "nodes": [
        {"id": "sk0", "type": "sketch", "plane": pl_b, "loops": [[{"kind": "line", "p0": [-35, -35], "p1": [35, -35]}, {"kind": "line", "p0": [35, -35], "p1": [35, 35]}, {"kind": "line", "p0": [35, 35], "p1": [-35, 35]}, {"kind": "line", "p0": [-35, 35], "p1": [-35, -35]}]]},
        {"id": "base", "type": "extrude", "sketch": "sk0", "op": "new", "end": "blind", "depth": 10.0, "both": False},
        {"id": "sk1", "type": "sketch", "plane": pl_b, "loops": [[{"kind": "spline", "points": sp_pts, "closed": True}]]},
        {"id": "cut1", "type": "extrude", "sketch": "sk1", "op": "cut", "end": "through_all", "both": True},
    ]}
    p_sp = recon.solid(ir_b)
    # True cutout area from fine polyline sampling of the spline edge (720 pts)
    e_sp = recon.sketch_faces(ir_b["nodes"][2])[0][0][0].edges()[0]
    q_sp = np.array([[p.X, p.Y] for p in (e_sp.position_at(t) for t in np.linspace(0, 1, 720, endpoint=False))])
    a_cut = 0.5 * abs(np.dot(q_sp[:, 0], np.roll(q_sp[:, 1], -1)) - np.dot(q_sp[:, 1], np.roll(q_sp[:, 0], -1)))
    v_true = (70.0 * 70.0 - a_cut) * 10.0
    v_tri = export.volume_of(p_sp)
    assert abs(v_tri / v_true - 1) < 1e-3, f"export.volume_of {v_tri:.2f} vs true {v_true:.2f} (brep {p_sp.volume:.2f})"
    print(f"periodic B-spline cutout volume_of ({v_tri:.1f} vs true {v_true:.1f}, err {100*(v_tri/v_true-1):+.4f}%, brep {p_sp.volume:.1f}): PASS")

    # 4b. A brief.json that is not a JSON object is invalid input (exit 5), not an unexpected failure (exit 2)
    d = tempfile.mkdtemp(prefix="recon-brief-")
    try:
        os.makedirs(os.path.join(d, "cad")); os.makedirs(os.path.join(d, "fea", "topo"))
        json.dump({"topology": {"extrude": "z"}}, open(os.path.join(d, "setup.json"), "w")); json.dump([1], open(os.path.join(d, "brief.json"), "w"))
        open(os.path.join(d, "fea", "topo", "density.json"), "w").write("[1]")
        r = subprocess.run([sys.executable, os.path.join(APP, "recon.py"), d], capture_output=True, text=True)
        assert r.returncode == 5 and "brief.json must be a JSON object" in r.stdout, (r.returncode, r.stdout[-400:], r.stderr[-400:])
        print("brief.json that is a JSON list: exit 5: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # 5. A failing cad/domain.py (exit 2) restores cad/part.py and leaves no params.json behind (CONTRACT: anything but 0 leaves cad/part.py as it was)
    d = tempfile.mkdtemp(prefix="recon-dfail-")
    try:
        os.makedirs(os.path.join(d, "cad")); os.makedirs(os.path.join(d, "fea", "topo"))
        src = "raise RuntimeError('domain boom')\n"; open(os.path.join(d, "cad", "part.py"), "w").write(src)
        json.dump({"topology": {"extrude": "z"}}, open(os.path.join(d, "setup.json"), "w")); json.dump([1], open(os.path.join(d, "fea", "topo", "density.json"), "w"))
        nd = "\n".join(f"{i + 1}, {x}, {y}, {z}" for i, (x, y, z) in enumerate([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)] * 2 + [(0, 0, 0)] * 2))
        open(os.path.join(d, "fea", "topo", "part-coarse.inp"), "w").write(f"*NODE\n{nd}\n*ELEMENT, TYPE=C3D10, ELSET=E\n1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\n*NSET, NSET=FIX\n1\n")
        r = subprocess.run([sys.executable, os.path.join(APP, "recon.py"), d], capture_output=True, text=True)
        cad = os.listdir(os.path.join(d, "cad"))
        assert r.returncode == 2 and "domain.py failed" in r.stdout, (r.returncode, r.stdout[-600:], r.stderr[-600:])
        assert open(os.path.join(d, "cad", "part.py")).read() == src and "domain.py" not in cad and "params.json" not in cad, cad
        print(f"failing cad/domain.py: exit 2, cad/part.py restored, cad = {sorted(cad)}: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # 6. mesh_3d on a synthetic Kuhn-grid layout (30x20x20 domain, 5 mm cells, SLS): a void sealed inside the layout is filled (no false exit 7),
    #    and two blocks touching at one vertex are joined into one solid (no exit 2); bugs.md:8/9 regressions
    nx, ny, nz, h = 6, 4, 4, 5.0
    nid = lambda i, j, k: 1 + i + (nx + 1) * (j + (ny + 1) * k)
    perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    def kuhn(cells):  # cells: (i, j, k) -> kept; 6 conforming tets per cell along the main diagonal
        el, x = [], []
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    for pa in perms:
                        c = [i, j, k]; t = [nid(*c)]
                        for a in pa: c[a] += 1; t.append(nid(*c))
                        el.append(t); x.append(1.0 if cells(i, j, k) else 0.0)
        return el, x
    for name, cells, want in (("sealed", lambda i, j, k: (i, j, k) != (2, 1, 1), "filled 6 void"),
                              ("vertex", lambda i, j, k: (i <= 2 and j <= 1 and k <= 1) or (i >= 3 and j >= 2 and k >= 2), "non-manifold edges and vertices")):
        d = tempfile.mkdtemp(prefix=f"recon-{name}-")
        try:
            os.makedirs(os.path.join(d, "cad")); os.makedirs(os.path.join(d, "fea", "topo"))
            open(os.path.join(d, "cad", "part.py"), "w").write("from build123d import Box, Align\npart = Box(30, 20, 20, align=(Align.MIN, Align.MIN, Align.MIN))\n")
            json.dump({"process": "SLS nylon", "material": "PA12"}, open(os.path.join(d, "brief.json"), "w")); json.dump({"topology": {}}, open(os.path.join(d, "setup.json"), "w"))
            el, x = kuhn(cells); json.dump(x, open(os.path.join(d, "fea", "topo", "density.json"), "w"))
            nd = "\n".join(f"{nid(i, j, k)}, {i * h}, {j * h}, {k * h}" for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1))
            es = "\n".join(", ".join(map(str, [e + 1, *t, *t, t[0], t[1]])) for e, t in enumerate(el))
            fx = ", ".join(str(nid(0, j, k)) for k in range(nz + 1) for j in range(ny + 1)); ld = ", ".join(str(nid(nx, j, k)) for k in range(nz + 1) for j in range(ny + 1))
            open(os.path.join(d, "fea", "topo", "part-coarse.inp"), "w").write(f"*NODE\n{nd}\n*ELEMENT, TYPE=C3D10, ELSET=E\n{es}\n*NSET, NSET=FIX\n{fx}\n*NSET, NSET=LOAD\n{ld}\n")
            r = subprocess.run([sys.executable, os.path.join(APP, "recon.py"), d], capture_output=True, text=True)
            pr = json.load(open(os.path.join(d, "cad", "props.json"))) if r.returncode == 0 else {}
            assert r.returncode == 0 and want in r.stdout and pr.get("solids") == 1, (name, r.returncode, pr, r.stdout[-800:], r.stderr[-600:])
            assert name != "sealed" or abs(pr["volume_mm3"] - 12000) < 1, pr
            print(f"mesh_3d {name}: exit 0, 1 solid of {pr['volume_mm3']:.1f} mm3, log has {want!r}: PASS")
        finally:
            shutil.rmtree(d, ignore_errors=True)
    # cut_done: a boolean that left the cutout's material in place (loop-16 bad spline seam) is detected, a real cut passes
    blk = Box(40, 20, 10); sk = {"plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]}, "loops": [[{"kind": "circle", "center": [0, 0], "r": 5}]]}
    hole = blk.cut(Cylinder(5, 30))
    assert not recon.cut_done(blk, blk, sk, np.array([0, 0, 1.0]), np.array([0, 0, 0.0])) and recon.cut_done(blk, hole, sk, np.array([0, 0, 1.0]), np.array([0, 0, 0.0]))
    print("recon.cut_done: untouched block flagged, drilled block accepted: PASS")

    # fuzzy_cut + solid(): a plain cut that cut_done flags (OCC dropped it, loop-16) is redone with the fuzzy boolean before the seam is moved
    import math
    fz = recon.fuzzy_cut(blk, Cylinder(5, 30))
    assert len(fz.solids()) == 1 and abs(fz.volume - hole.volume) < 1.0, (fz.volume, hole.volume)
    sq = [{"kind": "line", "p0": [-20, -10], "p1": [20, -10]}, {"kind": "line", "p0": [20, -10], "p1": [20, 10]}, {"kind": "line", "p0": [20, 10], "p1": [-20, 10]}, {"kind": "line", "p0": [-20, 10], "p1": [-20, -10]}]
    ir_f = {"nodes": [{"id": "s0", "type": "sketch", "plane": sk["plane"], "loops": [sq]}, {"id": "b", "type": "extrude", "sketch": "s0", "op": "new", "end": "blind", "depth": 10.0, "both": False},
                      {"id": "s1", "type": "sketch", "plane": sk["plane"], "loops": sk["loops"]}, {"id": "c", "type": "extrude", "sketch": "s1", "op": "cut", "end": "through_all", "both": True}]}
    real_cd, real_fc, calls = recon.cut_done, recon.fuzzy_cut, []
    recon.cut_done = lambda *a_: (calls.append("cut_done"), len(calls) > 1)[1]  # first probe says material was left, second accepts
    recon.fuzzy_cut = lambda *a_, **k_: (calls.append("fuzzy"), real_fc(*a_, **k_))[1]
    try: pf = recon.solid(ir_f)
    finally: recon.cut_done, recon.fuzzy_cut = real_cd, real_fc
    assert calls == ["cut_done", "fuzzy", "cut_done"] and abs(pf.volume - (40 * 20 * 10 - math.pi * 25 * 10)) < 1.0, (calls, pf.volume)
    print("recon.solid: a cut flagged by cut_done is redone with fuzzy_cut before the seam moves (one fuzzy retry, cut volume exact): PASS")

    # structural cad/ restore: a recon that fails after cad/ changed leaves every file byte for byte as it was; an unconverged topo is refused before anything moves
    def box_part(topo=None):  # a 30x20x20 SLS box with a full Kuhn-grid layout: runs recon's mesh_3d path
        d_ = tempfile.mkdtemp(prefix="recon-rest-")
        os.makedirs(os.path.join(d_, "cad")); os.makedirs(os.path.join(d_, "fea", "topo"))
        open(os.path.join(d_, "cad", "part.py"), "w").write("from build123d import Box, Align\npart = Box(30, 20, 20, align=(Align.MIN, Align.MIN, Align.MIN))\n")
        open(os.path.join(d_, "cad", "params.json"), "w").write('{"w": 3}')
        json.dump({"process": "SLS nylon", "material": "PA12"}, open(os.path.join(d_, "brief.json"), "w")); json.dump({"topology": {"max_iter": 40}}, open(os.path.join(d_, "setup.json"), "w"))
        el, x = kuhn(lambda *_: True)
        json.dump(x, open(os.path.join(d_, "fea", "topo", "density.json"), "w"))
        if topo is not None: json.dump(topo, open(os.path.join(d_, "fea", "topo", "topo.json"), "w"))
        nd_ = "\n".join(f"{nid(i, j, k)}, {i * h}, {j * h}, {k * h}" for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)); es_ = "\n".join(", ".join(map(str, [e + 1, *t, *t, t[0], t[1]])) for e, t in enumerate(el))
        open(os.path.join(d_, "fea", "topo", "part-coarse.inp"), "w").write(f"*NODE\n{nd_}\n*ELEMENT, TYPE=C3D10, ELSET=E\n{es_}\n*NSET, NSET=FIX\n{nid(0, 0, 0)}\n")
        return d_
    tree = lambda d_: {os.path.relpath(os.path.join(r_, f_), d_): open(os.path.join(r_, f_), "rb").read() for r_, _, fs in os.walk(d_) for f_ in fs if f_ != "log.jsonl"}
    def run_main(d_, flags=()):  # in-process recon.main: (exit code, its output)
        import io, contextlib
        old, buf = sys.argv, io.StringIO(); sys.argv = ["recon.py", d_, *flags]
        try:
            with contextlib.redirect_stdout(buf):
                try: recon.main(d_); code = 0
                except SystemExit as e_: code = e_.code
                except Exception as e_: code = f"exception {e_!r}"
        finally: sys.argv = old
        return code, buf.getvalue()
    real_run, real_sz = subprocess.run, np.savez
    def eng_fail(cmd, *a_, **k_):  # the engine's face build after recon wrote cad/part.py fails (rc 3); everything else runs for real
        if any(str(c_).endswith("engine.py") for c_ in cmd): return subprocess.CompletedProcess(cmd, 3, "", "boom")
        return real_run(cmd, *a_, **k_)
    def boom(*a_, **k_): raise RuntimeError("injected boom")
    for name, attr, fake, want_code, want_log in (("die(), engine build rc 3", "run", eng_fail, 2, "build failed"), ("unexpected exception while writing cad/recon.npz", "savez", boom, "exception RuntimeError('injected boom')", "")):
        d = box_part(); before = tree(d)
        try:
            if attr == "run": subprocess.run = fake
            else: np.savez = fake
            code, out = run_main(d)
        finally: subprocess.run, np.savez = real_run, real_sz
        try:
            assert code == want_code and want_log in out, (code, out[-600:])
            after = tree(d); assert after == before, ("cad/ changed after a failed recon", sorted(set(after) ^ set(before)), [k for k in before if k in after and before[k] != after[k]])
            print(f"recon failure after the move ({name}): cad/part.py, params.json and every file byte-identical, no recon outputs: PASS")
        finally: shutil.rmtree(d, ignore_errors=True)
    d = box_part({"converged": False, "iterations": 40}); before = tree(d)
    try:
        code, out = run_main(d)
        assert code == 7 and "40 iterations" in out and "max_iter" in out and tree(d) == before and not os.path.exists(os.path.join(d, "cad", "domain.py")), (code, out[-500:])
        print("unconverged topo (converged false, 40 iterations): exit 7 naming iterations and max_iter, nothing changed: PASS")
        subprocess.run = eng_fail
        try: code2, out2 = run_main(d, ("--allow-unconverged",))
        finally: subprocess.run = real_run
        assert code2 == 2 and "refused" not in out2 and tree(d) == before, (code2, out2[-400:])
        print("unconverged topo with --allow-unconverged: not refused, runs on to the stubbed engine failure, cad/ restored: PASS")
    finally: shutil.rmtree(d, ignore_errors=True)
    # the setup's region face ids are remapped to the rebuilt part by geometry; an ambiguous, missing or duplicate match is refused
    F = lambda i, t, a, c, n, bb: {"id": i, "type": t, "area_mm2": a, "centroid": c, "normal": n, "bbox": bb}
    orig = [F(1, "Plane", 400.0, [0, 0, 0], [0, 0, 1], [-10, -10, 0, 10, 10, 0]), F(2, "Plane", 400.0, [0, 0, 4], [0, 0, -1], [-10, -10, 4, 10, 10, 4]),
            F(3, "Cylinder", 120.0, [20, 0, 2], None, [18, -3, 0, 22, 3, 4])]
    new = [F(11, "Plane", 400.0, [0, 0, 0], [0, 0, 1], [-10, -10, 0, 10, 10, 0]), F(12, "Plane", 400.0, [0, 0, 4], [0, 0, -1], [-10, -10, 4, 10, 10, 4]),
           F(13, "Cylinder", 118.0, [20, 0.5, 2], None, [18, -3, 0, 22, 3, 4])]
    setup = {"regions": {"base": {"faces": [1, 3]}, "top": {"and": [{"faces": [2]}]}}, "mating_parts": [{"name": "PLATE", "faces": [99]}], "bcs": [{"region": "base"}]}
    assert recon.face_refs(setup) == {1, 2, 3}, recon.face_refs(setup)
    mp = recon.remap_faces(orig, new, {1, 2, 3}); assert mp == {1: 11, 2: 12, 3: 13}, mp
    arc = F(14, "Cylinder", 130.0, [20, 0.8, 2], None, [16, -5, 0, 24, 5, 4]); assert recon.remap_faces(orig, new + [arc], {3}) == {3: 13}, "a bore that did not change wins over an arc of the new outline around it"
    rs = recon.remap_setup(setup, mp)
    assert rs["regions"] == {"base": {"faces": [11, 13]}, "top": {"and": [{"faces": [12]}]}} and rs["mating_parts"] == setup["mating_parts"] and rs["bcs"] == setup["bcs"], rs
    assert setup["regions"]["base"]["faces"] == [1, 3], "remap_setup must not change its input"
    def refuse(name, orig_, new_, needed_, want):
        try: recon.remap_faces(orig_, new_, needed_)
        except ValueError as ex: assert want in str(ex), (name, str(ex)); print(f"remap refused ({name}): {ex}")
        else: raise AssertionError(f"{name}: expected a refusal, got a remap")
    refuse("distractor plane within tolerance", orig, new + [F(14, "Plane", 400.0, [0, 0, 0.5], [0, 0, 1], [-10, -10, 0, 10, 10, 0])], {1}, "matches 2 face(s)")
    refuse("area changed 3x", orig, [new[0], new[1], F(13, "Cylinder", 400.0, [20, 0.5, 2], None, [18, -3, 0, 22, 3, 4])], {3}, "matches 0 face(s)")
    refuse("plane became a cylinder", orig, [new[0], new[1], F(13, "Plane", 120.0, [20, 0.5, 2], [0, 0, 1], [18, -3, 0, 22, 3, 4])], {3}, "matches 0 face(s)")
    refuse("normal turned 90 degrees", orig, [F(11, "Plane", 400.0, [0, 0, 0], [1, 0, 0], [-10, -10, 0, 10, 10, 0])], {1}, "matches 0 face(s)")
    refuse("id not on the original part", orig, new, {9}, "not a face of the original part")
    refuse("no original face list", [], new, {1}, "no face list")
    refuse("two originals, one rebuilt face", orig + [F(4, "Plane", 400.0, [0, 0, 0.2], [0, 0, 1], [-10, -10, 0, 10, 10, 0])], new, {1, 4}, "two original faces match")
    print("F2 face remap: ids remapped by type, centroid, normal and area; setup copied; distractor, area, type, normal, missing and duplicate matches refused: PASS")
    # report numbers: 4 significant figures, no raw dict or long float
    assert recon.fmtv(0.0681234) == "0.06812" and recon.fmtv(89.0912) == "89.09" and recon.fmtv(0.4) == "0.4" and recon.fmtv(12.0) == "12", (recon.fmtv(0.0681234), recon.fmtv(89.0912))
    assert recon.fmtv("n/a") == "n/a" and recon.fmtv(None) == "None" and recon.fmtv(True) == "True", "fmtv must leave non-numbers and bools as text"
    assert recon.TOPO_LAYOUT_LINE.startswith("Topology gives a layout, not a Part"), recon.TOPO_LAYOUT_LINE
    # the raised cutout corner radius is stated with the old minimum, the new radius and the reach; it never says "no action needed" (the built Part is checked by dfm.check_part)
    n12 = recon.corner_note(1.0, 1.5, 1 / 3, 4.5, False)
    assert n12.startswith("the rebuild raised the cutout inside-corner radius to 1.5 mm (from the DFM minimum of 1 mm)") and "reach, 4.5 mm" in n12 and "corner_r_depth_ratio 0.333" in n12 and "cut from one side" in n12 and "no action needed" not in n12, n12
    n12b = recon.corner_note(None, 2.0, 0.5, 4.0, True)
    assert "(from no minimum)" in n12b and "half the thickness, cut from both sides" in n12b and "to 2 mm" in n12b and "no action needed" not in n12b, n12b
    # built-Part worst value per rule, hand-worked: min of 3.2 and 2.985 is 2.985; one min_web violation at 1.1
    assert recon.built_checks([{"rule": "inside_corner_r", "value": 3.2}, {"rule": "inside_corner_r", "value": 2.985}, {"rule": "min_web", "value": 1.1}]) == {"inside_corner_r": 2.985, "min_web": 1.1} and recon.built_checks([]) == {}
    print("F12 cutout corner note: states the old minimum, the new radius and the reach, no 'no action needed': PASS")
    print("F3 built-Part worst values per rule: PASS")
    print("F29 report numbers: fmtv gives 4 significant figures and leaves text alone: PASS")

if len(sys.argv) > 2 and sys.argv[1] == "--check":
    print("CHECK " + json.dumps(check(sys.argv[2]))); sys.exit(0)
if len(sys.argv) > 1 and sys.argv[1] == "--run-unit":
    run_unit(); sys.exit(0)

tmp = tempfile.mkdtemp(prefix="recon-")
try:
    res = {}
    dk = lambda *a: testkit.run(a[0], *[os.path.join(tmp, x[len("/verify/"):]) if str(x).startswith("/verify/") else x for x in a[1:]], env={"ENGINE_LOCK": os.path.join(tmp, "engine.lock")})  # "/verify/x" means <tmp>/x
    u = dk("tests/test_recon.py", "--run-unit")
    print(u.stdout.strip())
    if u.returncode: print(u.stderr[-1200:]); sys.exit(1)
    has_fx = all(os.path.exists(os.path.join(SRC, f)) for f in FILES + (os.path.join("cad", "domain.py"),))
    if "--unit" in sys.argv[1:] or not has_fx:
        if not has_fx and "--unit" not in sys.argv[1:]: print(f"skipping recon-cantilever-01 integration (topo fixture absent in {SRC})")
        sys.exit(0)
    for name in ("part", "m3", "m3cnc"):
        dst = os.path.join(tmp, name)
        for f in FILES + (os.path.join("cad", "domain.py"),):
            os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
            shutil.copy(os.path.join(SRC, f), os.path.join(dst, "cad", "part.py") if f.endswith("domain.py") else os.path.join(dst, f))  # a fresh topo folder: domain = part.py
    b = json.load(open(os.path.join(tmp, "m3", "brief.json"))); b["process"] = "SLS nylon print"; json.dump(b, open(os.path.join(tmp, "m3", "brief.json"), "w"))
    s = json.load(open(os.path.join(tmp, "m3", "setup.json"))); s["topology"].pop("extrude"); json.dump(s, open(os.path.join(tmp, "m3", "setup.json"), "w"))
    json.dump(s, open(os.path.join(tmp, "m3cnc", "setup.json"), "w"))  # same no-extrude layout, brief stays laser cut -> profile_2d process, so make it CNC milled
    b = json.load(open(os.path.join(tmp, "m3cnc", "brief.json"))); b["process"] = "CNC milled"; json.dump(b, open(os.path.join(tmp, "m3cnc", "brief.json"), "w"))
    p0 = open(os.path.join(tmp, "m3cnc", "cad", "part.py")).read()
    t0 = time.time(); r = dk("recon.py", "/verify/part"); print(f"recon.py exit {r.returncode}, {time.time() - t0:.0f} s")
    if r.returncode: print(r.stdout[-1500:], r.stderr[-800:]); sys.exit(1)
    c = dk("tests/test_recon.py", "--check", "/verify/part"); line = [l for l in c.stdout.splitlines() if l.startswith("CHECK ")]
    if not line: print(c.stdout[-1500:], c.stderr[-800:]); sys.exit(1)
    K = json.loads(line[0][6:]); R = K["R"]; L, m = R["limits"], R["measured"]
    e = dk("engine.py", "/verify/part", "coarse")
    uy = json.load(open(os.path.join(tmp, "part", "fea", "coarse", "level.json")))["probes"]["tip_uy"] if not e.returncode else None
    Ct = json.load(open(os.path.join(SRC, "fea", "topo", "topo.json")))["compliance"]; Cr = 1000 * abs(uy) if uy is not None else None
    dfm_r = dk("dfm.py", "/verify/part")
    exp_r = dk("export.py", "/verify/part")
    chk = json.load(open(os.path.join(tmp, "part", "export", "check.json"))) if not exp_r.returncode else {}
    r3 = dk("recon.py", "/verify/m3"); R3 = json.load(open(os.path.join(tmp, "m3", "recon.json"))) if not r3.returncode else {}
    I3 = json.load(open(os.path.join(tmp, "m3", "cad", "features.json"))) if not r3.returncode else {}
    e3 = dk("engine.py", "/verify/m3", "coarse").returncode if not r3.returncode else None
    rc6 = dk("recon.py", "/verify/m3cnc"); untouched = open(os.path.join(tmp, "m3cnc", "cad", "part.py")).read() == p0 and not os.path.exists(os.path.join(tmp, "m3cnc", "cad", "domain.py"))
    rov = dk("recon.py", "/verify/m3cnc", "--allow-mesh-3d")
    res = {"one solid": R["solids"] == 1, "web >= min_web": m["min_web_mm"] >= L["min_web_mm"], "corner r >= limit": m["min_corner_r_mm"] >= L["inside_corner_r_mm"],
           "hole >= min_hole": m["min_hole_d_mm"] >= L["min_hole_d_mm"], "vf 0.45-0.62": 0.45 < R["volume_fraction"] < 0.62, "loops >= 4": R["loops"] >= 4,
           "native base sketch": K["first_node"] == "sketch", "engine_step": K["engine_step"] == "cad/part.step", "IR = analysed (1e-6)": K["ir_vol_err"] < 1e-6,
           "iso 0.35 adds material": K["iso035_vs_05"] > 1.02, "compliance within 15%": Cr is not None and abs(Cr / Ct - 1) < 0.15,
           "recon -> dfm.py clean": dfm_r.returncode == 0,
           "recon -> export.py match + dxf": exp_r.returncode == 0 and chk.get("ir_rebuild", {}).get("match") and chk.get("dxf", {}).get("match"),
           "mesh_3d: one solid, import IR": R3.get("mode") == "mesh_3d" and R3.get("solids") == 1 and [n["type"] for n in I3.get("nodes", [])] == ["import"], "mesh_3d: engine meshes and solves it": e3 == 0,
           "mesh_3d on CNC: exit 6, nothing written": rc6.returncode == 6 and untouched, "--allow-mesh-3d overrides": rov.returncode == 0}
    print(f"vf {R['volume_fraction']:.4f} (layout {R['topo_volume_fraction']:.4f})  loops {R['loops']}  measured {m}  limits web {L['min_web_mm']} r {L['inside_corner_r_mm']} hole {L['min_hole_d_mm']}")
    print(f"compliance recon {Cr and round(Cr, 2)} vs BESO layout {Ct:.2f}  IR volume error {K['ir_vol_err']:.1e}  iso 0.35 / 0.5 volume {K['iso035_vs_05']:.3f}  mesh_3d vf {R3.get('volume_fraction')}")
    for k, v in res.items(): print(f"  {k}: {'PASS' if v else 'FAIL'}")
    sys.exit(0 if all(res.values()) else 1)
finally: shutil.rmtree(tmp, ignore_errors=True)
