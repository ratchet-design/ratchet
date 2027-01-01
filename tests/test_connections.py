"""Connection benchmarks (analytic targets only): runs parts/conn-*/ through engine.py natively, each in a fresh temp copy, and checks
results.json against closed forms. Usage (from the repository folder): pixi run python tests/test_connections.py [units soft-plate soft-plate-added seat conn-bonded-01 conn-shaft-01 conn-contact-01 conn-bolt-01 conn-bearing-01 smoke-pin-k smoke-kin smoke-own-load smoke-held-loads smoke-pin-load smoke-both-held smoke-off smoke-fb-load]"""
import json, math, os, shutil, subprocess, sys, tempfile, types
import testkit

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0

def run(part):
    tmp = tempfile.mkdtemp(prefix="conn-")
    try:
        base, edit = SMOKE.get(part, (part, None))
        shutil.copytree(os.path.join(APP, "parts", base), os.path.join(tmp, part))
        if edit:
            p = os.path.join(tmp, part, "setup.json"); su = json.load(open(p)); edit(su); json.dump(su, open(p, "w"))
        r = testkit.run("engine.py", os.path.join(tmp, part))
        res = json.load(open(os.path.join(tmp, part, "results.json"))) if os.path.exists(os.path.join(tmp, part, "results.json")) else None
        return r, res
    finally: shutil.rmtree(tmp, ignore_errors=True)

def chk(label, v, target, tol_pct):
    global fails
    err = 100 * (v / target - 1); ok = abs(err) <= tol_pct; fails += not ok
    print(f"  {label}: {v:.6g} vs {target:.6g} ({err:+.3f}%, limit {tol_pct}%) {'PASS' if ok else 'FAIL'}")

def cond(label, ok, note=""):
    global fails
    fails += not ok; print(f"  {label}: {note} {'PASS' if ok else 'FAIL'}")

def bonded(res):  # cantilever split at mid-length and tied: tip deflection F L^3 / 3 E I
    chk("tip_uz", res["levels"]["fine"]["probes"]["tip_uz"], -500 * 100**3 / (3 * 200000 * 20 * 10**3 / 12), 3)
    chk("largest move of the assembly", res["levels"]["fine"]["assembly"]["move_mm"], 500 * 100**3 / (3 * 200000 * 20 * 10**3 / 12), 3)

def shaft(res):  # F/2 at each bearing, torque reaction T, twist T L / (G J)
    c = res["levels"]["fine"]["connections"]; G = 200000 / 2.6; J = math.pi * 10**4 / 2
    chk("bearing1 reaction z", c["bearing1"]["bend"]["force"][2], 500, 1); chk("bearing2 reaction z", c["bearing2"]["bend"]["force"][2], 500, 1)
    chk("torque reaction Mx (opposes T)", -c["torque_reaction"]["torque"]["moment"][0], 1e5, 1)
    chk("twist (rot x of the x=200 coupling)", c["torque_load"]["torque"]["rot"][0], 1e5 * 200 / (G * J), 5)

def contact(res):  # top displacement p (h1/E1 + h2/E2), contact force p A
    chk("top_uz", res["levels"]["fine"]["probes"]["top_uz"], -10 * (10 / 200000 + 10 / 70000), 2)
    chk("contact normal force", res["levels"]["fine"]["connections"]["INTERFACE"]["static"]["normal_N"], 10 * 400, 1)

def bolt(res):  # preload P, separating 0.3 P, shear 0.5 mu P
    c, st, P, mu = res["levels"]["fine"]["connections"], res["levels"]["fine"]["steps"], 10000, 0.2; b, p = c["M8"], c["PLATES"]
    s_ = res["levels"]["fine"].get("bolts_held"); cond("the result says how the bolt is held: on two flat rings", list(s_ or {}) == ["M8"] and "under its head and on the flat ring under its nut" in s_["M8"], s_); chk("preload: bolt axial", b["preload"]["axial_N"], P, 1); chk("preload: plate contact force", p["preload"]["normal_N"], P, 2)
    F = 0.3 * P; ax, nn = b["separate"]["axial_N"], p["separate"]["normal_N"]
    cond("separate: bolt axial between P and P + F", P * 0.995 <= ax <= (P + F) * 1.005, f"{ax:.6g}"); cond("separate: joint closed", nn > 0, f"contact {nn:.6g}")
    chk("separate: bolt - contact = F", ax - nn, F, 2)
    slip = st["shear"]["slip_upper"] - st["shear"]["slip_lower"]; el = st["shear"]["end_ux"]  # elastic scale: the end deflection of the sheared upper plate (the lower plate is fixed at x = 0)
    cond("shear: stick (relative displacement of the plates near the bolt < 10% of the elastic end deflection)", abs(slip) < 0.1 * abs(el), f"slip {slip:.3g} mm, end deflection {el:.3g} mm")
    cond("shear: bolt axial stays near P", abs(b["shear"]["axial_N"] / P - 1) < 0.05, f"{b['shear']['axial_N']:.6g}")
    chk("shear: contact shear_N = 1000", p["shear"]["shear_N"], 1000, 2)

def pin_k(res):  # bushing between the two blocks of conn-contact-01: pin force p A, and the top moves p (h1/E1 + h2/E2) + p A / k further
    chk("bushing force z (on the lower block)", res["levels"]["fine"]["connections"]["BUSH"]["static"]["force"][2], -4000, 1)
    chk("top_uz", res["levels"]["fine"]["probes"]["top_uz"], -(10 * (10 / 200000 + 10 / 70000) + 4000 / 1e5), 1)

def kin(res):  # conn-shaft-01 with kinematic (rigid) couplings at both ends: torque reaction T, twist T L / (G J)
    c = res["levels"]["fine"]["connections"]; G = 200000 / 2.6; J = math.pi * 10**4 / 2
    chk("torque reaction Mx", -c["torque_reaction"]["torque"]["moment"][0], 1e5, 1); chk("twist", c["torque_load"]["torque"]["rot"][0], 1e5 * 200 / (G * J), 5)

def _pin_k(s):
    s["connections"] = [{"name": "BUSH", "type": "pin", "a": "LOWER_FACE", "b": "UPPER_FACE", "dofs": [1, 2, 3], "k_N_per_mm": 1e5}]; del s["checks"]
def _kin(s):
    s["bcs"][2] = {"name": "torque_reaction", "region": "END0", "dofs": [4], "coupling": "kinematic"}; s["steps"][1]["loads"][0]["coupling"] = "kinematic"
def _off(s):  # remote force + moment applied at a point off the region centroid (y = 10, My = 2e4): reactions must balance exactly
    s["steps"][0]["loads"][0].update(at=[100, 10, 0], moment=[0, 20000, 0]); del s["steps"][1]
def off(res):  # applied: Fz -1000 at (100,10,0), My 2e4; bearings at x = 20 (z1) and x = 180 (z2); Mx reaction on END0 = +ry*1000
    c = res["levels"]["fine"]["connections"]; z1, z2 = c["bearing1"]["bend"]["force"][2], c["bearing2"]["bend"]["force"][2]
    chk("sum Fz reactions", z1 + z2, 1000, 0.5); chk("My balance 20 z1 + 180 z2", 20 * z1 + 180 * z2, 120000, 1)
    chk("torque reaction Mx", c["torque_reaction"]["bend"]["moment"][0], 10000, 1)
    cond("sum Fy, Fx reactions ~ 0", abs(c["bearing1"]["bend"]["force"][1] + c["bearing2"]["bend"]["force"][1]) < 5 and abs(c["bearing1"]["bend"]["force"][0]) < 5, "")
def bearing(res):  # OD bearing load F on a ring: surface radial stress at the loaded centreline -F/(D L), support reaction F
    f = res["levels"]["fine"]
    chk("syy at the loaded centreline", f["probes"]["syy_top"], -10000 / (88.9 * 12), 5)
    chk("support reaction y", next(iter(f["connections"]["hold"].values()))["force"][1], 10000, 0.5)

def _fb_load(s):  # force UPPER finer so equilibrium contact free body is UPPER, which carries distributed +3000 N and rigid-body force +1000 N
    s["mating_parts"][0]["mesh_scale"] = 0.8
def fb_load(res):
    c = res["levels"]["fine"]["connections"]; p = c["PLATES"]
    cond("fb_load uses on_body=UPPER", p["preload"].get("on_body") == "UPPER", f"on_body={p['preload'].get('on_body')}")
    bolt(res)

def _own_load(s):  # 400 N on the face of bearing2 itself: they go straight into that support
    s["steps"][0]["loads"].append({"type": "distributed", "region": "BRG2", "vector": [0, 0, -400]}); del s["steps"][1]
    s["regions"]["PARTLY"] = {"and": ["SURF", {"box": {"x": [180, 190]}}]}; s["steps"].append({"name": "partly", "loads": [{"type": "force", "region": "PARTLY", "vector": [0, 0, -400]}]})  # through a rigid body that lies half on bearing2
def own_load(res):  # a support carries the load on its own face as well: 500 + 400 N
    c = res["levels"]["fine"]["connections"]; chk("bearing1 reaction z", c["bearing1"]["bend"]["force"][2], 500, 1); chk("bearing2 reaction z, with the load on its face", c["bearing2"]["bend"]["force"][2], 900, 1)
    for sn, e in res["levels"]["fine"]["equilibrium"].items(): cond(f"{sn}: the supports carry the load", max(e["force_residual_pct"], e["moment_residual_pct"]) <= 0.1, f"off by {e['force_residual_pct']:.2g} % of the force and {e['moment_residual_pct']:.2g} % of the moment")
    w = [f["msg"] for f in res["levels"]["fine"]["plausibility"] if f["code"] == "load_held"]; cond("nothing to warn of", not w, w)
def _both_held(s): _own_load(s); s["regions"]["PARTLY"]["and"][1]["box"]["x"] = [20, 180]  # the rigid body of the load lies partly on both bearings: neither force is exact, and both are named
def both_held(res):
    w = " ".join(f["msg"] for f in res["levels"]["fine"]["plausibility"] if f["code"] == "load_held"); cond("both supports are named", "support bearing1 is not exact" in w and "support bearing2 is not exact" in w, w)
def _held_loads(s):  # every kind of load on the face of a rigid support and on that of an averaged one, each in a step of its own
    s["material"]["density_t_mm3"] = 7.85e-6; s["bcs"] = [{"name": "rigid", "region": "END0", "dofs": [1, 2, 3, 5, 6], "coupling": "kinematic"}, {"name": "averaged", "region": "END200", "dofs": [2, 3, 4], "coupling": "distributing"}]
    on = lambda r: [{"type": "pressure", "region": r, "p_MPa": 5}, {"type": "distributed", "region": r, "vector": [0, 700, -400]}, {"type": "remote", "region": r, "force": [0, 300, -500], "moment": [3e4, 2e4, 0], "coupling": "distributing"}]
    L = [*on("END0"), {"type": "force", "region": "END0", "vector": [100, 600, 0]}, {"type": "remote", "region": "END0", "at": [-30, 0, 0], "force": [0, 0, -500], "moment": [3e4, 0, 0], "coupling": "kinematic"}, *on("END200"), {"type": "gravity", "vector": [0, 0, -9810]}]
    s["steps"] = [{"name": f"{l['type']} {i}", "loads": [{**l, "name": f"L{i}"} if l["type"] == "remote" else l]} for i, l in enumerate(L)]
def held_loads(res):  # the supports carry the loads, force and moment
    for sn, e in res["levels"]["fine"]["equilibrium"].items(): cond(f"{sn}: the supports carry the load", max(e["force_residual_pct"], e["moment_residual_pct"]) <= 0.1, f"off by {e['force_residual_pct']:.2g} % of the force and {e['moment_residual_pct']:.2g} % of the moment")
def _pin_load(s):  # a rigid pin between the two blocks, and 600 N on the lower face it holds: they go into the lower block, not through the pin
    s["connections"] = [{"name": "PIN", "type": "pin", "a": "LOWER_FACE", "b": "UPPER_FACE", "dofs": [3]}]; s["loads"].append({"type": "force", "region": "LOWER_FACE", "vector": [0, 0, -600]}); del s["checks"]
def pin_load(res): chk("pin force z (on the lower block), without the load on its face", res["levels"]["fine"]["connections"]["PIN"]["static"]["force"][2], -4000, 1)

SMOKE = {"smoke-both-held": ("conn-shaft-01", _both_held), "smoke-held-loads": ("conn-shaft-01", _held_loads), "smoke-own-load": ("conn-shaft-01", _own_load), "smoke-pin-load": ("conn-contact-01", _pin_load), "smoke-off": ("conn-shaft-01", _off), "smoke-pin-k": ("conn-contact-01", _pin_k), "smoke-kin": ("conn-shaft-01", _kin), "smoke-fb-load": ("conn-bolt-01", _fb_load)}  # derived setups, not stored in parts/
CASES = {"smoke-both-held": both_held, "smoke-held-loads": held_loads, "smoke-own-load": own_load, "smoke-pin-load": pin_load, "conn-bonded-01": bonded, "conn-shaft-01": shaft, "conn-contact-01": contact, "conn-bolt-01": bolt, "conn-bearing-01": bearing, "smoke-pin-k": pin_k, "smoke-kin": kin, "smoke-off": off, "smoke-fb-load": fb_load}
def pin_couple():  # no solver: a pin tie between node groups with offset centroids must put no net force or moment on the model (constraint force lam * c on each term)
    import numpy as np, connections
    X = np.random.default_rng(1).uniform(-5, 5, (10, 3)); X[7:] += [0, 30, 4]; ids = np.arange(1, 11); row = lambda n: np.asarray(n) - 1
    cx = connections.Conn(ids, X, np.arange(1, 11)[None], row); ma, mb = np.isin(ids, [1, 5, 6]), np.isin(ids, [8, 9, 10])  # < 3 corners each: equal weights, no faces
    for k in (None, 1e5):
        cx.lines = []; cx.pin("P", ma, mb, [1, 2, 3], k); eqs, i = [], 0
        while i < len(cx.lines):
            if cx.lines[i] != "*EQUATION": i += 1; continue
            n = int(cx.lines[i + 1]); r_ = -(-n // 4); eqs.append(np.array([float(x) for l in cx.lines[i + 2:i + 2 + r_] for x in l.split(",")]).reshape(-1, 3)); i += 2 + r_
        ext = {int(a): X[row(int(a))] if int(a) <= 10 else cx.extra[int(a) - 11][1] for e in eqs for a in e[:, 0]}  # reference nodes A, B sit where pin() put them
        F, M = np.zeros(3), np.zeros(3)
        for e in eqs if k is None else []:
            for n, d, c in e: f = c * np.eye(3)[int(d) - 1]; F += f; M += np.cross(ext[int(n)], f)
        if k is not None: M = np.cross(ext[int(eqs[0][0, 0])] - ext[int(eqs[1][0, 0])], [1, 0, 0])  # spring A-B carries a force only: A and B must coincide
        cond(f"pin tie (k={k}) carries no spurious couple", np.linalg.norm(F) < 1e-6 and np.linalg.norm(M) < 1e-6, f"F {F.round(9)}, M {M.round(6)}")

def tet_body(pts, tris, apex, off=0):  # tri6 surface triangles + one interior apex -> C3D10 tets
    import numpy as np
    P, em = [list(p) for p in pts] + [list(apex)], {}; ap = len(pts) + 1
    def md(u, v):
        k = (min(u, v), max(u, v))
        if k not in em: em[k] = len(P) + 1; P.append((0.5 * (np.array(P[u - 1]) + np.array(P[v - 1]))).tolist())
        return em[k]
    return P, [[a+1+off, b+1+off, c+1+off, ap+off, md(a+1, b+1)+off, md(b+1, c+1)+off, md(a+1, c+1)+off, md(a+1, ap)+off, md(b+1, ap)+off, md(c+1, ap)+off] for a, b, c in tris]

def weights_partial():  # no solver: partial faces cut by a region boundary must count without pulling in perpendicular adjacent walls
    import numpy as np, connections
    def mk(pts, tris):
        P, tets = tet_body(pts, tris, [0.0, 0.0, -999.0])
        X = np.array(P, float); u = np.arange(1, len(X) + 1, dtype=np.int64)
        return connections.Conn(u, X, np.array(tets, dtype=np.int64), lambda a: np.searchsorted(u, a)), X
    # 1) coarse 4-band strip y in [-15, 15], split at y=+-0.5 (true arm 15.5; all-3-corners only drops the inner band and gives 22.5)
    pts = [[x, y, 0.0] for y in (-15.0, -7.5, 0.0, 7.5, 15.0) for x in (0.0, 10.0, 20.0)]
    tris = [t for j in range(4) for i in range(2) for t in ((j*3+i, j*3+i+1, (j+1)*3+i+1), (j*3+i, (j+1)*3+i+1, (j+1)*3+i))]
    cx, X = mk(pts, tris); z0 = np.abs(X[:, 2]) < 1e-6
    mL, mR = z0 & (X[:, 1] >= -15.1) & (X[:, 1] <= -0.5), z0 & (X[:, 1] >= 0.5) & (X[:, 1] <= 15.1)
    iL, _, cL = cx.weights(mL); iR, _, cR = cx.weights(mR); arm = cR[1] - cL[1]
    cond("weights partial faces reduce coarse centroid bias", abs(arm - 15.5) < 1.5 and mL[cx.row(iL)].all() and mR[cx.row(iR)].all(), f"arm {arm:.2f} vs 15.50")
    # 2) flat face z=0 [0,40]x[0,20] with asymmetric perpendicular walls (height 30 at x=0, height 5 at x=40): centroid x must stay 20.0
    pts2 = [[x, y, 0.0] for x in (0.0, 10.0, 20.0, 30.0, 40.0) for y in (0.0, 10.0, 20.0)] + [[0.0, y, 30.0] for y in (0.0, 10.0, 20.0)] + [[40.0, y, 5.0] for y in (0.0, 10.0, 20.0)]
    tris2 = [t for ix in range(4) for iy in range(2) for t in ((ix*3+iy, (ix+1)*3+iy, (ix+1)*3+iy+1), (ix*3+iy, (ix+1)*3+iy+1, ix*3+iy+1))]
    tris2 += [t for iy in range(2) for t in ((iy, iy+1, 15+iy+1), (iy, 15+iy+1, 15+iy), (12+iy, 12+iy+1, 18+iy+1), (12+iy, 18+iy+1, 18+iy))]
    cx2, X2 = mk(pts2, tris2); _, _, c2 = cx2.weights(np.abs(X2[:, 2]) < 1e-6)
    cond("weights ignores perpendicular adjacent walls", abs(c2[0] - 20.0) < 1e-9, f"x {c2[0]:.6f} vs 20.0")

def contact_swap():  # no solver: contact normal_N must stay positive in compression even when sides() swaps a and b (b finer than a)
    import numpy as np, connections
    pA, tA = tet_body([[0, 0, 0], [10, 0, 0], [0, 10, 0]], [(0, 1, 2)], [0, 0, 10], 0)
    pB, tB = tet_body([[0, 0, 0], [5, 0, 0], [10, 0, 0], [0, 10, 0]], [(0, 1, 3), (1, 2, 3)], [0, 0, -10], len(pA))
    X = np.array(pA + pB, float); u = np.arange(1, len(X) + 1, dtype=np.int64)
    cx = connections.Conn(u, X, np.array(tA + tB, dtype=np.int64), lambda a: np.searchsorted(u, a))
    ma = (u <= len(pA)) & (np.abs(X[:, 2]) < 1e-6); mb = (u > len(pA)) & (np.abs(X[:, 2]) < 1e-6)  # B is finer (area 25 vs 50), so sides(ma, mb) swaps
    cx.contact("SW", ma, mb, 1e5, 0.0, 1e3, "A", "B")
    it = cx.items[-1]; cond("contact swap tracks slave/master bodies", it["sb"] == "B" and it["mb"] == "A", f"sb={it['sb']} mb={it['mb']}")
    dat = {("total", "BODY_A"): [(1.0, [[0.0, 0.0, -1000.0]])], ("total", "BODY_B"): [(1.0, [[0.0, 0.0, 1000.0]])]}
    for fb in ("A", "B"):
        it["fb"] = fb; r = connections.collect(cx, dat, ["static"], X, cx.row)["SW"]["static"]
        cond(f"contact swapped normal_N > 0 on free body {fb} (no appl double-count)", abs(r["normal_N"] - 1000.0) < 1e-6, f"normal_N={r['normal_N']:.3f}")
    dat = {("total", "BODY_A"): [(1.0, [[-500.0, 0.0, -1000.0]])], ("total", "BODY_B"): [(1.0, [[500.0, 0.0, 1000.0]])]}  # tilted force on a frictionless pair: all of it is normal, no mesh-dependent shear (loop-21)
    for fb in ("A", "B"):
        it["fb"] = fb; r = connections.collect(cx, dat, ["static"], X, cx.row)["SW"]["static"]
        cond(f"frictionless contact reports no shear on free body {fb}", abs(abs(r["normal_N"]) - 1118.034) < 1e-3 and r["shear_N"] == 0.0, f"normal_N={r['normal_N']:.3f} shear_N={r['shear_N']:.3f}")

def error_names():  # no solver: sides() and equation() ValueError messages must name the connection/support/pin and region/dof
    import numpy as np, connections
    X = np.array([[0,0,0],[10,0,0],[0,10,0],[0,0,10],[5,0,0],[5,5,0],[0,5,0],[0,0,5],[0,5,5],[5,0,5]], float)
    u = np.arange(1, 11, dtype=np.int64); conn = np.arange(1, 11, dtype=np.int64)[None]
    cx = connections.Conn(u, X, conn, lambda a: np.searchsorted(u, a))
    m_ok = np.abs(X[:, 2]) < 1e-6; m_empty = np.zeros(len(u), bool)
    for label, fn, want in (
        ("tie empty side a", lambda: cx.tie("PL_COV_BOND", m_empty, m_ok, 0.05, "PL_FACE", "COV_FACE"), ("PL_COV_BOND", "a", "PL_FACE")),
        ("contact empty side b", lambda: cx.contact("C1", m_ok, m_empty, 1e5, 0.0, 1e3, "A", "B", "FA", "FB"), ("C1", "b", "FB")),
    ):
        try: fn(); msg = ""
        except ValueError as ex: msg = str(ex)
        cond(f"sides error names ({label})", all(w in msg for w in want), msg)
    cx.block(m_ok, (1, 2, 3))
    for label, fn, want in (
        ("support blocked", lambda: cx.support("BRG_A", m_ok, [1, 2], None, "distributing"), ("BRG_A", "dof 1")),
        ("pin blocked", lambda: cx.pin("PIN_Z", m_ok, m_ok, [3], None), ("PIN_Z", "dof 3")),
    ):
        try: fn(); msg = ""
        except ValueError as ex: msg = str(ex)
        cond(f"equation error names ({label})", all(w in msg for w in want), msg)
    cx2 = connections.Conn(u, X, conn, lambda a: np.searchsorted(u, a)); cx2.tie("T_ONE", m_ok, m_ok, 0.05)
    try: cx2.tie("T_TWO", m_ok, m_ok, 0.05); msg = ""
    except ValueError as ex: msg = str(ex)
    cond("two ties on one slave node name both", "T_ONE" in msg and "T_TWO" in msg, msg)
    cx3 = connections.Conn(u, X, conn, lambda a: np.searchsorted(u, a)); cx3.remote("BUCKET", m_ok, [0, 0, 0], "distributing", range(1, 7)); cx3.remote("BUCKET", m_ok, [0, 0, 0], "distributing", range(1, 7))
    try: cx3.remote("BUCKET", m_ok, [0, 50, 0], "distributing", range(1, 7)); msg = ""
    except ValueError as ex: msg = str(ex)
    cond("remote name reused with another 'at' is refused (loop-15)", "BUCKET" in msg and "'at'" in msg, msg)

def eqsq_dense():  # no solver: a distributing support on n nodes writes n-term equations; Conn.eqsq feeds engine's memory estimate
    import numpy as np, connections
    X = np.array([[i, j, 0] for i in range(6) for j in range(6)], float)
    u = np.arange(1, 37, dtype=np.int64); conn = u[None]
    cx = connections.Conn(u, X, conn, lambda a: np.searchsorted(u, a))
    for d in (1, 2, 3): cx.equation([(int(n), d, 1.0 / 36) for n in u])
    cond("eqsq counts squared equation terms (3 eq of 36 terms)", cx.eqsq == 3 * 36 ** 2, f"eqsq={cx.eqsq}")

def dep_spread():  # no solver: big equations (>= 300 terms) put their dependent dofs on nodes in different elements (ccx assembly time); if no such node is left the old pick is kept
    import numpy as np, connections
    u = np.arange(1, 401, dtype=np.int64); X = np.array([[i, 0, 0] for i in range(400)], float); row = lambda a: np.searchsorted(u, a)
    cx = connections.Conn(u, X, u.reshape(40, 10), row)
    for d in (1, 2, 3): cx.equation([(int(n), d, 1.0 / 400) for n in u])
    cond("big equations use dependent nodes in different elements", len({(n - 1) // 10 for n, _ in cx.dep}) == 3, f"dep={sorted(cx.dep)}")
    cx = connections.Conn(u, X, u[None], row)  # one element holds every node: nothing is far, the largest free term is used
    for d in (1, 2, 3): cx.equation([(int(n), d, 1.0 / 400) for n in u])
    cond("big equations fall back to the largest free term", sorted(cx.dep) == [(1, 1), (1, 2), (1, 3)], f"dep={sorted(cx.dep)}")

def contact_curved():  # no solver: pressure on a small patch of a curved slave surface; the normal/shear split must follow the patch, not the whole-surface mean normal (loop-21 roller on a lobe)
    import numpy as np, connections
    def arc(n_th, n_z, off):  # cylinder R=40 about the z axis, theta -60..60 deg; surface tris + one apex on the axis -> C3D10 tets (tri6 midsides at chord midpoints)
        th = np.radians(np.linspace(-60, 60, n_th + 1)); zs = np.linspace(0, 10, n_z + 1)
        pts = [[40 * math.cos(t), 40 * math.sin(t), z] for z in zs for t in th]; nx = n_th + 1
        tris = [t for j in range(n_z) for i in range(n_th) for t in ((j*nx+i, j*nx+i+1, (j+1)*nx+i+1), (j*nx+i, (j+1)*nx+i+1, (j+1)*nx+i))]
        return tet_body(pts, tris, [0.0, 0.0, 5.0], off)
    pS, tS = arc(24, 2, 0); pM, tM = arc(12, 1, len(pS))
    X = np.array(pS + pM, float); u = np.arange(1, len(X) + 1, dtype=np.int64); r = np.hypot(X[:, 0], X[:, 1])
    cx = connections.Conn(u, X, np.array(tS + tM, dtype=np.int64), lambda a: np.searchsorted(u, a))
    ms, mm = (u <= len(pS)) & (r > 30), (u > len(pS)) & (r > 30)
    cx.contact("CV", ms, mm, 1e5, 0.2, 1e3, "S", "M"); it = cx.items[-1]; n_whole = it["n_out"]
    X2 = X.copy(); X2[r > 30, :2] *= (40 / r[r > 30])[:, None]  # midside nodes on the true cylinder, as gmsh places them: coincident radii, but the slave nodes sit up to the facet sag off the master faces (loop-18 stop pin in its seat)
    mk = lambda: connections.Conn(u, X2, np.array(tS + tM, dtype=np.int64), lambda a: np.searchsorted(u, a)); c2, c3 = mk(), mk()
    c2.contact("CV", ms, mm, 1e5, 0.0, 1e3, "S", "M"); c3.contact("CV", ms, mm, 1e5, 0.0, 1e3, "S", "M", adjust=False); pair = lambda c: next(l for l in c.lines if l.startswith("*CONTACT PAIR"))
    cond("contact on coincident curved faces starts the slave nodes in touch (ADJUST node set)", c2.items[-1]["sb"] == "S" and pair(c2).endswith("ADJUST=CA_CV") and 0 < len(c2.sets["CA_CV"]) <= int(ms.sum()) and any("CV" in n for n in c2.notes), f"{pair(c2)} n={len(c2.sets.get('CA_CV', []))}")
    cond("contact adjust is off for flat facets and with adjust=False", "ADJUST" not in pair(cx) and "ADJUST" not in pair(c3) and "CA_CV" not in c3.sets, f"{pair(cx)} | {pair(c3)}")
    p5, t5 = arc(23, 2, 0); p6, t6 = arc(12, 1, len(p5)); Y = np.array(p5 + p6, float); v = np.arange(1, len(Y) + 1, dtype=np.int64); q = np.hypot(Y[:, 0], Y[:, 1]) > 30  # no slave node right over an edge of the master
    def fit(gap):  # both sides are bodies on the inside of the arc here, so a slave drawn smaller lies inside the master, a larger one outside
        Z = Y.copy(); Z[q, :2] *= (np.where(v <= len(p5), 40 + gap, 40)[q] / np.hypot(*Y[q, :2].T))[:, None]
        c = connections.Conn(v, Z, np.array(t5 + t6, dtype=np.int64), lambda a: np.searchsorted(v, a)); c.contact("CV", q & (v <= len(p5)), q & (v > len(p5)), 1e5, 0.0, 1e3, "S", "M"); return pair(c), c.notes, c.apart
    got = fit(-0.02), fit(0.02), fit(0.0)
    cond("a press fit smaller than the straight edges of the mesh starts as drawn, a small clearance is closed and said, none is said of equal radii", not c2.apart and not got[2][2] and "press fit" not in str(got[2][1]) and not got[0][2] and "gap of 0.02 mm" in str(got[1][2]) and "ADJUST" not in got[0][0] and "press fit" in str(got[0][1]) and "ADJUST" in got[1][0], got)
    th = np.degrees(np.arctan2(X[:, 1], X[:, 0])); patch = (u <= len(pS)) & (r > 30) & (th >= 10 - 1e-6) & (th <= 30 + 1e-6)  # pressure 10 MPa on theta 10..30 deg, centred at 20 deg
    cs = {int(n): [10.0 if patch[i] else 0.0, 0.0, 0.0] for i, n in enumerate(u) if u[i] <= len(pS)}
    n20 = np.array([math.cos(math.radians(20)), math.sin(math.radians(20)), 0.0]); mag = 1000.0
    dat = {("total", "BODY_S"): [(1.0, [list(mag * n20)])], ("cstr", ""): [(1.0, cs)]}  # RF total = -F; F = -mag n20 is the compressive force of the patch on the slave body
    it["fb"] = "S"; r1 = connections.collect(cx, dat, ["static"], X, cx.row)["CV"]["static"]; ne = connections.eff_normal(it, cs)
    del dat[("cstr", "")]; r0 = connections.collect(cx, dat, ["static"], X, cx.row)["CV"]["static"]  # no pressures: the whole-surface mean normal
    cond(f"contact curved: pressure-weighted split leaves shear {r1['shear_N']:.2f} N of {mag:g} (whole-surface mean normal {r0['shear_N']:.1f} N); n_eff {np.degrees(np.arctan2(ne[1], ne[0])):.2f} deg vs patch 20, mean {np.degrees(np.arctan2(*n_whole[1::-1])):.2f}",
         r1["shear_N"] < 0.01 * mag and abs(r1["normal_N"] - mag) < 0.01 * mag and r0["shear_N"] > 0.2 * mag, f"normal_N {r1['normal_N']:.2f}")
    txt = " contact stress (slave node,press,tang1,tang2) for all contact elements and time 0.1000000E+01\n\n         2  5.109734E+00 -1.268107E-07  3.222013E-08\n         4  3.152041E+01  1.249058E-06  1.622537E+00\n\n total force (fx,fy,fz) for set BODY_PART and time  0.1000000E+01\n\n       -2.015640E+02 -2.015425E+02  4.000015E+03\n"  # copied from a ccx 2.20 job.dat (conn-contact-01 coarse, friction 0.2)
    f = tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False); f.write(txt); f.close(); d = connections.read_dat(f.name); os.unlink(f.name)
    f = tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False); f.write(" forces (fx,fy,fz) for set BN_BOLTPRETENSION1 and time  0.1000000E+01\n\n        7  0.000000E+00  0.000000E+00  1.000000E+04\n"); f.close(); b = connections.read_dat(f.name); os.unlink(f.name)  # CalculiX takes the blanks out of a set's name
    bn = types.SimpleNamespace(items=[dict(name="Bolt Pretension 1", type="bolt", nset="BN_Bolt Pretension 1", C=7, a=np.array([0, 0, 1.0]))]); got = connections.collect(bn, b, ["static"], X, cx.row)
    cond("a bolt with blanks in its name keeps its force", got["Bolt Pretension 1"].get("static", {}).get("axial_N") == 1e4, str(got))
    cond("read_dat parses the *CONTACT PRINT CSTR block", d[("cstr", "")][0][1] == {2: [5.109734, -1.268107e-07, 3.222013e-08], 4: [31.52041, 1.249058e-06, 1.622537]} and d[("total", "BODY_PART")][0][1][0][2] == 4000.015, str(d.get(("cstr", ""))))

def tie_narrow():  # no solver: the 2 mm edge of a sheet with 10 mm elements on a wide face with 3 mm elements. The finer side as slave leaves the edge on the one row of nodes that lies over it, a hinge
    import numpy as np, connections
    def slab(xs, ys, z, up, off):  # a grid of triangles, each the base of a tet10 (point on the far side of the joint)
        nx = len(xs); T = [t for j in range(len(ys) - 1) for i in range(nx - 1) for t in ((j*nx+i, j*nx+i+1, (j+1)*nx+i+1), (j*nx+i, (j+1)*nx+i+1, (j+1)*nx+i))]
        return tet_body([[x, y, z] for y in ys for x in xs], T, [sum(xs) / len(xs), sum(ys) / len(ys), z + up], off)
    for wide, at in ((np.arange(-15, 15.1, 3), 0.5), (np.arange(-15, 15.1, 3), 0.0)):  # the edge from at - 1 to at + 1: over one row of the wide face, or beside it
        pA, tA = slab([at - 1, at + 1], np.arange(0, 30.1, 10), 0.0, 20.0, 0); pB, tB = slab(wide, np.arange(-3, 33.1, 3), 0.0, -20.0, len(pA)); X = np.array(pA + pB, float); u = np.arange(1, len(X) + 1, dtype=np.int64)
        cx = connections.Conn(u, X, np.array(tA + tB, dtype=np.int64), lambda a: np.searchsorted(u, a)); flat = np.abs(X[:, 2]) < 1e-9
        cx.tie("WELD", flat & (u <= len(pA)), flat & (u > len(pA)), 0.05); sn = next(t for t in cx.ties if t[0] == "WELD")[1]; edge = set(u[flat & (u <= len(pA))].tolist())
        cond(f"a narrow face on a wide finer one is held by all of its own nodes (edge at {at:g})", sn == edge, f"{len(sn)} tied, {len(edge)} on the edge")
        for gap in (0.0, 0.1):  # a contact picks its side by the same rule, touching or not yet
            Y = X.copy(); Y[len(pA):, 2] -= gap; c2 = connections.Conn(u, Y, np.array(tA + tB, dtype=np.int64), cx.row); c2.contact("C", flat & (u > len(pA)), flat & (u <= len(pA)), 1e5, 0, 1e3, "BLOCK", "PLATE"); it = c2.items[-1]
            cond(f"a contact of a narrow face on a wide finer one has the narrow one as slave (edge at {at:g}, gap {gap:g})", (it["sb"], it["mb"]) == ("PLATE", "BLOCK") and c2.notes, str(c2.notes))
    pA, tA = slab(np.arange(-20, 20.1, 10), np.arange(0, 30.1, 10), 0.0, 20.0, 0)
    for x0, what in ((-15.5, "a wide face"), (15.5, "a lap at the end of two plates")):  # the finer side stays the slave
        pB, tB = slab(x0 + np.arange(0, 31.1, 3), np.arange(-3, 33.1, 3), 0.0, -20.0, len(pA)); X = np.array(pA + pB, float); u = np.arange(1, len(X) + 1, dtype=np.int64); flat = np.abs(X[:, 2]) < 1e-9
        cx = connections.Conn(u, X, np.array(tA + tB, dtype=np.int64), lambda a: np.searchsorted(u, a)); cx.contact("C", flat & (u <= len(pA)), flat & (u > len(pA)), 1e5, 0, 1e3, "A", "B")
        cond(f"a contact on {what} keeps the finer side as slave", cx.items[-1]["sb"] == "B" and not cx.notes, str(cx.notes))

def tie_ring():  # no solver: a plate tied onto a larger floor whose master mask stops short of the slave perimeter, and a plate overhanging the floor edge (loop-22 TRAYBOND)
    import numpy as np, connections
    def grid(x0, x1, y0, y1, h, z):
        xs, ys = np.arange(x0, x1 + 1e-9, h), np.arange(y0, y1 + 1e-9, h); nx = len(xs)
        pts = [[x, y, z] for y in ys for x in xs]; tris = [t for j in range(len(ys) - 1) for i in range(nx - 1) for t in ((j*nx+i, j*nx+i+1, (j+1)*nx+i+1), (j*nx+i, (j+1)*nx+i+1, (j+1)*nx+i))]
        return pts, tris, [(x0 + x1) / 2, (y0 + y1) / 2]
    def run_case(label, slave, zs, mask_half):
        fp, ft, _ = grid(-20, 20, -20, 20, 5.0, 0.0); pF, tF = tet_body(fp, ft, [0, 0, -10], 0)  # floor 40 x 40, cells 5
        sp, st, c = slave; pS, tS = tet_body([[x, y, zs] for x, y, _ in sp], st, [c[0], c[1], zs + 10], len(pF))
        X = np.array(pF + pS, float); u = np.arange(1, len(X) + 1, dtype=np.int64); conn = np.array(tF + tS, dtype=np.int64)
        mF = (u <= len(pF)) & (np.abs(X[:, 2]) < 1e-6) & (np.abs(X[:, 0]) <= mask_half) & (np.abs(X[:, 1]) <= mask_half)  # master region = a patch only
        mS = (u > len(pF)) & (np.abs(X[:, 2] - zs) < 1e-6)
        cx = connections.Conn(u, X, conn, lambda a: np.searchsorted(u, a)); sw = cx.sides(mS, mF)
        s, M = sw; fs = cx.faces(s); ids = np.unique(np.concatenate([cx.bc3[fs].ravel(), cx.bm3[fs].ravel()]))
        before = int((~cx.cover(ids, cx.faces(M))[1]).sum())  # slave nodes with no master face under them before the ring
        cx.tie("TR", mS, mF, 0.05, "plate", "floor"); name, sn, tol = cx.ties[-1]; keep = np.array(sorted(sn))
        P = X[cx.row(keep)]; inside = (np.abs(P[:, 0]) <= 20 + 1e-9) & (np.abs(P[:, 1]) <= 20 + 1e-9) & (np.abs(P[:, 2]) <= tol + 1e-9)  # every kept node is over the real floor surface within tol
        cond(f"tie ring {label}: kept slave nodes all project onto the floor within tol ({before} uncovered before the ring, {len(ids) - len(keep)} left out, {len(keep)} kept)",
             inside.all() and len(ids) - len(keep) == int((np.maximum(abs(X[cx.row(ids), 0]), abs(X[cx.row(ids), 1])) > 20.05).sum()) and any("one element ring" in n for n in cx.notes), f"notes={cx.notes}")
    run_case("patch master mask", grid(-7.5, 7.5, -7.5, 7.5, 2.5, 0.0), 0.0, 5.0)  # slave plate wider than the 10 x 10 master patch: ring covers it
    run_case("overhanging plate", grid(-25, -10, -5, 5, 2.5, 0.0), 0.0, 20.0)  # x = -25 .. -20 is off the floor: those nodes must be left out, none else
    try: run_case("lifted plate", grid(-7.5, 7.5, -7.5, 7.5, 2.5, 1.0), 1.0, 5.0); said = "accepted"  # 1 mm above the floor: a real gap
    except ValueError as e: said = str(e)
    cond("tie ring lifted plate: a real gap is refused with its distance", "'TR' are 1 mm apart" in said, said)

def tie_gap():  # no solver: slave nodes 0.04 off the master facets (chordal curved interface) must raise tol_mm so ccx ties them (loop-18)
    import numpy as np, connections
    pA, tA = tet_body([[0, 0, 0], [10, 0, 0], [0, 10, 0]], [(0, 1, 2)], [0, 0, 10], 0)
    pB, tB = tet_body([[0, 0, .04], [5, 0, .04], [10, 0, .04], [0, 10, .04]], [(0, 1, 3), (1, 2, 3)], [0, 0, -10], len(pA))
    X = np.array(pA + pB, float); u = np.arange(1, len(X) + 1, dtype=np.int64)
    cx = connections.Conn(u, X, np.array(tA + tB, dtype=np.int64), lambda a: np.searchsorted(u, a))
    ma = (u <= len(pA)) & (np.abs(X[:, 2]) < 1e-6); mb = (u > len(pA)) & (np.abs(X[:, 2] - .04) < 1e-6)
    cx.tie("TG", ma, mb, 0.01, "A", "B"); tol = cx.ties[-1][2]
    cond("tie raises tol_mm to cover a 0.04 mm slave-master gap", 0.04 <= tol <= 0.06 and any("TG" in n for n in cx.notes), f"tol={tol:g} notes={cx.notes}")
    cx2 = connections.Conn(u, X, np.array(tA + tB, dtype=np.int64), lambda a: np.searchsorted(u, a)); cx2.tie("TG", ma, mb, 0.2, "A", "B")
    cond("tie keeps a tol_mm that already covers the gap", cx2.ties[-1][2] == 0.2 and not any("raised" in n for n in cx2.notes), f"tol={cx2.ties[-1][2]:g}")

def patch_ratio():  # no solver: connections.patches on 4 slave faces in a row (midside ids 1..12): pressure on every midside = resolved (1), on one midside per face = a single node row (0); a light step (< 10% of the largest force) is not judged
    import numpy as np, connections
    it = dict(name="C", type="contact", mids=np.arange(1, 13).reshape(4, 3), A=np.ones(4)); Xp = np.c_[np.arange(12.0), np.zeros(12), np.zeros(12)]
    cx = types.SimpleNamespace(items=[it], X=Xp, row=lambda a: np.asarray(a) - 1)
    full, row1 = {n: [1.0] for n in range(1, 13)}, {n: [1.0] for n in (1, 4, 7, 10)}
    p = connections.patches(cx, {("cstr", ""): [(1.0, full)]}, ["s"])[0]; cond("contact patch with every midside node in contact has ratio 1", p["ratio"] == 1.0, p)
    p = connections.patches(cx, {("cstr", ""): [(1.0, row1)]}, ["s"])[0]; cond("contact patch of one node row has ratio 0 and the box of those nodes", p["ratio"] == 0.0 and p["box"] == [[0, 0, 0], [9, 0, 0]], p)
    p = connections.patches(cx, {("cstr", ""): [(1.0, full), (2.0, {1: [0.01]})]}, ["a", "b"])[0]; cond("a step with under 10% of the largest contact force is not judged", p["ratio"] == 1.0 and p["step"] == "a", p)
def friction_spring():  # no solver: CalculiX gets the softer friction spring once, and a contact that friction holds says how far its faces move on it
    import numpy as np, connections as c
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "job.inp"); t = f"*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n600000\n*FRICTION\n0.2, {600000 * c.STICK:g}\n*FRICTION\n0.5, {300000 * c.STICK:g}\n*STEP\n"; open(p, "w", encoding="utf-8").write(t)
        for _ in range(2): c.for_calculix(p)
        g = [l.split(", ") for l in open(p, encoding="utf-8").read().splitlines() if l[:2] == "0."]; cond("CalculiX's friction springs are 0.01 of the contact stiffness, also when asked twice", [(a, float(b)) for a, b in g] == [("0.2", 6000.0), ("0.5", 3000.0)], g)
    it = dict(name="C", type="contact", surf="C_S", mu=0.5, K=600000.0, mids=np.arange(1, 7).reshape(2, 3), A=np.array([200.0, 200.0])); cx = types.SimpleNamespace(items=[it]); dat = {("cstr", "C_S"): [(1.0, {n: [100.0 * (n < 4)] for n in range(1, 7)})]}  # one of the two faces is pressed
    say = lambda N, T, u, an="static": c.creep(cx, dat, ["s"], {"C": {"s": {"normal_N": N, "shear_N": T}}}, u, an); w = say(20000.0, 2400.0, 0.01)
    cond("held by friction: 2400 N on 200 mm2 and 6000 N/mm3 are 0.002 mm", len(w) == 1 and "about 0.002 mm" in w[0], w)
    cond("no note when it slides, is open, carries nothing sideways or moves far more elsewhere", not (say(4800.0, 2400.0, 0.01) or say(0.0, 0.0, 0.01) or say(20000.0, 1.0, 0.01) or say(20000.0, 2400.0, 1.0)))
    cond("natural frequencies have their own words", "natural frequency" in " ".join(say(20000.0, 1.0, None, "modal")))
def one_shaft_two_bushes():  # no solver: the same slave faces in two contacts, one pressed from above and one from below: each contact reads its own pressures, also from the one table CalculiX prints for all pairs
    import numpy as np, connections
    X = np.array([[x, y, z] for z in (1, -1, 1.01, -1.01) for x, y in ((0, 0), (1, 0), (0, 1))], float); up = np.array([0, 0, 1.0]); it = lambda n, f: dict(name=n, type="contact", surf=n + "_S", mids=np.arange(1, 7).reshape(2, 3), wn=np.array([up, -up]), A=np.ones(2), fm=[f])
    a, b = it("Bush A", 0), it("Bush B", 1); cx = types.SimpleNamespace(items=[a, b], X=X, row=lambda n: np.asarray(n) - 1, bm3=np.array([[7, 8, 9], [10, 11, 12]]))
    pa, pb = {n: [2.0 if n < 4 else 0.0] for n in range(1, 7)}, {n: [5.0 if n > 3 else 0.0] for n in range(1, 7)}; both = {n: max(pa[n], pb[n]) for n in pa}
    for who, dat in (("own tables", {("cstr", "BUSH A_S"): [(1.0, pa)], ("cstr", "BUSH B_S"): [(1.0, pb)], ("cstr", ""): [(1.0, both)]}), ("CalculiX's one table", {("cstr", ""): [(1.0, both)]})):
        na, nb = (connections.eff_normal(i, connections.press_of(cx, dat, i, 1)) for i in (a, b)); cond(f"one shaft in two bushes, {who}: each contact has the direction of its own pressure", na @ up > 0.999 and nb @ up < -0.999, (na, nb))
def hole_seat():  # a bolt whose head and nut are picked as whole plate faces sits in the hole they share, not between the middles of the faces
    import connections, numpy as np
    def plate(z, z2, at):  # rows of points: the face at z with its holes, then each hole's wall in two halves, an end and a rounded corner
        P, g, t = [], [], np.linspace(0, 2 * math.pi, 24, endpoint=False); add = lambda Q: (P.extend(Q), g.append(np.arange(len(P) - len(Q), len(P))))
        add([(x, y, z) for x in np.linspace(0, 60, 16) for y in np.linspace(0, 30, 9) if all(math.hypot(x - a, y - 15) > 4.5 for a in at)] + [(a + 4.5 * math.cos(u), 15 + 4.5 * math.sin(u), z) for a in at for u in t])
        for a in at:
            for h in (t < 3.15, (t > 3.14) | (t == 0)): add([(a + 4.5 * math.cos(u), 15 + 4.5 * math.sin(u), k) for u in t[h] for k in (z, z2)])
        add([(0, y, k) for y in np.linspace(0, 30, 9) for k in (z, z2)]); add([(3 - 3 * math.cos(u), 3 - 3 * math.sin(u), k) for u in np.linspace(0, math.pi / 2, 6) for k in (z, z2)]); return np.array(P), g
    def fit(at, R, d, wall=None, both=None):  # wall: the hole whose wall is picked as the thread, both: the one whose wall is picked with the face under the head
        (A, g), (B, h) = plate(16, 8, at), plate(0, 8, at); h = [len(A) + x for x in h]; w = [0] if wall is None else [1 + 2 * wall, 2 + 2 * wall]; v = [0] if both is None else [0, 1 + 2 * both, 2 + 2 * both]
        return connections.shared_holes(np.vstack([A, B]) @ R.T, ([g[k] for k in v], [x for k, x in enumerate(g) if k not in v]), ([h[k] for k in w], [x for k, x in enumerate(h) if k not in w]), d)
    for w, R in (("", np.eye(3)), (", askew", np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0])):
        s = (fit([45], R, 8) + [None])[0]; cond(f"the bolt sits in its hole{w}", s and np.allclose(np.array(s[0]) @ R, [45, 15, 16]) and abs(s[2] - 4.5) < 1e-6, s)
    cond("two holes: both are named", len(fit([15, 45], np.eye(3), 8)) == 2); s = fit([15, 45], np.eye(3), 8, 1); cond("the wall of one picked says which", len(s) == 1 and np.allclose(s[0][0], [45, 15, 16]), s); s = fit([15, 45], np.eye(3), 8, both=1); cond("so does the wall picked with the face", len(s) == 1 and np.allclose(s[0][0], [45, 15, 16]), s); cond("a hole far too wide for the bolt is not its hole", not fit([45], np.eye(3), 3))
    (A, g), (B, h) = plate(16, 8, [15, 45]), plate(0, 8, [15, 45]); X = np.vstack([A, B]); h = [len(A) + x for x in h]; wall, rest = h[3:5], [h[0], *h[1:3], *h[5:]]; ring = lambda d, seat=wall, walls=rest, **k: connections.ring_of(X, seat, walls, g[0], d, **k)
    cond("the wall of a plain hole seats the nut on the flat face at its far end: on the wall the stress at the rim grew from 361 to 414 MPa where the ring gives 188", ring(8) == (0, True), ring(8))
    cond("a thread stays on the wall: a hole narrower than the bolt, one called threaded, one that ends in the body", (ring(10), ring(8, on_wall=True), ring(8, walls=rest[1:])) == (None, None, None)); cond("a flat face that was picked stays", ring(8, [h[0]], h[1:]) is None)
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False); circ = lambda r, z: [(r * math.cos(u), r * math.sin(u), z) for u in a]; seat = np.array(circ(4.5, 16) + circ(6.5, 16)); nut = np.array(circ(4.5, 0) + circ(6.5, 0)); bore = np.array(circ(4.5, 0) + circ(4.5, 3) + circ(4.5, 8)); say = lambda *p, **k: connections.held("B", *p, **k)
    cond("a bolt on two flat rings is said to be so", "flat ring under its head and on the flat ring under its nut" in say(seat, nut, 8), say(seat, nut, 8))
    cond("a bolt on the wall of its hole: the sentence gives the reason that is true", [next((w for w in ("marked as threaded", "narrower than the bolt", "set to the wall", "no flat ring") if w in t), t) for t in (say(seat, bore, 8, threaded=True, wall=True), say(seat, bore, 10, wall=True), say(seat, bore, 8, wall=True), say(seat, bore, 8))] == ["marked as threaded", "narrower than the bolt", "set to the wall", "no flat ring"] and all("wall of its hole" in say(seat, bore, d) for d in (8, 10)))
    c = {"name": "B"}; cond("the flat ring holds the nut end unless the bolt says wall; a thread is always on the wall", [connections.nut_on_wall({**c, **x}) for x in ({}, {"nut": "ring"}, {"nut": "wall"}, {"nut": "ring", "threaded": True})] == [False, False, True, True])
    n = 6; a = np.linspace(0, 2 * math.pi, 2 * n, endpoint=False); r = np.where(np.arange(2 * n) % 2, 4 * math.cos(math.pi / n), 4.0); hexa = lambda z: np.c_[r * np.cos(a), r * np.sin(a), np.full(2 * n, z)]; low = np.vstack([hexa(0), [(x, y, 0) for x in (-15, 15) for y in (-15, 15)]]); hole = np.vstack([hexa(0), hexa(4), hexa(8)]); P = np.vstack([low, hole, seat]); i, j = len(low), len(low) + len(hole)
    n_ = connections.ring_of(P, [np.arange(i, j)], [np.arange(i)], np.arange(j, len(P)), 8); mid = np.vstack([low, hexa(0) * [1.4, 1.4, 1]]); Q = np.vstack([mid, hole, seat]); u = len(mid); m_ = connections.ring_of(Q, [np.arange(u, u + len(hole))], [np.arange(u)], np.arange(u + len(hole), len(Q)), 8)
    cond("six straight elements around a hole of 8 mm: the ring under the nut is there; without a mesh point on it, it cannot hold the nut, with some it can", n_ == (0, False) and m_ == (0, True), (n_, m_)); w_ = say(seat, hole, 8, thin=["thread"]); cond("then the sentence blames the mesh and says what helps, not that there is no ring", "mesh is too coarse" in w_ and "Smaller elements at the hole help" in w_ and "no flat ring" not in w_, w_)
    cond("the hole has its true radius", abs(connections.holes(P, [np.arange(i)], [np.arange(i, j)])[0][2] - 4) < 1e-6)
    def lap(m, top=4.0):  # a hole of 8 mm with 24 elements at its rims and m around the wall between them; top: the radius at its upper end (a cone)
        def turn(k, z, r=4.0): u = 2 * math.pi * np.arange(k) / k; p = np.c_[r * np.cos(u), r * np.sin(u), np.full(k, float(z))]; return np.vstack([p, (p + np.roll(p, -1, 0)) / 2])
        g = lambda z: np.array([(x, y, z) for x in np.linspace(-15, 15, 13) for y in np.linspace(-15, 15, 13) if math.hypot(x, y) > 5]); parts = [np.vstack([turn(24, 0), turn(m, 4, (4 + top) / 2), turn(24, 8, top)]), np.vstack([turn(24, 0), g(0)]), np.vstack([turn(24, 8, top), g(8)]), np.array(circ(4.5, 16) + circ(6.5, 16)), np.array(circ(4.5, 8) + circ(4.5, 16))]
        k = np.cumsum([0, *map(len, parts)]); w, lo, hi, head, bore_ = (np.arange(*k[i:i + 2]) for i in range(5)); Y = np.vstack(parts); return connections.ring_of(Y, [w], [lo, hi], head, 8 if top == 4 else 2 * top - 0.1), connections.shared_holes(Y, ([head], [bore_]), ([w], [lo, hi]), 9)
    n = {m: lap(m) for m in (24, 6, 5, 4)}; cond("a wall with few elements between two fine rims: the ring is found, and the bolt left on the wall still sits in its hole", all(r == (0, True) and len(h) == 1 for r, h in n.values()), n); n = lap(24, 4.6)[0]; cond("a cone is not the wall of a plain hole", n is None, n)
    say = connections.rim_words; cond("only the rim fails: the rest is said, a rest that fails too is not hidden", (say([(None, 1.1, 1.5, 2.36)]) or "").endswith("The rest of the part takes 2.3 times the load.") and "of 'UP'" in (say([(None, 2.0, 1.5, None), ("UP", 1.1, 1.5, 2.3)]) or "") and say([(None, 1.1, 1.5, 1.4)]) is None and say([(None, 1.1, 1.5, 2.3), ("UP", 1.2, 1.5, None)]) is None and say([(None, 2.0, 1.5, 3.0)]) is None)

def slot_seat():  # a slot in place of a hole, a round face, a tilted bolt: the bolt pressed on the middle of the whole face, or stood up straight along a global axis
    import connections, numpy as np
    arc = lambda c, u0, z, r=4.5: [(c[0] + r * math.cos(u), c[1] + r * math.sin(u), z) for u in np.radians(np.linspace(u0, u0 + 180, 13))]
    def plate(z, z2, at=None, ends=None, up=0):  # a face with a round hole at `at` or a slot between the two `ends` (up: the angle where the half circle of the second one starts)
        t = np.radians(np.arange(0, 360, 15)); E = np.array(ends if ends else [at, at], float); v = E[1] - E[0]
        far = lambda x, y: np.linalg.norm(np.array([x, y]) - E[0] - (float(np.clip((np.array([x, y]) - E[0]) @ v / (v @ v), 0, 1)) if ends else 0) * v)
        rims = [lambda k: arc(ends[1], up, k), lambda k: arc(ends[0], up + 180, k)] if ends else [lambda k: [(at[0] + 4.5 * math.cos(u), at[1] + 4.5 * math.sin(u), k) for u in t]]
        g = [[(x, y, z) for x in np.linspace(0, 60, 31) for y in np.linspace(0, 40, 21) if far(x, y) > 4.6] + [q for f in rims for q in f(z)]] + [f(z) + f(z2) for f in rims] + [[(0, y, k) for y in np.linspace(0, 40, 9) for k in (z, z2)]]
        return [np.array(q) for q in g]
    def fit(A, B, d=8):
        k = np.cumsum([0, *map(len, A + B)]); I = [np.arange(*k[i:i + 2]) for i in range(len(k) - 1)]; n = len(A); X = np.vstack(A + B); return [np.round(s[0][:2], 6).tolist() for s in connections.shared_holes(X, ([I[0]], I[1:n]), ([I[n]], I[n + 1:]), d)]
    x_, y_ = dict(ends=[(20, 20), (40, 20)], up=-90), dict(ends=[(35, 10), (35, 30)], up=0); got = {k: fit(plate(16, 8, **a), plate(0, 8, **b)) for k, a, b in (("the hole of the other plate", x_, dict(at=(37, 20))), ("a hole beside the slot", x_, dict(at=(50, 20))), ("two slots that cross", x_, y_), ("two slots on top of each other", x_, dict(ends=[(30, 20), (50, 20)], up=-90)))}
    cond("a bolt in a slot stands in the hole of the other plate, where two slots cross, or in the middle of what they share", got == {"the hole of the other plate": [[37, 20]], "a hole beside the slot": [], "two slots that cross": [[35, 20]], "two slots on top of each other": [[35, 20]]}, got)
    u, z = (q.ravel() for q in np.meshgrid(np.radians(np.arange(0, 360, 5)), np.arange(0, 41, 2.0))); tube = np.c_[20 + 30 + 17 * np.cos(u), z, 17 * np.sin(u)][:, [2, 1, 0]]; A = [q - (30, 0, 0) for q in plate(80, 90, at=(30, 20))]  # a round face of 17 mm about the y axis at z 50, a bolt along z at x 0, y 20
    s = fit(A, [tube]); cond("an end on a round face takes the hole of the other end", s == [[0, 20]], s); r = connections.near_end(np.vstack([A[0], tube]), np.arange(len(A[0]), len(A[0]) + len(tube)), np.arange(len(A[0])), np.array([0, 20, 80.0]), [0, 0, 1.0], 6.4); cond("and only the side of a tube next to it", r and abs(r[1] + 13) < 1e-6 and r[0] > -14.5, r)
    def cube(turn):  # two flat seats 20 mm apart, the upper one 0.5 mm off the axis; the pair turned about y
        P, C = [], []
        for z0, h, dx in ((0, 3.0, 0.0), (23, -3.0, 0.5)):
            for x in range(4):
                for y in range(4):
                    for tri in (((x, y), (x + 1, y), (x + 1, y + 1)), ((x, y), (x + 1, y + 1), (x, y + 1))):
                        c = [np.array([*q, 0.0]) + (dx, 0, z0) for q in tri]; c.append(sum(c) / 3 + (0, 0, h)); n = len(P); P += c + [(c[i] + c[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))]; C.append(range(n + 1, n + 11))
        P = np.array(P); lo, hi = np.abs(P[:, 2]) < 1e-9, np.abs(P[:, 2] - 23) < 1e-9; c, s_ = math.cos(turn), math.sin(turn); R = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]); u_ = np.arange(1, len(P) + 1, dtype=np.int64)
        cx = connections.Conn(u_, P @ R.T, np.array([list(q) for q in C], dtype=np.int64), lambda a: np.searchsorted(u_, a)); cx.bolt("B", hi, lo, 8, 2e5, 1000); return cx.items[-1]["a"], R @ [0, 0, 1]
    got = {k: cube(math.radians(k)) for k in (0, 10, 30)}; cond("a bolt stands square on its flat seats, tilted by 10 degrees too", all(abs(a @ w - 1) < 1e-9 for a, w in got.values()) and got[0][0].tolist() == [0, 0, 1], got)


def coarse_seat():  # torture part 0002998: a bolt in one of four holes of a diagonal face was called askew on the coarse mesh only
    import connections, numpy as np
    n = np.array([0.5707, 0.599, 0.5617]); n /= np.linalg.norm(n); e = np.linalg.svd(n[None])[2][1:]; r, at = 1.825, [(4, 3), (4, 12), (22, 3), (22, 12)]; R = np.vstack([e, n]); up = lambda P: np.asarray(P, float) @ R
    def rim(c, z, k=7, f=()):  # k elements of 1.6 mm around a hole; f: {element: how far its middle node was moved from the circle to the chord}
        a = 2 * np.pi * np.arange(k) / k; b = a + np.pi / k; m = r * (1 - np.array([dict(f).get(i, 0) for i in range(k)]) * (1 - np.cos(np.pi / k))); return [(c[0] + q * np.cos(u), c[1] + q * np.sin(u), z) for u, q in [*zip(a, [r] * k), *zip(b, m)]]
    def fit(bad, thread=(4, 12), k=7):
        G = [[(x, y, 0) for x in np.arange(0, 26.1, 3.5) for y in np.arange(0, 15.1, 3.5) if min(math.hypot(x - a, y - b) for a, b in at) > 2.2] + [q for i, c in enumerate(at) for q in rim(c, 0, k, bad if i in (1, 3) else ())]]
        G += [rim(c, 0, k, bad if i in (1, 3) else ()) + rim(c, -4, k) for i, c in enumerate(at)]; t = 2 * np.pi * np.arange(12) / 12; G += [[(thread[0] + 1.69 * np.cos(u), thread[1] + 1.69 * np.sin(u), z) for z in (-4, -8, -12) for u in t]]
        j = np.cumsum([0, *map(len, G)]); I = [np.arange(*j[i:i + 2]) for i in range(len(G))]; return connections.shared_holes(up([q for g in G for q in g]), ([I[0]], I[1:5]), ([I[5]], []), 3.04)
    got = {w: fit(f, k=k) for w, f, k in (("on the circle", (), 7), ("two part of the way", ((2, .4), (4, .4)), 7), ("all part of the way", [(i, .5) for i in range(7)], 7), ("on the chords", [(i, 1) for i in range(7)], 7), ("five elements, one part of the way", ((0, .4),), 5))}
    cond("wherever the mesher left the middle nodes of its rim, the hole of the bolt is found, alone and in its place", all(len(h) == 1 and np.allclose(R @ h[0][0], (4, 12, 0), atol=.02) and abs(h[0][2] - r) < .02 for h in got.values()), got)
    cond("a thread that no hole of the face lies over is in none of them", fit(((2, .4), (4, .4)), (13, 7.5)) == [])
    E_ = lambda a, b, k: np.c_[a * np.cos(t := 2 * np.pi * np.arange(k) / k), b * np.sin(t)]; cond("an oval, a rounded square and a rim with a node outside the circle are no round holes", [connections.round_edge(q) for q in (E_(2, 1.8, 16), np.sign(E_(1, 1, 24)) * abs(E_(1, 1, 24)) ** .5, np.vstack([E_(2, 2, 12), [2.2 * math.cos(.26), 2.2 * math.sin(.26)]]))] == [None] * 3)
    def stand(shift=(0, 0), tilt=0.0, hole=True, span=200, grip=3.0):  # the head on a ring whose elements cover `span` degrees of it, the nut on the opposite part of its ring; shift: the ring of the nut moved sideways; tilt: its plane turned
        P, C, side = [], [], []
        for z, h, u0, mv, tl in ((0, 1.0, 0, (0, 0), 0.0), (-grip, -1.0, 180, shift, tilt)):
            u = np.radians(u0 + np.linspace(0, span, 6)); c, s_ = math.cos(tl), math.sin(tl); T = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]); q = lambda rr, v, y=0.0: T @ (rr * math.cos(v), rr * math.sin(v), y) + (*mv, z)
            for v, w in zip(u, u[1:]):
                for tri in ((q(r, v), q(2.6, v), q(2.6, w)), (q(r, v), q(2.6, w), q(r, w))):
                    c4 = [*tri, sum(tri) / 3 + T @ (0, 0, h)]; k = len(P); P += c4 + [(c4[i] + c4[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))]; C.append(range(k + 1, k + 11)); side.append(z == 0)
        P = np.array(P); ids = np.arange(1, len(P) + 1, dtype=np.int64); top = np.repeat(np.array(side), 10); on = np.tile([1, 1, 1, 0, 1, 1, 1, 0, 0, 0], len(C)).astype(bool)
        cx = connections.Conn(ids, up(P), np.array([list(q) for q in C], dtype=np.int64), lambda a: np.searchsorted(ids, a))
        try: cx.bolt("B", on & top, on & ~top, 3.04, 2e5, 600, hole=(up((0, 0, 0)), n) if hole else None)
        except ValueError as ex: return "askew" if "askew" in str(ex) else str(ex)
        return round(float(cx.items[-1]["a"] @ n), 6)
    got = [stand(**kw) for kw in ({}, {"hole": False}, {"hole": False, "span": 360}, {"hole": False, "span": 360, "shift": (2, 0)}, {"tilt": math.radians(20)}, {"hole": False, "span": 360, "tilt": math.radians(20)})]
    cond("a short bolt seated in its hole stands on the axis of the hole, however uneven its two rings are meshed", got[0] == 1, got); cond("without a hole the middles of its ends decide: beside each other is askew, opposite each other is not", got[1:4] == ["askew", 1, "askew"], got); cond("a nut on a face that is not square to the hole is askew, seated or not", got[4:] == ["askew", "askew"], got)


def tilted_hole():  # torture part 0001966: a bolt 13.3 degrees off y, whose seats were neither flat nor a whole wall on the mesh, was stood up along y and pushed the plate off
    import connections, numpy as np
    def stand(deg, long=1.0, hole=True):  # two rings of 12 facets that lean in turn, the lower one 20 mm down the axis
        w = math.radians(deg); n = np.array([math.sin(w), math.cos(w), 0]); e = np.array([[math.cos(w), -math.sin(w), 0], [0, 0, 1.0]]); P, C = [], []
        for z, h in ((0, 1.0), (-20, -1.0)):
            q = lambda r, k: r * np.array([math.cos(k * math.pi / 6), math.sin(k * math.pi / 6)]) @ e + (z + (0.8 if k % 2 else 0)) * n
            for k in range(12):
                for tri in ((q(4, k), q(7, k), q(7, k + 1)), (q(4, k), q(7, k + 1), q(4, k + 1))):
                    c = [*tri, sum(tri) / 3 + h * n]; i0 = len(P); P += c + [(c[i] + c[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))]; C.append(range(i0 + 1, i0 + 11))
        ids = np.arange(1, len(P) + 1, dtype=np.int64); on = np.tile([1, 1, 1, 0, 1, 1, 1, 0, 0, 0], len(C)).astype(bool); top = np.repeat(np.arange(len(C)) < 24, 10)
        cx = connections.Conn(ids, np.array(P), np.array([list(c) for c in C], dtype=np.int64), lambda a: np.searchsorted(ids, a)); none = [cx.stands(on & t) for t in (top, ~top)] == [None, None]
        cx.bolt("B", on & top, on & ~top, 8, 2e5, 1000, hole=((0, 0, 0), (long * n).tolist()) if hole else None); return none, cx.items[-1]["a"], n
    got = {k: stand(13.3, *k) for k in ((1.0,), (-1.0,), (2.5,), (1.0, False))}
    cond("neither seat gives a direction", all(g[0] for g in got.values()), got); cond("a bolt in a tilted hole stands along it, from nut to head, whichever way and however long its axis is given", all(np.allclose(got[k][1], got[k][2], atol=1e-9) for k in ((1.0,), (-1.0,), (2.5,))), got)
    cond("without a hole it stands along the global axis next to it", got[1.0, False][1].tolist() == [0, 1, 0], got[1.0, False]); a = stand(0.01)[1]; cond("a hole along a global axis but for the rounding of the mesh gives that axis itself", a.tolist() == [0, 1, 0], a)


def clicked_face():  # the head of the lap joint in test_studio_assembly, as the page saved it: a clicked face of an added part has no number there, so that bolt was not seated in its hole and its nut found no ring
    import assembly, connections, flags, numpy as np
    c = lambda x, y, z, r, n=6, s=.3: np.array([[x + r * np.cos(t), y + r * np.sin(t), z] for t in s + np.arange(n) * 2 * np.pi / n]); sq = lambda z: np.array([[30, 0, z], [90, 0, z], [90, 30, z], [30, 30, z]], float)
    F = {1: np.r_[sq(8), c(45, 15, 8, 4.5)], 2: np.r_[sq(16), c(45, 15, 16, 7)], 3: np.r_[c(45, 15, 16, 7), c(45, 15, 16.5, 7)], 4: c(45, 15, 16.5, 7), 5: np.r_[c(45, 15, 8, 4.5), c(45, 15, 17, 4.5)]}
    top = {"plane": {"axis": "z", "at": 16.5}}, {"box": {"x": [38, 52], "y": [8, 22]}}; bore = {"cylinder": {"center": [45, 15, 12.5], "axis": "z", "radius": 4.5}}, {"box": {"z": [8, 17]}}
    f = lambda **spec: (w := assembly.clicked({"regions": {"H": {**spec, "body": "upper"}}}, "H")) and (w[0], assembly.covered(w[1], F))
    got = f(**{"and": [*top]}), f(**{"and": [*bore]}), f(**{"or": [{"and": [*top]}, {"and": [*bore]}]}), f(faces=[2]); cond("a clicked face of an added part is found by its plane or its wall and its box", got == (("upper", [4]), ("upper", [5]), ("upper", [4, 5]), ("upper", [2])), got)
    got = f(**{"and": [top[0], {"box": {"x": [30, 52], "y": [0, 30]}}]}), f(**{"and": [{"faces": [2]}, {"cylinder": {"center": [45, 15, 16], "axis": "z", "radius": 9, "inside": True}}]}); cond("a box larger than the face, or a round area drawn on a face, is not taken for the whole face", got == (("upper", None), None), got)
    P = {1: sq(20), 2: c(45, 15, 24, 7, 36, 0)}; near = lambda z, x, y: assembly.covered(assembly.clicked({}, {"and": [{"plane": {"axis": "z", "at": z}}, {"box": {"x": x, "y": y}}], "body": "PART"})[1], P); r = 7 * np.cos(np.pi / 36)
    got = near(20, [30, 90], [0, 30]), near(20, [30, 89.7], [0, 30]), near(20, [30, 90], [0.2, 30]), near(24, [45 - r, 45 + r], [15 - r, 15 + r]); cond("a box typed half a percent smaller than the face stays a box; one measured on the chords of a round face is that face", got == ([1], None, None, [2]), got)
    F[6] = np.r_[c(45, 15, 16.5, 5)]; got = f(**{"and": [*top]}); cond("two faces in that box: neither is taken", got == ("upper", None), got)
    got = connections.held("B1", F[4], F[5], 8, loose=["head"]); L = flags.of({"bolts_held": {"B1": got, "B2": "The bolt 'B2' is held on"}}); cond("the page and an AI hear it as a doubt that leaves the numbers", [(x["code"], x["void"], x["do"]) for x in L] == [("bolt_loose", False, "Pick the whole face around the hole for its head.")] and "B1 is not seated" in L[0]["text"], L); cond("the bolt that is not seated is said so, with what to do", "is not seated: no whole face is picked for its head." in got and "Pick that face." in got, got)

def hole_setup():  # the same from the CAD, when the setup is saved: a bolt that could sit in two holes, or that no hole holds upright, is refused before any mesh; one hole is accepted
    import assembly
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "make.py"), "w").write("""import gmsh, sys
gmsh.initialize(); o = gmsh.model.occ
def plate(x, z, holes): b = [(3, o.addBox(x, 0, z, 60, 30, 8))]; holes and o.cut(b, [(3, o.addCylinder(h, 15, z, 0, 0, 8, 4.5)) for h in holes])
at = [int(x) for x in sys.argv[2].split(",") if x]; plate(0, 0, at); plate(30, 8, at); o.synchronize(); gmsh.write(sys.argv[1]); gmsh.clear(); o.importShapes(sys.argv[1]); o.synchronize()
import json
c = {t: gmsh.model.occ.getCenterOfMass(2, t) for _, t in gmsh.model.getEntities(2)}; b = {t: gmsh.model.getBoundingBox(2, t) for t in c}
flat = lambda z: [t for t in c if abs(b[t][2] - z) < 1e-3 and abs(b[t][5] - z) < 1e-3]
print("@@" + json.dumps([flat(16), [t for t in flat(0)], [t for t in c if gmsh.model.getType(2, t) == "Cylinder" and c[t][2] < 8 and c[t][0] < 42]]))
""")
        for at, wall, want, what in (("45", 0, [], "one shared hole is accepted"), ("40,50", 0, ["could sit in 2 holes"], "two shared holes: the row asks for the hole"), ("40,50", 1, [], "two holes and the wall of one picked: accepted"), ("", 0, ["would stand askew"], "no hole, plates beside each other: refused as askew")):
            p = os.path.join(d, f"p{at}{wall}"); os.makedirs(os.path.join(p, "cad")); r = subprocess.run([sys.executable, os.path.join(d, "make.py"), os.path.join(p, "cad", "part.step"), at], capture_output=True, text=True)
            top, low, hole = json.loads(r.stdout.rsplit("@@", 1)[1]); su = {"part_solid": 1, "mating_parts": [{"name": "UP", "solid": 2}], "connections": [{"name": "B1", "type": "bolt", "d_mm": 8, "head": {"faces": top, "body": "UP"}, "thread": {"faces": hole if wall else low}}]}
            got = assembly.apart(su, p); cond(what, len(got) == len(want) and all(w in g for w, g in zip(want, got)), (got, r.stderr[-300:]))
            if at == "45": cond("a stress that has not settled at the hole under the nut is said with the name of the bolt, one in the middle of the plate is not", (assembly.bolt_at(su, p, [49.5, 15, .4]), assembly.bolt_at(su, p, [49.5, 15, 8]), assembly.bolt_at(su, p, [70, 15, 0])) == ("B1", None, None))
            if at == "40,50" and wall: b_ = su["connections"][0]; n_ = [len(assembly.bolt_rings({**su, "connections": [{**b_, **x}]}, p)) for x in ({"nut": "wall"}, {})]; cond("the wall of a hole that holds the nut gets no ring of fine elements, the ring under the nut does", n_ == [1, 2], n_); hi = {**b_, "nut": "wall", "thread": {"faces": low + hole}}; n_ = len(assembly.bolt_rings({**su, "connections": [hi]}, p)); cond("so does the flat face picked together with that wall, as a click beside a hole gives it", n_ == 2, n_)
            if at == "40,50": cl = {**su["connections"][0], "nut": "ring", "head": {"and": [{"plane": {"axis": "z", "at": 16}}, {"box": {"x": [30, 90], "y": [0, 30]}}], "body": "UP"}}; r_ = [(assembly.apart(x, p), len(assembly.bolt_rings(x, p))) for x in ({**su, "connections": [{**su["connections"][0], "nut": "ring"}]}, {**su, "connections": [cl]})]; cond("a head clicked on an added part is judged and meshed as one picked by its number", r_[0] == r_[1] and (r_[1][1] == 2 if wall else "could sit in 2 holes" in r_[1][0][0]), r_)
            if at == "45": bolt_mesh(assembly.bolt_rings(su, p), os.path.join(p, "cad", "part.step"))

def bolt_mesh(rings, step):  # finer elements under the head and the nut, by the bolt and its hole alone, and nodes on the edge of the head: without them the same joint read 18 to 25 % apart between two meshes
    import ast, numpy as np, gmsh as g
    cond("a ring under the head and one under the nut, two or more elements from the hole to the edge of the head", len(rings) == 2 and all((6.4 - 4.5) / s >= 2 for _, s in rings), rings)
    if not rings: return
    src = open(os.path.join(APP, "engine.py"), encoding="utf-8").read(); ns = {"np": np, "math": math}
    exec(compile(ast.Module([n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "draw_circles"], []), "engine.py", "exec"), ns)
    g.initialize(); g.option.setNumber("General.Terminal", 0); g.model.occ.importShapes(step); g.model.occ.synchronize(); ns["draw_circles"](g, [b["circle"] for b, _ in rings]); g.option.setNumber("Mesh.MeshSizeMax", 3); g.model.mesh.generate(2)
    x = np.array(g.model.mesh.getNodes()[1]).reshape(-1, 3); g.finalize(); on = [int(((abs(np.hypot(x[:, 0] - 45, x[:, 1] - 15) - 6.4) < 1e-6) & (abs(x[:, 2] - z) < 1e-9)).sum()) for z in (0, 16)]
    cond("the mesh has nodes all along the edge of the head and of the nut", min(on) >= 12, on)

def soft_plate(firsts):
    """An aluminium plate under the head of an M8, its whole face (836 mm2) picked for the head. Clicked (a plane and a box) the bolt spread over all of that face: 36 MPa and 6.67, Pass. By its number it sat on the ring under the head: 198 MPa and 1.21, Fail at 1.5."""
    from concurrent.futures import ThreadPoolExecutor; from build123d import Align, Box, Cylinder, GeomType, Pos, export_step, import_step
    box = lambda x, z, w: Pos(x, 0, z) * Box(w, 30, 8, align=(Align.MIN,) * 3); hole = lambda z, d: Pos(45, 15, z) * Cylinder(d / 2, 8, align=(Align.CENTER, Align.CENTER, Align.MIN)); pl = lambda ax, at: {"plane": {"axis": ax, "at": at}}
    solids = {"ALU": box(30, 16, 30) - hole(16, 9), "MID": box(-20, 8, 80) - hole(8, 9), "LOW": box(30, 0, 30) - hole(0, 8)}; steel = {"name": "S", "E_MPa": 205000, "nu": .29, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
    mat = lambda n: {"name": "AL", "E_MPa": 69000, "nu": .33, "yield_MPa": 240, "density_t_mm3": 2.7e-9} if n == "ALU" else steel
    def one(first, how, d):
        for s in ("cad", "inputs"): os.makedirs(os.path.join(d, s))
        for n, s in solids.items(): export_step(s, os.path.join(d, "inputs", f"{n}.step"))
        shutil.copy(os.path.join(d, "inputs", f"{first}.step"), os.path.join(d, "cad", "part.step")); on = lambda n, spec: {**spec, "body": "PART" if n == first else n}
        ids = lambda n, want: {"faces": [i for i, f in enumerate(import_step(os.path.join(d, "inputs", f"{n}.step")).faces(), 1) if want(f)]}
        top = {"and": [pl("z", 24), {"box": {"x": [30, 60], "y": [0, 30]}}]} if how == "clicked" else ids("ALU", lambda f: f.geom_type == GeomType.PLANE and abs(f.center().Z - 24) < .01)
        wall = {"and": [{"cylinder": {"center": [45, 15, 4], "axis": "z", "radius": 4}}, {"box": {"z": [0, 8]}}]} if how == "clicked" else ids("LOW", lambda f: f.geom_type == GeomType.CYLINDER)
        su = {"material": mat(first), "mesh": {"size_mm": 4, "auto_passes": 0}, "mating_parts": [{"name": n, "step": f"inputs/{n}.step", "material": mat(n), "criteria": {"sf_required": 1.5}} for n in solids if n != first],
              "bcs": [{"region": on(n, pl("x", 60)), "dofs": [1, 2, 3]} for n in ("ALU", "LOW")], "loads": [{"type": "force", "region": on("MID", pl("x", -20)), "vector": [-2000, 0, 0]}],
              "regions": {"ALL": on(first, {"box": {"x": [-99, 99]}})}, "probes": {"v": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "v", "sf_required": 1.5},
              "connections": [*({"name": f"C{z}", "type": "contact", "a": on("MID", pl("z", z)), "b": on(n, pl("z", z)), "friction": .2} for z, n in ((16, "ALU"), (8, "LOW"))), {"name": "B1", "type": "bolt", "head": on("ALU", top), "thread": on("LOW", wall), "d_mm": 8, "preload_N": 12000}]}
        json.dump(su, open(os.path.join(d, "setup.json"), "w")); r = testkit.run("engine.py", d, "coarse"); f = os.path.join(d, "fea", "coarse", "level.json")
        q = ((json.load(open(f)).get("parts") or {}).get("PART" if first == "ALU" else "ALU") or {}) if os.path.exists(f) else {}
        return q.get("stress_max_MPa") or 0, q.get("sf") or 0, q.get("pass"), "" if q else (r.stdout + r.stderr)[-600:]
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(2) as ex:
        runs = [(a, how) for a in firsts for how in ("clicked", "by number")]; got = list(ex.map(lambda k: one(*k, os.path.join(d, "_".join(k).replace(" ", ""))), runs))
    for (a, how), (s, sf, ok, said) in zip(runs, got): cond(f"an aluminium plate under the head, {'the first' if a == 'ALU' else 'an added'} part, its face {how}: 198 MPa, 1.21, Fail", abs(s / 198 - 1) < .03 and abs(sf / 1.21 - 1) < .03 and ok is False, f"{s:.1f} MPa, {sf:.2f}, {ok} {said}")

def seat_verdict():
    """The same bolt and load with its head on an area drawn on the plate, on the whole face, and overloaded: Not proven, Pass, Fail. One rule for the page, the report and an AI (contract.unseated)."""
    from concurrent.futures import ThreadPoolExecutor; from build123d import Align, Box, Cylinder, Pos, export_step
    import contract; box = lambda z: Pos(0, 0, z) * Box(60, 30, 8, align=(Align.MIN,) * 3) - Pos(40, 15, z) * Cylinder(4.5, 8, align=(Align.CENTER, Align.CENTER, Align.MIN)); pl = lambda at, ax="z": {"plane": {"axis": ax, "at": at}}
    mat = {"name": "S", "E_MPa": 205000, "nu": .29, "yield_MPa": 350, "density_t_mm3": 7.85e-9}; drawn = lambda z: {"and": [pl(z), {"box": {"x": [22, 58], "y": [1, 29]}}]}
    def one(name, seat, N, d):
        for s in ("cad", "inputs"): os.makedirs(os.path.join(d, s))
        export_step(box(0), os.path.join(d, "cad", "part.step")); export_step(box(8), os.path.join(d, "inputs", "UP.step"))
        su = {"material": mat, "mesh": {"size_mm": 5, "auto_passes": 0}, "mating_parts": [{"name": "UP", "step": "inputs/UP.step", "material": mat, "criteria": {"sf_required": 1.5}}],
              "bcs": [{"region": pl(0, "x"), "dofs": [1, 2, 3]}, {"region": {**pl(0, "x"), "body": "UP"}, "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": {**pl(60, "x"), "body": "UP"}, "vector": [N, 0, 0]}],
              "regions": {"ALL": {"box": {"x": [-99, 99]}}}, "probes": {"v": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "v", "sf_required": 1.5},
              "connections": [{"name": "B1", "type": "bolt", "head": {**seat(16), "body": "UP"}, "thread": seat(0), "d_mm": 8, "preload_N": 200}]}  # no contact between the plates, so the preload bends them
        json.dump(su, open(os.path.join(d, "setup.json"), "w")); r = testkit.run("engine.py", d, "full"); f = os.path.join(d, "results.json"); q = json.load(open(f)) if os.path.exists(f) else {}
        return {"pass": q.get("pass"), "stop": contract.near_stop(q), "np": contract.not_proven(q), "sf": (q.get("sf") or {}).get("value"), "words": contract.near_limit(q), "log": "" if q else (r.stdout + r.stderr)[-600:]}
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(3) as ex:
        K = [("drawn", drawn, 1000), ("whole face", pl, 1000), ("overloaded", drawn, 400000)]; A, B, C = ex.map(lambda k: one(*k, os.path.join(d, k[0].replace(" ", ""))), K)
    cond("its head and nut on an area drawn on the plate: not proven, and why", A["np"] and A["stop"] == "seat" and A["words"] == "Bolt B1 is not seated, so the stress there can be wrong. Pick the whole face around the hole for its head and nut end.", A)
    cond("the same on the whole face: pass", B["pass"] is True and not B["np"] and not B["stop"], B); cond("overloaded: a fail stays a fail", C["pass"] is False and not C["np"], C)

if not sys.argv[1:] or "soft-plate" in sys.argv[1:]: soft_plate(["ALU"])
if not sys.argv[1:] or "soft-plate-added" in sys.argv[1:]: soft_plate(["MID"])
if not sys.argv[1:] or "seat" in sys.argv[1:]: seat_verdict()
if not sys.argv[1:] or "units" in sys.argv[1:]: hole_seat(); slot_seat(); coarse_seat(); tilted_hole(); friction_spring(); one_shaft_two_bushes(); clicked_face(); hole_setup(); pin_couple(); weights_partial(); contact_swap(); tie_gap(); tie_ring(); tie_narrow(); contact_curved(); patch_ratio(); error_names(); eqsq_dense(); dep_spread()
# conn-bearing-01 runs past the 60 min run limit on the stock CalculiX 2.24 (SPOOLES) solver, so it is skipped unless
# RATCHET_TEST_SLOW=1 (or it is named on the command line); re-enable it once the fast solver ships
SLOW = set() if os.environ.get("RATCHET_TEST_SLOW") else {"conn-bearing-01"}
for part in [a for a in sys.argv[1:] if a not in ("units", "soft-plate", "soft-plate-added", "seat")] if sys.argv[1:] else [c for c in CASES if c not in SLOW]:
    r, res = run(part)
    print(f"{part}: exit {r.returncode}")
    if res is None: print(r.stdout[-800:], r.stderr[-400:]); fails += 1; continue
    if part not in SMOKE: cond("the run ends with exit 0", r.returncode == 0, f"exit {r.returncode}")  # test_engine.py leaves these parts to this file
    try: CASES[part](res)
    except (KeyError, TypeError, IndexError) as ex: print(f"  FAIL: results.json lacks {ex!r}"); fails += 1
sys.exit(1 if fails else 0)
