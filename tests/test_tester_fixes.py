"""What the MCP tester found, one check each. Run from app/: pixi run python tests/test_tester_fixes.py [part of a name ...]
Needs CalculiX and Gmsh; every engine run here is a small beam or block."""
import ast, json, os, subprocess, sys, tempfile, time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
fails = []
def check(name, ok, got=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  got {str(got)[:600]}"), flush=True)
    if not ok: fails.append(name)

STEEL = {"name": "steel, linear", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 1500, "density_t_mm3": 7.85e-9}
BEAM = "from build123d import Box, Pos\npart = Pos(100, 0, 0) * Box(200, 10, 5)\n"
ENDS = {"ROOT": {"plane": {"axis": "x", "at": 0}}, "TIP": {"plane": {"axis": "x", "at": 200}}}
def engine(S, cad=BEAM, mode="full", env=None, mate=None):
    """(exit code, results.json or {}, what it printed); mode "coarse": the level of its one mesh"""
    pd = Path(tempfile.mkdtemp(prefix="ratchet-tf-")); (pd / "cad").mkdir(); (pd / "cad" / "part.py").write_text(cad, encoding="utf-8"); (pd / "setup.json").write_text(json.dumps(S), encoding="utf-8")
    if mate: (pd / "inputs").mkdir(); subprocess.run([sys.executable, "-c", "import sys, build123d as b; g = {}; exec(sys.argv[1], g); b.export_step(g['part'], sys.argv[2])", mate, str(pd / "inputs" / "up.step")], check=True)
    r = subprocess.run([sys.executable, str(APP / "engine.py"), str(pd), mode], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=APP, timeout=900,
                       env={**os.environ, "ENGINE_LOCK": str(pd / "lock"), "RATCHET_EXTERNAL_SOLVER": "off", "PYTHONUTF8": "1", **(env or {})})
    f = pd / ("fea/coarse/level.json" if mode == "coarse" else "results.json")
    return r.returncode, json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}, r.stdout + r.stderr


def parts(*names, **g):
    """Functions and constants of engine.py by name: importing it would start a run."""
    t = ast.parse((APP / "engine.py").read_text(encoding="utf-8"))
    own = lambda n: [n.name] if isinstance(n, ast.FunctionDef) else [x.id for x in n.targets if isinstance(x, ast.Name)] if isinstance(n, ast.Assign) else []
    exec(compile(ast.Module([n for n in t.body if set(own(n)) & set(names)], []), "engine.py", "exec"), g); return g


def no_supports():
    """A thermal setup has no supports: leaving "bcs" out crashed with a KeyError, and the other mesh level then blamed the memory."""
    mat = {**STEEL, "conductivity_W_mK": 50, "specific_heat_J_kgK": 480, "expansion_per_K": 1.2e-5}
    S = {"analysis": "thermal", "material": mat, "mesh": {"size_mm": 8}, "regions": ENDS, "probes": {"T": {"region": "TIP", "field": "T", "comp": "T", "reduce": "mean"}},
         "loads": [{"type": "heat_power", "region": "TIP", "power_W": 1}, {"type": "film", "region": "ROOT", "h_W_m2K": 1000, "sink_C": 20}]}
    rc, R, said = engine(S); T = (R.get("levels", {}).get("fine") or {}).get("probes", {}).get("T")
    check("thermal without bcs: T = 20 + 1/(1000 x 5e-5) + 1 x 0.2/(50 x 5e-5) = 120 C", T is not None and abs(T - 120) < 0.5, (rc, T, said[-500:]))


def mesher_crash():
    """The memory is named only when it was full."""
    said = []; E = parts("AGAIN", "MESH_FULL", "mesher_died", die=lambda c, s, m, note=None, kind=None: said.append(m), check_abort=lambda: None, GMSH_PROCS=[], time=time, NoRoom=SystemExit)
    for rc, full in ((-11, False), (3221225477, False), (0, False), (137, True), (0xC0000017, True)):
        E["GMSH_PROCS"][:] = [type("P", (), {"returncode": rc, "poll": lambda self: self.returncode})()]; said.clear(); E["mesher_died"]("fine")
        check(f"mesher gone with exit code {rc}: " + ("the memory" if full else "a crash, no word of memory"), len(said) == 1 and ("memory" in said[0]) == full, said)


def shell_mesher_crash():
    """The shell mesh ran inside the engine process: a crash of Gmsh took the run down without a word."""
    d = Path(tempfile.mkdtemp(prefix="ratchet-tf-")); (d / "sitecustomize.py").write_text("import os, gmsh\ngmsh.model.mesh.generate = lambda dim: os._exit(77)\n", encoding="utf-8")  # Gmsh gone in the middle of a mesh, in whichever process meshes
    S = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5, "auto_passes": 0}, "shell": {"faces": [6], "thickness_mm": 5}, "regions": ENDS, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3, 4, 5, 6]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -5]}]}
    rc, _, said = engine(S, env={"PYTHONPATH": str(d)})
    check("Gmsh crashes on a shell: the run ends in words", rc == 2 and "The mesh step stopped early" in said and "(exit code 77)" in said, (rc, said[-500:]))
    rc, R, said = engine(S); u = ((R.get("levels") or {}).get("fine") or {}).get("umax_mm"); check("the same shell without a crash: a result", rc in (0, 1) and bool(R.get("levels")), (rc, u, said[-500:]))
    S["bcs"][0]["dofs"] = [1, 2, 3]; rc, _, said = engine(S, mode="coarse"); check("a shell on a hinge along one edge: refused, with the rotations to hold", rc == 5 and "it can still turn about y." in said and "hold its rotations too" in said, (rc, said[-500:]))


def judged_by_plastic():
    """A passed run that a plastic strain, a temperature or a mating part judged said "SF NOT COMPUTED ... nothing checks the result"."""
    import server
    R = {"analysis": "static", "pass": True, "sf": None}
    for k, v in (("plastic", {"max": 1e-4, "pass": True}), ("temperature", {"max_C": 50, "pass": True}), ("parts", {"PIN": {"pass": True}})): check(f"judged by {k}: not SF NOT COMPUTED", not server.sf_missing({**R, k: v}))
    check("judged by nothing: SF NOT COMPUTED", server.sf_missing(R) and server.sf_missing({**R, "sf_missing": True}))
    check("the engine's answer wins", not server.sf_missing({**R, "sf_missing": False}))


def plastic_mesh_check():
    """The strain that criteria.plastic_strain_max judges went from 0.00075 to 0.00125 between the two meshes and nobody was told."""
    import nonlinear as N
    S = {"criteria": {"plastic_strain_max": 0.002}, "probes": {}}; r = lambda v: {"probes": {}, "nonlinear": {"plastic_strain_max": v}}; ch = lambda a, b, s=S: N.change(s, r(a), r(b), {})
    check("0.00075 to 0.00125 is a change of 67 %", abs(ch(.00075, .00125).get("plastic_strain", 0) - 66.7) < 0.1, ch(.00075, .00125))
    check("a strain far below its limit does not hold up the check", abs(ch(1e-5, 1.2e-5)["plastic_strain"]) < 2)
    check("no limit, no check", ch(.00075, .00125, {"probes": {}}) == {})


def small_turns():
    """50 N at the end of a 200 mm beam turn that end by 2.7 degrees. Without NLGEOM the steps that iterate have linear strains, but the rigid load face and the bolt turned by their true angle: 250 to 300 MPa
    at the free end and a bolt force of 2787 N. By hand: 6.4 mm, 240 MPa at the root, about nothing at the end. The bolt force is that of the same run with large_deflection (873 N)."""
    from concurrent.futures import ThreadPoolExecutor; import connections
    L = connections.small_turns(["*RIGID BODY, NSET=RB_My face, REF NODE=3, ROT NODE=4"], {"RB_My face": [1]}, {1: (0, 1, 0), 3: (0, 0, 0)}); check("a rigid body whose name has a space is written as equations too", len(L) == 9 and not any("RIGID" in l for l in L), L)
    probe = lambda r, f, c, m: {"region": r, "field": f, "comp": c, "reduce": m}; TOP = "from build123d import Box, Cylinder, Pos\npart = "
    base = lambda F=50, **k: {"analysis": "static", "material": dict(STEEL), "mesh": {"size_mm": 6, "curvature_pts": 0}, "regions": dict(ENDS), "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}],
                              "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -F]}], "probes": {"uz": probe("TIP", "U", "uz", "mean"), "tip": probe("TIP", "S", "mises", "max"), "vm": probe("ALL", "S", "mises", "max")}, **k}
    P = base(nonlinear={"plasticity": True}); P["material"]["plastic_curve"] = [[1500, 0], [1600, 0.05]]
    T = base(25, analysis="transient", time={"end_s": 0.012, "dt_s": 0.0003, "outputs": 12}); [v.update(time="min" if n == "uz" else "max") for n, v in T["probes"].items()]
    two = [{"name": "UP", "step": "inputs/up.step", "material": dict(STEEL)}]; faces = {"LOW": {"plane": {"axis": "z", "at": 2.5}}, "UPP": {"plane": {"axis": "z", "at": 2.5}, "body": "UP"}}; pair = {"name": "C1", "type": "contact", "a": "LOW", "b": "UPP"}
    L = base(100, mating_parts=two, connections=[{**pair, "friction": 0.0}]); L["regions"].update(faces, ROOT={**ENDS["ROOT"], "body": "*"}, TIP={**ENDS["TIP"], "body": "UP"})
    B = base(mating_parts=two, connections=[{**pair, "friction": 0.2}, {"name": "B1", "type": "bolt", "head": "HEAD", "thread": "NUT", "d_mm": 5, "preload_N": 1000}]); B["mesh"]["size_mm"] = 5
    B["regions"].update(faces, HEAD={"plane": {"axis": "z", "at": 7.5}, "body": "UP"}, NUT={"and": [{"plane": {"axis": "z", "at": -2.5}}, {"box": {"x": [168, 182]}}]})
    C = {"plastic": (P, BEAM, None), "over time": (T, BEAM, None), "contact": (L, BEAM, TOP + "Pos(100, 0, 5) * Box(200, 10, 5)\n"),
         "bolted": (B, TOP + "Pos(100, 0, 0) * Box(200, 10, 5) - Pos(175, 0, 0) * Cylinder(2.75, 5)\n", TOP + "Pos(175, 0, 5) * (Box(20, 10, 5) - Cylinder(2.75, 5))\n")}
    pick = lambda v: min(v.values(), key=lambda x: -abs(x)) if isinstance(v, dict) else v
    with ThreadPoolExecutor(2) as x: R = dict(zip(C, x.map(lambda c: engine(c[0], c[1], "coarse", mate=c[2]), C.values())))
    for n, (rc, lv, said) in R.items():
        p = {k: pick(v) for k, v in (lv.get("probes") or {}).items()}; end, root = 12 if n == "contact" else 6, (225, 290)
        check(f"{n}: the end moves {p.get('uz')} mm (6.4), {p.get('tip')} MPa there (about 0), {p.get('vm')} MPa at most (240)", rc == 0 and bool(p) and 6.15 < -p["uz"] < 6.55 and p["tip"] < end and root[0] < p["vm"] < root[1], (rc, p, said[-400:]))
    F = {k: v.get("axial_N") for k, v in ((R["bolted"][1].get("connections") or {}).get("B1") or {}).items()}
    check(f"the bolt force: {F} (1000 N, then 873 N)", abs(F.get("preload", 0) - 1000) < 1 and abs(F.get("static", 0) - 873) < 20)


def sharp_corners():
    """A run that ended on the 20 mm fillet of a rocker arm called the peak there a sharp corner. Five parts with inside corners and five with only fillets, meshed coarse: every surface point is asked."""
    import gmsh, numpy as np, zones
    from build123d import Align, Axis, Box, Cylinder, Pos, Rot, export_step, fillet
    A0 = (Align.MIN,) * 3; H = (Align.CENTER, Align.CENTER, Align.MIN); d = Path(tempfile.mkdtemp(prefix="ratchet-sc-")); sys.path.insert(0, str(APP / "live_stress" / "models"))
    ell = Box(60, 20, 8, align=A0) + Box(8, 20, 50, align=A0); boss = Box(60, 60, 8, align=H) + Pos(0, 0, 8) * Cylinder(12, 25, align=H); shaft = Cylinder(15, 40, align=H) + Pos(0, 0, 40) * Cylinder(10, 40, align=H)
    pocket = Box(60, 40, 20, align=A0) - Pos(10, 10, 8) * Box(40, 20, 20, align=A0); arm = Box(60, 20, 8, align=A0) + Pos(20, 0, 0) * Rot(0, -45, 0) * Box(40, 20, 8, align=A0)
    near = lambda a, b: abs(a - b) < 1e-3; ring = lambda s, z, r: s.edges().filter_by(lambda e: near(e.center().Z, z) and near(e.length, 2 * np.pi * r)); r_ = lambda x: np.hypot(x[0], x[1])
    import rocker_arm
    pr = fillet(pocket.edges().filter_by(Axis.Z).filter_by(lambda e: 5 < e.center().X < 55 and 5 < e.center().Y < 35), 6); pr = fillet(pr.edges().filter_by(lambda e: near(e.bounding_box().min.Z, 8) and near(e.bounding_box().max.Z, 8)), 3)
    wx = lambda x: near(x[0], 10) or near(x[0], 50); wy = lambda x: near(x[1], 10) or near(x[1], 30); floor = lambda x: near(x[2], 8) and 9.99 < x[0] < 50.01 and 9.99 < x[1] < 30.01
    P = {"L bracket": (ell, 10, 90, lambda x: near(x[0], 8) and near(x[2], 8)), "boss on a plate": (boss, 12, 90, lambda x: near(x[2], 8) and abs(r_(x) - 12) < 0.05), "shaft shoulder": (shaft, 10, 90, lambda x: near(x[2], 40) and abs(r_(x) - 10) < 0.05),
         "pocket": (pocket, 10, 90, lambda x: floor(x) and (wx(x) or wy(x)) or x[2] > 8 and wx(x) and wy(x)), "arm at 45 degrees": (arm, 10, 45, lambda x: near(x[2], 8) and near(x[0], 28)),
         "rocker arm, R20": (rocker_arm.part, 12, None, None), "L bracket, R2": (fillet(ell.edges().filter_by(lambda e: near(e.center().X, 8) and near(e.center().Z, 8)), 2), 10, None, None), "boss, R3": (fillet(ring(boss, 8, 12), 3), 12, None, None),
         "shaft, R2": (fillet(ring(shaft, 40, 10), 2), 10, None, None), "pocket, R6 and R3": (pr, 10, None, None)}
    for n, (s, size, deg, on) in P.items():
        export_step(s, str(d / "p.step")); gmsh.initialize(["-nopopup"], interruptible=False); o = gmsh.option.setNumber; o("General.Terminal", 0); o("General.NumThreads", 1); o("Mesh.MeshSizeMax", size); o("Mesh.MeshSizeMin", size / 20); o("Mesh.MeshSizeFromCurvature", 8)
        gmsh.model.occ.importShapes(str(d / "p.step")); gmsh.model.occ.synchronize(); gmsh.model.mesh.generate(3); gmsh.model.mesh.setOrder(2); ids, X, _ = gmsh.model.mesh.getNodes(); ids = ids.astype(np.int64); q = np.argsort(ids); ids, X = ids[q], X.reshape(-1, 3)[q]
        R = np.searchsorted(ids, gmsh.model.mesh.getElementsByType(11)[1].reshape(-1, 10).astype(np.int64)[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]); fid = {}   # gmsh and CalculiX number the last two midside nodes the other way round
        for _, f in gmsh.model.getEntities(2): fid.update({tuple(sorted(t)): f for t in np.searchsorted(ids, gmsh.model.mesh.getElementsByType(9, f)[1].reshape(-1, 6)[:, :3].astype(np.int64)).tolist()})
        gmsh.finalize(); K = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)); bf = [(e, k, R[e][list(c)]) for e in range(len(R)) for k, c in enumerate(K) if tuple(sorted(R[e][list(c)].tolist())) in fid]; bf = (np.array([b[0] for b in bf]), np.array([b[1] for b in bf]), np.array([b[2] for b in bf]))
        got = {i: zones.inside_corner(X, R, bf, fid, i) for i in np.unique(bf[2]).tolist()}
        if deg is None: check(f"{n}: no point is a sharp corner", not (bad := {i: v for i, v in got.items() if v}), [(X[i].round(1).tolist(), v) for i, v in bad.items()][:5])
        else: at = [v for i, v in got.items() if on(X[i])]; check(f"{n}: every point of the inside edge is one, of {deg} degrees", len(at) > 1 and all(v and abs(v - deg) < 3 for v in at), at)
    E = parts("grows_at", "next_pass_nodes", "solve_memory", "no_next_pass", os=os, solvers=__import__("solvers"), math=__import__("math"), mem_total=lambda: 0, USED_MEM={}); at = {"xyz": [1, 2, 3], "connection": None, "support": None, "corner_deg": None}; os.environ.pop("MAX_NODES", None)
    end = lambda n, c, **k: E["no_next_pass"](n, 3, 6.0, 1.5, {"nodes": 1000}, {"nodes": 2800}, {"sig": c}, 0.1, {"worst": "sig", "mag": 8.0}, "sig", {**at, **k})
    check("a peak that grows on a fillet: refine once more", end(2, 9.0) is None, end(2, 9.0)); check("... and after the last pass: not a corner, a finer mesh there", end(3, 9.0)[0] == "pass_cap" and "smooth place at [1, 2, 3]" in end(3, 9.0)[1], end(3, 9.0))
    for k, w in (({"corner_deg": 90.0}, "a sharp inside corner of 90 degrees at [1, 2, 3]"), ({"connection": "B1"}, "the edge of the joint B1"), ({"support": "ROOT"}, "the edge of the support ROOT")): check(f"a peak that grows at {w}: said so", end(2, 9.0, **k)[0] == "singular" and w in end(2, 9.0, **k)[1], end(2, 9.0, **k))
    check("a peak that falls is no singular point", end(2, -9.0, corner_deg=90.0)[0] == "stalled", end(2, -9.0, corner_deg=90.0))


def far_too_large():
    """200000 MPa on a held block: the message blamed a body that moved away, and named the load nowhere."""
    say = parts("plausibility")["plausibility"]; msg = lambda **k: next(f["msg"] for f in say(100.0, umax=500.0, **k) if f["code"] == "displacement")
    big = msg(stress=2e5, yld=250.0); check("a load far beyond the yield is named first", 0 < big.find("the load is far too large") < big.find("a body has moved away"), big)
    check("a body that drifts at low stress: the load is not blamed", "load is far" not in msg(stress=10.0, yld=250.0) and "load is far" not in msg(), msg(stress=10.0, yld=250.0))


def shell_fatigue_once():
    """A shell with fatigue got a second line about steps, though no number of steps helps."""
    S = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5}, "shell": {"faces": [6], "thickness_mm": 5}, "regions": ENDS, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -50]}],
         "fatigue": {"Sf_MPa": 200, "Sut_MPa": 500}}
    rc, _, said = engine(S); check("a shell with fatigue: one reason, not two", rc == 5 and "shell does not support fatigue" in said and "fatigue needs >= 2" not in said, (rc, said[-600:]))
    del S["shell"]; S.pop("loads"); S["steps"] = [{"name": n, "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, f]}]} for n, f in (("up", 50), ("down", -50))]; S["fatigue"]["steps"] = ["up", "up"]
    rc, _, said = engine(S); check("fatigue between a load case and itself is refused, it is no swing at all", rc == 5 and "fatigue needs >= 2 different" in said, (rc, said[-600:]))


def bolt_on_held_face():
    """The nut on the held face of the lower plate: its force goes straight into the ground, and the force balance was off by up to 998 %."""
    st = {"name": "steel", "E_MPa": 200000, "nu": 0.3}; at = lambda z, r, **k: {"and": [{"plane": {"axis": "z", "at": z}}, {"cylinder": {"center": [0, 0, z], "axis": "z", "radius": r, "inside": True}}], **k}
    S = {"analysis": "static", "material": {**STEEL}, "mesh": {"size_mm": 6, "auto_refine": False}, "mating_parts": [{"name": "LOW", "step": "inputs/up.step", "material": st}],
         "regions": {"UNDER": {"plane": {"axis": "z", "at": 0}}, "TOP": {"plane": {"axis": "z", "at": 0}, "body": "LOW"}, "HEAD": at(8, 8), "NUT": at(-8, 8, body="LOW"), "FIX": {"plane": {"axis": "z", "at": -8}, "body": "LOW"}, "SIDE": {"plane": {"axis": "x", "at": 15}}},
         "bcs": [{"region": "FIX", "dofs": [1, 2, 3]}], "connections": [{"name": "J", "type": "contact", "a": "UNDER", "b": "TOP", "friction": 0.2}, {"name": "B", "type": "bolt", "head": "HEAD", "thread": "NUT", "d_mm": 8, "preload_N": 10000}],
         "steps": [{"name": "shear", "loads": [{"type": "force", "region": "SIDE", "vector": [500, 0, 0]}]}]}
    plate = lambda z: f"from build123d import Box, Cylinder, Pos\npart = Pos(0, 0, {z}) * (Box(30, 30, 8) - Cylinder(4.25, 20))\n"
    rc, L, said = engine(S, plate(4), "coarse", mate=plate(-4)); eq = L.get("equilibrium") or {}
    check("a bolt on a held face: the forces balance", rc == 0 and bool(eq) and max(abs(v) for e in eq.values() for v in e["force_residual"]) < 5, (rc, eq, said[-900:]))


def early_switch():
    """The first contact method gives up early (a small increment means it will not settle), the second starts with larger ones and may cut as far as any other run."""
    import connections, nonlinear; d = Path(tempfile.mkdtemp(prefix="ratchet-tf-")); (d / "job.inp").write_text(f"*CONTACT PAIR, INTERACTION=I, {connections.BY_NODES}\n*STATIC\n{nonlinear.FIRST_TRY}\n")
    least = lambda s: float(s.split(",")[2]); done = connections.face_contact(d); s = (d / "job.inp").read_text().splitlines()
    check("the second contact method starts with the full range of increments", done and connections.BY_FACES in s[0] and s[2] == nonlinear.SECOND_TRY and least(nonlinear.SECOND_TRY) == least(nonlinear.STATIC) < least(nonlinear.FIRST_TRY) < 0.006, s)


def lug_peels_open():
    """A lift on a bolted lug peels its joint open row by row: the first contact method stopped at 43% of the load and the run gave nothing."""
    st = {"name": "steel", "E_MPa": 200000, "nu": 0.3}; at = lambda z, **k: {"and": [{"plane": {"axis": "z", "at": z}}, {"cylinder": {"center": [0, 0, z], "axis": "z", "radius": 7.5, "inside": True}}], **k}
    S = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 8, "auto_refine": False}, "mating_parts": [{"name": "LOW", "step": "inputs/up.step", "material": st}],
         "regions": {"UNDER": {"plane": {"axis": "z", "at": 0}}, "TOP": {"plane": {"axis": "z", "at": 0}, "body": "LOW"}, "HEAD": at(8), "NUT": at(-10, body="LOW"), "FIX": {"plane": {"axis": "z", "at": -10}, "body": "LOW"}, "SIDE": {"plane": {"axis": "x", "at": 60}}},
         "bcs": [{"region": "FIX", "dofs": [1, 2, 3]}], "connections": [{"name": "J", "type": "contact", "a": "UNDER", "b": "TOP", "friction": 0.2}, {"name": "B", "type": "bolt", "head": "HEAD", "thread": "NUT", "d_mm": 8, "preload_N": 10000}],
         "steps": [{"name": "lift", "loads": [{"type": "force", "region": "SIDE", "vector": [0, 0, 3000]}]}]}
    plate = lambda z, h: f"from build123d import Box, Cylinder, Pos\npart = Pos(20, 0, {z}) * Box(80, 40, {h}) - Cylinder(4.25, 40)\n"
    rc, L, said = engine(S, plate(4, 8), "coarse", mate=plate(-5, 10)); c = L.get("connections") or {}; N, B = [c.get(n, {}).get("lift", {}).get(k, 0) for n, k in (("J", "normal_N"), ("B", "axial_N"))]
    check("a lug whose joint peels open: solved to the full load", rc == 0 and abs(B - N - 3000) < 5 and 15000 < B < 19000, (rc, N, B, said[-900:]))  # rigid plates turning about the edge x = -20: at least 12000 N in the joint


AL = {"name": "aluminium", "E_MPa": 70000, "nu": 0.33, "yield_MPa": 270, "density_t_mm3": 2.7e-9}
def cubes(joint, **more):
    """A 10 mm cube held at its bottom (z = 0), and a second one, UP, over it that is pushed down."""
    on = lambda at, **k: {"plane": {"axis": "z", "at": at}, **k}; top = more.pop("top", 20)
    return {"analysis": "static", "material": AL, "mesh": {"size_mm": 4, "auto_refine": False}, "mating_parts": [{"name": "UP", "step": "inputs/up.step", "material": AL}], "regions": {"FLOOR": on(0), "A": on(10), "B": on(top - 10, body="UP"), "TOP": on(top, body="UP")},
            "bcs": [{"region": "FLOOR", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TOP", "vector": [0, 0, -1000]}], "connections": [joint] if joint else [], **more}

CUBE = lambda z, cut="": f"from build123d import Box, Pos\npart = Pos(0, 0, {z + 5}) * Box(10, 10, 10){cut}\n"
def bond_over_a_gap():
    """Two cubes 0.5 mm apart, "Bonded": solved without a word, with a deflection of 4e11 mm."""
    for gap, tol, ok in ((0, None, True), (0.03, None, True), (0.5, None, False), (0.5, 0.6, True)):
        S = cubes({"name": "Bonded", "type": "bonded", "a": "A", "b": "B", **({"tol_mm": tol} if tol else {})}, top=20 + gap); rc, L, said = engine(S, CUBE(0), "coarse", mate=CUBE(10 + gap)); u = (L.get("assembly") or {}).get("move_mm")
        if ok: check(f"bonded, gap {gap} mm, tol_mm {tol}: solved, moves about F L / (E A) = 0.0029 mm", rc == 0 and u and 0.002 < u < 0.004 and not [f for f in L["plausibility"] if f["code"] == "bond_gap"], (rc, u, L.get("plausibility"), said[-500:]))
        else: check(f"bonded, gap {gap} mm: refused before the mesh, in words", rc == 5 and "The two faces of 'Bonded' are 0.5 mm apart. Move the part so that they touch, or set 'Gap closed' (tol_mm) to at least 0.5 mm." in said and "nodes" not in said, (rc, u, said[-500:]))


def bond_known_from_the_setup():
    """The same from the static check of the setup (page and MCP), before any run."""
    import check as kept; pd = Path(tempfile.mkdtemp(prefix="ratchet-tf-")); (pd / "cad").mkdir(); (pd / "inputs").mkdir(); make = "import sys, build123d as b\nfor s, f in zip(sys.argv[1::2], sys.argv[2::2]): g = {}; exec(s, g); b.export_step(g['part'], f)"
    subprocess.run([sys.executable, "-c", make, CUBE(0), str(pd / "cad" / "part.step"), CUBE(10.5), str(pd / "inputs" / "up.step")], check=True, capture_output=True)
    for tol in (None, 0.6):
        for a in ("A", {"and": ["A", {"cylinder": {"center": [0, 0, 10], "axis": "z", "radius": 4, "inside": True}}]}):
            t0 = time.time(); r = kept.run(pd, cubes({"name": "Bonded", "type": "bonded", "a": a, "b": "B", **({"tol_mm": tol} if tol else {})}, top=20.5))
            check(f"the check of the setup, tol_mm {tol}: " + ("no complaint" if tol else "the gap") + f" ({time.time() - t0:.1f} s)", r.returncode == (0 if tol else 5) and ("0.5 mm apart" in r.stdout + r.stderr) == (not tol), (r.returncode, r.stdout, r.stderr))
    r = kept.run(pd, cubes(None, top=20.5)); check("the check of the setup: a part that nothing holds, by name", r.returncode == 5 and "Nothing holds UP" in r.stdout + r.stderr, (r.returncode, r.stdout, r.stderr))


def bond_partly_open():
    """A step in the face: what is not joined is a warning in the result, and a bond on a few points is refused."""
    S = cubes({"name": "Bonded", "type": "bonded", "a": "A", "b": {"or": ["B", {"plane": {"axis": "z", "at": 10.4}}], "body": "UP"}}); S["mesh"]["size_mm"] = 2
    for wide, ok in ((6, True), (0.6, False)):  # mm of the 10 mm that touch
        rc, L, said = engine(S, CUBE(0), "coarse", mate=CUBE(10, f" - Pos({wide}, 0, 10) * Box(10, 20, 0.8)")); f = [f["msg"] for f in L.get("plausibility") or [] if f["code"] == "bond_gap"]
        if ok: check("60 % of the faces touch: solved with a warning", rc == 0 and len(f) == 1 and "touch on 60 %" in f[0] and "0.4 mm" in f[0], (rc, f, said[-600:]))
        else: check("6 % of the faces touch: refused", rc == 5 and "touch on only 6 % of their area" in said, (rc, f, said[-600:]))


def bond_with_loose_rim():
    """Two faces that lie on each other fully but for a rim of 0.03 mm: "Part of Bonded is not joined" stood in the result, for the mesh points of that rim."""
    S = cubes({"name": "Bonded", "type": "bonded", "a": "A", "b": "B"}); rc, L, said = engine(S, CUBE(0), "coarse", mate=CUBE(10).replace("Pos(0, 0,", "Pos(0.03, 0,"))
    check("a full overlap: solved, and nothing says that a part of it is not joined", rc == 0 and not L.get("tie_warnings") and not [f for f in L["plausibility"] if f["code"] == "bond_gap"], (rc, L.get("tie_warnings"), L.get("plausibility"), said[-600:]))


def held_by_nothing():
    """A bolt holds along its axis only: the part above it slid away by 1e10 mm and that was a result."""
    S = cubes({"name": "Bolt", "type": "bolt", "head": "TOP", "thread": "A", "d_mm": 5, "preload_N": 100}); S["loads"][0]["vector"] = [100, 0, 0]
    rc, L, said = engine(S, CUBE(0), "coarse", mate=CUBE(10)); check("held by a bolt alone, pushed sideways: ends in words that name the part", rc == 5 and "UP is not held: it can still " in said, (rc, (L.get("assembly") or {}).get("move_mm"), said[-700:]))
    S = cubes({"name": "C", "type": "contact", "a": "A", "b": "B", "friction": 0}); S["loads"].append({"type": "force", "region": "TOP", "vector": [100, 0, 0]})
    rc, L, said = engine(S, CUBE(0), "coarse", mate=CUBE(10)); check("on a contact alone, pushed sideways: named too, and no advice to take away a friction that is not there", rc == 2 and "Nothing but contact holds UP" in said and '"friction": 0' not in said, (rc, said[-900:]))
    two = "from build123d import Box, Pos\npart = Box(10, 10, 10) + Pos(20, 0, 0) * Box(10, 10, 10)\n"; x = lambda v: {"plane": {"axis": "x", "at": v}}
    S = {"analysis": "static", "material": AL, "mesh": {"size_mm": 4, "auto_refine": False}, "bcs": [{"region": x(-5), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": x(25), "vector": [100, 0, 0]}]}
    rc, L, said = engine(S, two, "coarse"); check("a loose second solid in the Part: named by its place", rc == 5 and "Nothing holds the separate piece of the Part around (20, " in said, (rc, said[-700:]))


def plastic_run():
    """A yielding part judged by its plastic strain ended with KeyError 'plastic_strain' once its two meshes were compared, so both solves were lost."""
    S = {"analysis": "static", "nonlinear": {"plasticity": True}, "material": {**STEEL, "yield_MPa": 250, "plastic_curve": [[250, 0], [400, 0.1]]}, "mesh": {"size_mm": 5}, "regions": ENDS, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}],
         "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -60]}], "probes": {"uz": {"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean"}}, "convergence": {"probes": ["uz"], "tol_pct": 5}, "criteria": {"plastic_strain_max": 0.02}}
    rc, R, said = engine(S); ch = R.get("change_pct") or {}
    check("a part judged by its plastic strain: the run ends with a result", "KeyError" not in said and R.get("plastic", {}).get("limit") == 0.02 and "plastic_strain" in ch, (rc, ch, said[-500:]))


def shell_zone():
    """A sheet solved as a shell with a distance around a left-out region ended with an IndexError: the edges were those of a solid element."""
    S = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5}, "shell": {"faces": [6], "thickness_mm": 5}, "regions": ENDS, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3, 4, 5, 6]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -50]}],
         "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, "exclude": [{"region": "ROOT", "distance_mm": 20}]}}
    rc, R, said = engine(S); v = (R.get("sf") or {}).get("stress_MPa"); want = 50 * 180 * 6 / (10 * 25)
    check("a shell with a distance around its held edge: the stress on the edge of that distance", v and abs(v / want - 1) < 0.05, (rc, v, want, said[-500:]))


def no_one_strength():
    """A fibre sheet loaded across its fibres passed with a safety factor of 43 against the strength along them (true: about 1.4)."""
    import contract, mcp_server, strength
    O = {"orthotropic": {"E_MPa": [127278, 9239, 9239], "nu": [0.302, 0.302, 0.49], "G_MPa": [4826, 4826, 3190]}}; H = {"hyperelastic": {"model": "neo_hookean", "constants": {"C10_MPa": 0.24}}}
    S = lambda m, **k: {"analysis": "static", "material": {"name": "x", "density_t_mm3": 1.5e-9, "yield_MPa": 1995.8, **m}, "mesh": {"size_mm": 5}, "regions": ENDS, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -6]}],
                       "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "convergence": {"probes": ["vm"], "tol_pct": 5}, **k}
    crit = {"criteria": {"stress_probe": "vm", "sf_required": 1.5}}
    for n, m, why in (("fibre", O, "needs material.strength_MPa with 1_tension"), ("rubber", H, "tears instead of yielding")):
        rc, R, said = engine(S(m, **crit)); check(f"{n} material with a needed safety factor: refused, with the reason", rc == 5 and why in said and not R, (rc, R.get("sf"), said[-500:]))
        said = [*mcp_server.check_setup(S(m, **crit), None), *contract.check_setup(S(m, **crit))]  # what the tools answer with
        check(f"{n} material: the tools say the same", any(why in x for x in said), said)
        check(f"{n} material: no fatigue", any("fatigue" in x for x in contract.check_setup(S(m, fatigue={"Sf_MPa": 200, "Sut_MPa": 500}))))
    check("without a needed factor it is accepted", contract.check_setup(S(O)) == [], contract.check_setup(S(O)))


TESTS = [plastic_run, shell_zone, no_one_strength, bond_over_a_gap, bond_known_from_the_setup, bond_partly_open, bond_with_loose_rim, held_by_nothing, no_supports, mesher_crash, shell_mesher_crash, judged_by_plastic, plastic_mesh_check, small_turns, sharp_corners, far_too_large, shell_fatigue_once, bolt_on_held_face, early_switch, lug_peels_open]
if __name__ == "__main__":
    for t in TESTS:
        if not sys.argv[1:] or any(a in t.__name__ for a in sys.argv[1:]): t()
    print("ALL PASS" if not fails else f"{len(fails)} FAILED"); sys.exit(bool(fails))
