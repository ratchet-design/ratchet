"""Small static decks written by the app's own engine (app/engine.py level_build), one per load, support and connection
type the app can write. Runs with the app's Python; test_app_decks.py calls it.
Usage: python app_decks.py OUTDIR [case ...]     -> OUTDIR/<case>/fea/coarse/job.inp + OUTDIR/<case>/mesh/part-coarse.inp"""
import json, os, runpy, sys, traceback, types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP = os.path.join(ROOT, "app") if os.path.isdir(os.path.join(ROOT, "app")) else ROOT  # the app is in <root>/app or is <root> itself
M = "from build123d import Align, Box, Cylinder, Pos, Rot\nA = (Align.MIN,) * 3\n"
STEEL = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
ALU = {"name": "aluminium", "E_MPa": 70000, "nu": 0.33, "yield_MPa": 250, "density_t_mm3": 2.7e-9}
plane = lambda ax, at, **k: {"plane": {"axis": ax, "at": at}, **k}
box = lambda **k: {"box": k, "body": "*"}
cyl = lambda c, ax, r, **k: {"cylinder": {"center": c, "axis": ax, "radius": r}, **k}
FIX = [{"region": "ROOT", "dofs": [1, 2, 3]}]
BEAM = M + "part = Box(40, 10, 8, align=A)\n"
BEAM_R = {"ROOT": plane("x", 0), "TIP": plane("x", 40), "TOP": plane("z", 8), "PATCH": {"and": [plane("z", 8), box(x=[20, 30])]}}
PLATE = M + "part = Box(40, 20, 6, align=A) - Pos(25, 10, 3) * Cylinder(5, 6)\n"
PLATE_R = {"ROOT": plane("x", 0), "BORE": cyl([25, 10, 0], "z", 5), "TOP": plane("z", 6), "END": plane("x", 40)}
RING = M + "part = (Pos(0, 0, 4) * (Cylinder(30, 8) - Cylinder(15, 8))) & (Box(30, 30, 8, align=A))\n"
SHAFT = M + "part = Pos(30, 0, 0) * Rot(0, 90, 0) * Cylinder(6, 60)\n"
SURF = cyl([0, 0, 0], "x", 6)
SHAFT_R = {"SURF": SURF, "B1": {"and": ["SURF", box(x=[6, 12])]}, "B2": {"and": ["SURF", box(x=[48, 54])]}, "MID": {"and": ["SURF", box(x=[27, 33])]}, "E0": plane("x", 0), "E1": plane("x", 60)}
LOW = M + "part = Box(20, 16, 8, align=A)\n"
UP = {"UPPER": M + "part = Pos(4, 3, 8) * Box(12, 10, 8, align=A)\n"}
FULL = {"UPPER": M + "part = Pos(0, 0, 8) * Box(20, 16, 8, align=A)\n"}
LOW_R = {"BASE": plane("z", 0), "LF": plane("z", 8), "UF": plane("z", 8, body="UPPER"), "TOP": plane("z", 16, body="UPPER"), "UX": plane("x", 4, body="UPPER"), "UY": plane("y", 3, body="UPPER"),
         "SX": plane("x", 0, body="*"), "SY": plane("y", 0, body="*")}
BASE = [{"region": "BASE", "dofs": [1, 2, 3]}]
SEAT = M + "part = Box(24, 16, 10, align=A) - Pos(12, 8, 10) * Rot(90, 0, 0) * Cylinder(5, 16)\n"
# The pin stands 2 mm above the groove: a slave node on the rim of both parts slides off the other surface at once, and CalculiX keeps
# single ones of them in contact (one of 17 in a row, with tension), which moved its nodal stress there by 0.2
PINB = {"PIN": M + "part = (Pos(12, 8, 10) * Rot(90, 0, 0) * Cylinder(5, 16)) & Box(24, 16, 12, align=A)\n"}
SEAT_R = {"BASE": plane("z", 0), "SEAT": cyl([12, 0, 10], "y", 5), "PINS": cyl([12, 0, 10], "y", 5, body="PIN"), "PY": plane("y", 0, body="PIN"), "PT": plane("z", 12, body="PIN")}
f = lambda r, v, **k: {"type": "force", "region": r, "vector": v, **k}
bolt = lambda name, head, thread, d, P: {"name": name, "type": "bolt", "head": head, "thread": thread, "d_mm": d, "preload_N": P, "E_MPa": 200000}
seat = lambda c, ax, r, at, **k: {"and": [plane(ax, at, **k), {"cylinder": {"center": c, "axis": ax, "radius": r, "inside": True}, **k}], **k}  # the ring under a bolt head
SLEEVE = "part = Pos(0, 0, %d) * (Cylinder(10, 10, align=(Align.CENTER, Align.CENTER, Align.MIN)) - Cylinder(5.5, 30)) & Box(20, 20, 20, align=A)\n"
rem = lambda r, name, cp="distributing", **k: {"type": "remote", "region": r, "name": name, "coupling": cp, **k}


def case(cad, regions, bcs, size, loads=None, steps=None, mates=None, conns=None, mate_scale=1.0, **more):
    s = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": size, "refine": 1.5, "curvature_pts": 0}, "regions": regions, "bcs": bcs}
    if steps: s["steps"] = [{"name": f"s{i + 1}", "loads": l} for i, l in enumerate(steps)]
    else: s["loads"] = loads
    if mates: s["mating_parts"] = [{"name": n, "step": f"inputs/{n.lower()}.step", "material": ALU, "mesh_scale": mate_scale} for n in mates]
    if conns: s["connections"] = conns
    return cad, {**s, **more}, mates or {}


def app_case(name, cad, mates, size):
    """The setup of one of the app's own reference cases, read from the app and not copied: the app's sources are published, these are not."""
    with open(os.path.join(APP, "tests", "reference", name, "setup.json"), encoding="utf-8") as h: s = json.load(h)
    s["mesh"] = {"size_mm": size, "refine": 1.5, "curvature_pts": 0}; s["steps"] = [{"name": "s1", "loads": s.pop("loads")}]; s.pop("probes")
    return cad, s, mates


def plates_case(size):
    """The app's part conn-bolt-01: two plates in contact with friction, one bolt with rigid seats, which the app writes as *EQUATION."""
    d = os.path.join(APP, "parts", "conn-bolt-01"); s = json.load(open(os.path.join(d, "setup.json"), encoding="utf-8")); s["mesh"] = {"size_mm": size, "refine": 1.5, "curvature_pts": 0}; s["probes"] = {}
    s["steps"] = [x for x in s["steps"] if x["name"] == "shear"]  # when the plates are pulled apart, a node at the rim slides off the other plate, here earlier than in CalculiX
    cad = open(os.path.join(d, "cad", "part.py"), encoding="utf-8").read(); return cad, s, {"UPPER": cad + "part = Pos(0, 0, 10) * part\n"}


def shell_case(where, **new):  # a sheet part or reference case of the app with S6 elements, read from the app; `new` replaces parts of its setup
    d = os.path.join(APP, *where.split("/")); s = json.load(open(os.path.join(d, "setup.json"), encoding="utf-8"))
    for k in ("criteria", "convergence", "checks", *(("loads", "steps") if "steps" in new or "modes" in new else ())): s.pop(k, None)
    return open(os.path.join(d, "cad", "part.py"), encoding="utf-8").read(), {**s, "probes": {}, **new}, {}


def tube(**new):
    return (M + "part = Rot(0, 90, 0) * (Cylinder(21, 200) - Cylinder(19, 200))\n",
            {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 8, "refine": 1.5, "curvature_pts": 24}, "shell": {"faces": [4], "thickness_mm": 2}, "regions": {"ROOT": plane("x", -100), "TIP": plane("x", 100)},
             "bcs": [{"region": "ROOT", "dofs": [1, 2, 3, 4, 5, 6]}], "probes": {}, **new}, {})


CASES = {
    # loads
    "force": case(BEAM, BEAM_R, FIX, 3, steps=[[f("TIP", [0, 0, -300])], [f("TIP", [0, 200, 50]), f("PATCH", [0, 0, -400])]]),
    "distributed": case(BEAM, BEAM_R, FIX, 3, steps=[[{"type": "distributed", "region": "TIP", "vector": [500, 0, -100]}], [{"type": "distributed", "region": "PATCH", "vector": [0, 40, -200]}]]),
    "pressure": case(PLATE, PLATE_R, FIX, 3, steps=[[{"type": "pressure", "region": "TOP", "p_MPa": 0.5}], [{"type": "pressure", "region": "BORE", "p_MPa": 20}], [f("END", [1000, 0, 0])]]),
    "bearing": case(PLATE, PLATE_R, FIX, 3, steps=[[{"type": "bearing", "region": "BORE", "force": [2000, 0, 0]}], [{"type": "bearing", "region": "BORE", "force": [0, -500, 0]}]]),
    "centrifugal": case(RING, {"XS": plane("x", 0), "YS": plane("y", 0), "Z0": plane("z", 0)}, [{"region": "XS", "dofs": [1]}, {"region": "YS", "dofs": [2]}, {"region": "Z0", "dofs": [3]}], 3.5,
                        loads=[{"type": "centrifugal", "omega_rad_s": 3000, "axis": [0, 0, 1], "center": [0, 0, 0]}]),
    "centrifugal_body": case(LOW, LOW_R, BASE, 3, steps=[[{"type": "centrifugal", "rpm": 20000, "axis": [0.3, 1, 0], "center": [-20, 0, 3], "body": "UPPER"}], [{"type": "centrifugal", "rpm": 15000, "axis": [0, 0, 1], "center": [10, 8, 0]}, f("TOP", [0, 100, 0])]],
                             mates=FULL, conns=[{"name": "GLUE", "type": "bonded", "a": "LF", "b": "UF"}]),
    # a sudden load over one period of the first bending mode (4 kHz), with damping and results at set times
    "motion": case(BEAM, BEAM_R, FIX, 3, loads=[f("TIP", [0, 100, -300])], analysis="transient", time={"end_s": 2.5e-4, "dt_s": 2.5e-6, "outputs": [6.1e-5, 1.23e-4, 2.5e-4]}, damping={"ratio": 0.05, "f1_Hz": 4000, "f2_Hz": 20000}),
    # supports
    "cyl_support": case(PLATE, PLATE_R, [{"region": "BORE", "dofs": [1, 3], "cyl": {"axis": "z", "center": [25, 10, 0]}}, {"region": "ROOT", "dofs": [2]}], 3, loads=[{"type": "distributed", "region": "END", "vector": [0, 0, 300]}, {"type": "pressure", "region": "TOP", "p_MPa": 0.3}]),
    "coupled_supports": case(SHAFT, SHAFT_R, [{"name": "b1", "region": "B1", "dofs": [1, 2, 3], "coupling": "distributing"}, {"name": "b2", "region": "B2", "dofs": [2, 3], "coupling": "distributing"}, {"name": "tq", "region": "E0", "dofs": [4], "coupling": "distributing"}], 3,
                             steps=[[rem("MID", "bend", force=[0, 0, -800])], [rem("E1", "twist", moment=[20000, 3000, 0])]]),
    "kinematic_support": case(SHAFT, SHAFT_R, [{"name": "hold", "region": "E0", "dofs": [1, 2, 3, 4, 5, 6], "coupling": "kinematic"}], 3, steps=[[rem("E1", "end", "kinematic", force=[100, 0, -200], moment=[5000, 0, 1000])], [rem("E1", "end", "kinematic", force=[0, 300, 0])]]),
    # a rigid end turned against averaged supports: the residual stands still for some 40 iterations before the shaft begins to bend
    "averaged_and_rigid": case(SHAFT, SHAFT_R, [{"name": "b1", "region": "B1", "dofs": [1, 2, 3], "coupling": "distributing"}, {"name": "b2", "region": "B2", "dofs": [2, 3], "coupling": "distributing"}, {"name": "tq", "region": "E0", "dofs": [4], "coupling": "kinematic"}], 3,
                               steps=[[rem("MID", "bend", force=[0, 0, -800])], [rem("E1", "twist", "kinematic", moment=[20000, 3000, 0])]]),
    "remote_offset": case(BEAM, BEAM_R, FIX, 3, loads=[rem("TIP", "arm", force=[50, 100, -200], moment=[1000, 0, 500], at=[60, 5, 20]), f("PATCH", [0, 0, -100])]),
    # connections
    "tie": case(LOW, LOW_R, BASE, 3, loads=[f("TOP", [200, 100, -500])], mates=UP, conns=[{"name": "GLUE", "type": "bonded", "a": "LF", "b": "UF"}], mate_scale=0.8),
    "pin_rigid": case(LOW, LOW_R, BASE, 3, loads=[{"type": "pressure", "region": "TOP", "p_MPa": 4}, {"type": "distributed", "region": "TOP", "vector": [300, 0, 0]}], mates=UP,
                      conns=[{"name": f"P{i}", "type": "pin", "a": {"and": ["LF", box(x=x, y=y)]}, "b": {"and": ["UF", box(x=x, y=y)], "body": "UPPER"}, "dofs": [1, 2, 3]} for i, (x, y) in enumerate((([3, 8], [2, 8]), ([12, 17], [2, 8]), ([5, 15], [9, 14])))]),
    "pin_spring": case(LOW, LOW_R, BASE + [{"region": "UX", "dofs": [1]}, {"region": "UY", "dofs": [2]}], 3, loads=[{"type": "pressure", "region": "TOP", "p_MPa": 10}], mates=UP, conns=[{"name": "BUSH", "type": "pin", "a": "LF", "b": "UF", "dofs": [1, 2, 3], "k_N_per_mm": 1e5}]),
    "contact": case(LOW, LOW_R, BASE + [{"region": "UX", "dofs": [1]}, {"region": "UY", "dofs": [2]}], 3, loads=[{"type": "pressure", "region": "TOP", "p_MPa": 20}], mates=UP, conns=[{"name": "IFACE", "type": "contact", "a": "LF", "b": "UF", "friction": 0}]),
    "contact_friction": case(LOW, LOW_R, BASE, 3, steps=[[{"type": "pressure", "region": "TOP", "p_MPa": 20}], [{"type": "pressure", "region": "TOP", "p_MPa": 20}, {"type": "distributed", "region": "TOP", "vector": [300, 0, 0]}]], mates=UP,
                             conns=[{"name": "IFACE", "type": "contact", "a": "LF", "b": "UF", "friction": 0.3}]),
    "contact_curved": case(SEAT, SEAT_R, BASE + [{"region": "PY", "dofs": [2]}, {"region": "PT", "dofs": [1]}], 3, loads=[{"type": "pressure", "region": "PT", "p_MPa": 10}], mates=PINB, conns=[{"name": "SADDLE", "type": "contact", "a": "SEAT", "b": "PINS", "friction": 0.1}]),
    # bolts: tightened in a first step `preload`, then locked
    # a lug screwed to a plate: contact with friction, the load pulls the lug off the plate and sideways
    "bolt_lug": case(M + "part = Box(50, 30, 12, align=A) - Pos(18, 15, 6) * Cylinder(4, 12)\n",
                     {"BASE": plane("x", 50), "LF": plane("z", 12), "UF": plane("z", 12, body="UPPER"), "HEAD": seat([18, 15, 0], "z", 7.5, 22, body="UPPER"), "TAP": cyl([18, 15, 0], "z", 4), "TIP": plane("z", 44, body="UPPER")}, BASE, 4,
                     steps=[[{"type": "distributed", "region": "TIP", "vector": [0, 0, 1200]}], [{"type": "distributed", "region": "TIP", "vector": [-250, 100, 300]}]],
                     mates={"UPPER": M + "part = Pos(0, 5, 12) * (Box(36, 20, 10, align=A) + Pos(28, 0, 10) * Box(8, 20, 22, align=A)) - Pos(18, 15, 17) * Cylinder(4.5, 10)\n"},
                     conns=[{"name": "IFACE", "type": "contact", "a": "LF", "b": "UF", "friction": 0.2}, bolt("M8", "HEAD", "TAP", 8, 9000)]),
    # a quarter of two sleeves around one bolt, pulled apart at the end faces: the joint of app/tests/reference/bolt-external-load
    "bolt_joint": app_case("bolt-external-load", M + SLEEVE % 0, {"UPPER": M + SLEEVE % 10}, 2.5),
    # points that touch without pressure under rigid bolt seats: did not converge before such a point kept its sideways stiffness
    "bolt_plates": plates_case(13),
    # a split clamp closed by two bolts, one body and no contact: a linear model
    "bolt_clamp": case(M + "part = Box(60, 40, 30, align=A) - Pos(0, 0, 12) * Box(45, 40, 6, align=A) - Pos(12, 10, 15) * Cylinder(3.5, 30) - Pos(12, 30, 15) * Cylinder(3.5, 30)\n",
                       {"BASE": plane("x", 60), "H1": seat([12, 10, 0], "z", 6.5, 30), "T1": seat([12, 10, 0], "z", 6.5, 0), "H2": seat([12, 30, 0], "z", 6.5, 30), "T2": seat([12, 30, 0], "z", 6.5, 0), "END": plane("x", 0)}, BASE, 4,
                       steps=[[f("END", [0, 0, -400])], [{"type": "pressure", "region": "END", "p_MPa": 2}]], conns=[bolt("B1", "H1", "T1", 6, 4000), bolt("B2", "H2", "T2", 6, 2500)]),
}

# decks of shell elements, for test_shell_decks.py
STRIP, ANGLE = "parts/shell-strip-01", "parts/shell-lbracket-01"
SHELLS = {
    "shell_strip": shell_case(STRIP, steps=[{"name": "tip", "loads": [f("TIP", [0, 0, -10])]}, {"name": "band", "loads": [f("TIP", [0, 5, 10]), {"type": "distributed", "region": "BAND", "vector": [0, 0, 3]}]},
                                            {"name": "skin", "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 0.01}]}]),
    "shell_lbracket": shell_case(ANGLE),
    "shell_disc": shell_case("parts/shell-disc-01"),
    "shell_clamped": shell_case("tests/reference/shell-plate-clamped-pressure"),
    "shell_cylinder": shell_case("tests/reference/shell-cylinder-pressure"),
    "shell_tube": tube(loads=[f("TIP", [-1000, 0, -500])]),
    "shell_simply_modes": shell_case("tests/reference/shell-plate-ss-modes"),
    "shell_lbracket_modes": shell_case(ANGLE, analysis="modal", modes=6),
    "shell_tube_modes": tube(analysis="modal", modes=6),
    "shell_strip_buckling": shell_case(STRIP, analysis="buckle", buckle=2, loads=[f("TIP", [-100, 0, 0])]),
    "shell_tube_buckling": tube(analysis="buckle", buckle=8, loads=[f("TIP", [-1000, 0, 0])]),
}


def build(out, name):  # what engine.py "coarse" does before the solve; the engine is loaded as a library, as app/live.py does
    from build123d import export_step
    d = os.path.join(out, name); cad, setup, mates = {**CASES, **SHELLS}[name]; part = lambda src: (g := {}, exec(src, g))[0]["part"]
    for s in ("cad", "inputs"): os.makedirs(os.path.join(d, s), exist_ok=True)
    p = part(cad); export_step(p, os.path.join(d, "cad", "part.step")); b = p.bounding_box()
    json.dump({"solids": 1, "volume_mm3": p.volume, "bbox_mm": [list(b.min), list(b.max)]}, open(os.path.join(d, "cad", "props.json"), "w"))
    for n, src in mates.items(): export_step(part(src), os.path.join(d, "inputs", f"{n.lower()}.step"))
    json.dump(setup, open(os.path.join(d, "setup.json"), "w"), indent=1); setup = json.loads(json.dumps(setup))
    sys.argv = ["engine.py", d, "coarse"]; E = runpy.run_path(os.path.join(APP, "engine.py"), {"WARM": {"lib": True, "cad": True}}, "engine_decks"); sys.modules["engine_decks"] = types.SimpleNamespace(**E)  # a run over time asks for the engine by its name
    E["exprs"](setup); E["validate"](setup); E["cad"](setup["material"]["density_t_mm3"])(); E["sync_faces"](setup)
    Z = E["level_build"](setup, "coarse", setup["mesh"]["size_mm"], E["curv_pts"](setup["mesh"].get("curvature_pts", 0)), [])
    print(f"== {name}: {len(Z.used)} nodes, {len(Z.conn)} elements", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, APP); out, bad = os.path.abspath(sys.argv[1]), 0
    for n in sys.argv[2:] or CASES:
        try: build(out, n)
        except (Exception, SystemExit): bad += 1; print(f"== {n}: FAILED\n{traceback.format_exc()[-1500:]}", flush=True)
    sys.stdout.flush(); os._exit(bad > 0)
