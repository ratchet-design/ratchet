"""DFM check: dfm.limits/sym_cut/write_block on host (stdlib only), then dfm.py on the parts/dfm-* and synthetic benchmarks natively, each in a temp copy.
Every benchmark has one known defect (or none) and must report exactly that rule with the right exit code.
Usage (from the repository folder): pixi run python tests/test_dfm.py [limits|reuse|plate|cnc|print|flat|other ...] (default: all)"""
import contextlib, io, json, os, shutil, subprocess, sys, tempfile, time, types
import testkit  # puts the app folder on sys.path
import dfm

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = {  # part: (exit code, {rule: count or None})
    "dfm-plate-sharp": (1, {"inside_corner_r": 4}), "dfm-plate-web": (1, {"min_web": 1}), "dfm-plate-hole": (1, {"min_hole_d": 1}), "dfm-plate-clean": (0, {}),
    "dfm-plate-slot": (1, {"min_slot": 1}), "dfm-plate-blind": (1, {"through_features": None}), "dfm-plate-laser7": (1, {"laser_7xxx_2xxx": 1}),
    "dfm-cnc-thin": (1, {"min_wall": None}), "dfm-cnc-sidehole": (1, {"reachable": None}), "dfm-cnc-sharp": (1, {"inside_corner_r": 8}), "dfm-cnc-clean": (0, {}),
    "dfm-cnc-spline": (1, {"inside_corner_r": 2}), "dfm-cnc-step": (0, {}), "dfm-cnc-thinweb": (0, {}),
    "dfm-cnc-deephole": (1, {"hole_depth": 1}), "dfm-cnc-deeppocket": (1, {"pocket_depth": None}),
    "dfm-cnc-boss-clean": (0, {}), "dfm-cnc-stacked-fillet": (0, {}), "dfm-millturn-box": (0, {}),
    "dfm-fdm-overhang": (1, {"overhang": 1}), "dfm-fdm-clean": (0, {}),
    "dfm-am-knife": (1, {"knife_edge": None}), "dfm-sla-clean": (0, {}), "dfm-metal-am-clean": (0, {}),
    "dfm-turn-flat": (1, {"revolution": 1}), "dfm-mill-turn": (0, {}),
    "dfm-sheet-bend": (1, {"bend_r": 1, "min_hole_d": 1}), "dfm-sheet-step": (1, {"uniform_thickness": None}), "dfm-sheet-compact-clean": (0, {}),
    "dfm-bar-as-sheet": (1, {"flat_stock": 1}), "dfm-bar-as-plate": (1, {"flat_stock": 1}), "dfm-block-as-sheet": (1, {"flat_stock": 1}), "dfm-block-as-plate": (1, {"flat_stock": 1}),
    "dfm-tube-as-sheet": (1, {"flat_stock": 1}), "dfm-ball-as-plate": (1, {"flat_stock": 1}), "dfm-flat-as-sheet": (0, {}), "dfm-bend-as-sheet": (0, {}), "dfm-arch-as-sheet": (0, {}), "dfm-thick-as-sheet": (1, {"max_thickness": 1}), "dfm-thick-laser": (1, {"max_thickness": 1}),
}

SPLINE = ("from build123d import *\n# 12 mm thick plate, periodic B-spline through-cutout with tight tips (radius ~ 1 mm, limit max(1, 6/3) = 2 mm): extruded B-spline walls, not cylinders\n"
          "with BuildSketch() as sk:\n    with BuildLine():\n        Spline((-20, 0), (-18, 3), (-8, 10), (8, 10), (18, 3), (20, 0), (18, -3), (8, -10), (-8, -10), (-18, -3), periodic=True)\n    make_face()\n"
          "part = Box(100, 60, 12) - extrude(sk.sketch, 12, both=True)\n")
SYNTH = {
    "dfm-cnc-thinweb": ({"part": "dfm-cnc-thinweb", "objective": "min mass", "material": "6061-T6", "process": "3-axis CNC mill"},  # a 1.5 mm web between two bores, 18 mm deep: passes min_wall 0.8, gets the measured thin-wall advisory
                        "from build123d import *\npart = Box(60, 40, 18) - Pos(-8.75, 0, 0) * Cylinder(8, 20) - Pos(8.75, 0, 0) * Cylinder(8, 20)\n"),
    "dfm-cnc-spline": ({"part": "dfm-cnc-spline", "objective": "min mass", "material": "6061-T6", "process": "3-axis CNC mill"}, SPLINE),
    "dfm-plate-slot": ({"part": "dfm-plate-slot", "objective": "min mass", "material": "6061-T6", "process": "abrasive waterjet, 6 mm plate"},
                       "from build123d import *\nwith BuildSketch() as sk:\n    SlotOverall(20, 1.2)\npart = Box(80, 50, 6) - extrude(sk.sketch, 10, both=True)\n"),
    "dfm-plate-blind": ({"part": "dfm-plate-blind", "objective": "min mass", "material": "6061-T6", "process": "abrasive waterjet, 6 mm plate"},
                        "from build123d import *\nwith BuildSketch() as sk:\n    RectangleRounded(20, 15, 2)\npart = Box(80, 50, 6) - Pos(0, 0, 1) * extrude(sk.sketch, 4)\n"),
    "dfm-plate-laser7": ({"part": "dfm-plate-laser7", "objective": "min mass", "material": "7075-T6", "process": "laser cut 6 mm plate"},
                         "from build123d import *\npart = Box(80, 50, 6) - Cylinder(3, 10)\n"),
    "dfm-cnc-deephole": ({"part": "dfm-cnc-deephole", "objective": "min mass", "material": "6061-T6", "process": "3-axis CNC mill"},
                         "from build123d import *\npart = Box(30, 30, 26) - Cylinder(1.0, 30)\n"),
    "dfm-cnc-deeppocket": ({"part": "dfm-cnc-deeppocket", "objective": "min mass", "material": "6061-T6", "process": "3-axis CNC mill", "dfm": {"setup_dirs": [[0, 0, 1], [0, 0, -1]]}},
                           "from build123d import *\npart = Box(40, 40, 20) - Pos(0, 0, 2) * Box(42, 2.0, 16)\n"),
    "dfm-cnc-boss-clean": ({"part": "dfm-cnc-boss-clean", "objective": "min mass", "material": "6061-T6", "process": "3-axis CNC mill"},
                           "from build123d import *\n# Shallow 4 mm pocket next to a 60 mm boss + open-ended step (sharp floor corner OK for flat end mill) + 60-deg beveled acute edge\n"
                           "with BuildSketch() as pk:\n    RectangleRounded(20, 16, 3)\n"
                           "base = Box(80, 40, 12) + Pos(-28, 0, 30) * Box(20, 40, 60) - Pos(10, 0, 2) * extrude(pk.sketch, 6)\n"
                           "with BuildSketch(Plane.XZ) as bevel:\n    Polygon((33, 6), (41, 6), (41, -7), (33, 6))\n"
                           "part = base - Pos(35, 0, 4) * Box(12, 42, 6) - extrude(bevel.sketch, 42, both=True)\n"),
    "dfm-cnc-stacked-fillet": ({"part": "dfm-cnc-stacked-fillet", "objective": "min mass", "material": "6061-T6", "process": "3-axis CNC mill"},
                               "from build123d import *\n# Two coaxial 180-deg concave slot ends (r=4 > 10/3) stacked axially: must NOT sum to a fake 360-deg full hole\n"
                               "with BuildSketch() as s1:\n    SlotOverall(20, 8)\n"
                               "with BuildSketch() as s2:\n    SlotOverall(20, 8)\n"
                               "b = Box(40, 40, 20)\n"
                               "part = b - Pos(14, 0, -10) * extrude(s1.sketch, 10) - Pos(14, 0, 0) * extrude(s2.sketch, 10)\n"),
    "dfm-millturn-box": ({"part": "dfm-millturn-box", "objective": "min mass", "material": "6061-T6", "process": "Mill-turn"},
                         "from build123d import *\npart = Box(30, 30, 20)\n"),
    "dfm-am-knife": ({"part": "dfm-am-knife", "objective": "min mass", "material": "PA12", "process": "SLS nylon"},
                     "from build123d import *\nwith BuildSketch(Plane.XZ) as sk:\n    Polygon((0, 0), (30, 0), (30, 8), (0, 0))\npart = extrude(sk.sketch, 20)\n"),
    "dfm-sla-clean": ({"part": "dfm-sla-clean", "objective": "min mass", "material": "SLA resin", "process": "SLA resin print"},
                      "from build123d import *\npart = Box(20, 20, 10) - Cylinder(2, 12)\n"),
    "dfm-metal-am-clean": ({"part": "dfm-metal-am-clean", "objective": "min mass", "material": "316L stainless", "process": "DMLS"},
                           "from build123d import *\npart = Box(20, 20, 10) - Cylinder(2, 12)\n"),
    "dfm-sheet-step": ({"part": "dfm-sheet-step", "objective": "min mass", "material": "5052-H32", "process": "2 mm sheet, press brake"},
                       "from build123d import *\npart = Box(80, 60, 2) + Pos(0, 0, 2.5) * Box(30, 30, 5)\n"),
    "dfm-sheet-compact-clean": ({"part": "dfm-sheet-compact-clean", "objective": "min mass", "material": "5052-H32", "process": "3 mm sheet, press brake"},
                                "from build123d import *\n# Compact 20x20x3 sheet: each 20x3 side edge is 5.8% of total area (>5%), must NOT false-fail uniform_thickness\n"
                                "part = Box(20, 20, 3)\n"),
}
def _stock(name, process, py, material="steel A36"): SYNTH[name] = ({"part": name, "objective": "min mass", "material": material, "process": process}, "from build123d import *\n" + py + "\n")
for _k, _p in (("sheet", "Sheet metal"), ("plate", "Flat cutting")):  # what is no flat stock at all, and what is
    _stock(f"dfm-bar-as-{_k}", _p, "part = Cylinder(10, 210)"); _stock(f"dfm-block-as-{_k}", _p, "part = Box(40, 40, 40)")
_stock("dfm-tube-as-sheet", "Sheet metal", "part = Cylinder(20, 100) - Cylinder(18, 100)"); _stock("dfm-ball-as-plate", "Flat cutting", "part = Sphere(10)")
_stock("dfm-flat-as-sheet", "Sheet metal", "part = Box(80, 50, 3) - Pos(20, 0, 0) * Cylinder(4, 3)")
_L = lambda t, r: f"part = Pos(25, 0, {t} / 2) * Box(50, 40, {t}) + Pos({-r} - {t} / 2, 0, {r + t} + 25) * Box({t}, 40, 50) + ((Pos(0, 0, {r + t}) * Rot(90, 0, 0) * (Cylinder({r + t}, 40) - Cylinder({r}, 40))) & (Pos(-50, 0, 0) * Box(100, 40, {2 * (r + t)})))"  # an L of thickness t with the inside radius r
_stock("dfm-arch-as-sheet", "Sheet metal", "part = (Rot(90, 0, 0) * (Cylinder(42, 30) - Cylinder(40, 30))) & (Pos(0, 0, 50) * Box(200, 200, 100))")  # half a ring: nearly all of it is the bend
_stock("dfm-bend-as-sheet", "Sheet metal", _L(3, 4)); _stock("dfm-thick-as-sheet", "Sheet metal", _L(5, 12), "6061-T6"); _stock("dfm-thick-laser", "laser cut plate", "part = Box(300, 200, 30)")

CASES = {"limits": [], "reuse": [], "plate": [], "cnc": [], "print": [], "flat": [], "other": []}  # the benchmarks of each case; limits and reuse have none
for _b in BENCH:
    CASES["flat" if "-as-" in _b or "-thick-" in _b else {"plate": "plate", "cnc": "cnc", "fdm": "print", "sla": "print", "am": "print", "metal": "print"}.get(_b.split("-")[1], "other")].append(_b)

def limits_checks():
    L = dfm.limits({"part": "plate-topo", "material": "7075-T6", "objective": "min mass",
                    "process": "Waterjet / laser cut + 3-axis CNC finish (flat 7.2 mm plate, 2D through-cutouts)"})
    res = {"plate-topo -> profile_2d, t 7.2, mill-finished corner r 3.175": (L["process"], L["thickness_mm"], L["inside_corner_r_mm"]) == ("profile_2d", 7.2, 3.175),
           "plate-topo hole >= max(1.5, 0.2 t), web 3": (L["min_hole_d_mm"], L["min_web_mm"]) == (1.5, 3.0)}
    st = {"regions": {"SYM": {"and": [{"plane": {"axis": "y", "at": 0}, "tol": 0.03}], "body": "*"}}, "bcs": [{"region": "SYM", "dofs": [2]}]}; v = lambda y: {"rule": "inside_corner_r", "where": {"point": [1.0, y, 2.0]}}  # loop-20: a violation on the half-model cut plane is not counted
    V2, cut, _ = dfm.sym_cut(st, [v(0.0), v(5.0)]); res["symmetry cut plane violation set aside, the other kept"] = len(V2) == 1 and V2[0]["where"]["point"][1] == 5.0 and len(cut) == 1 and dfm.sym_cut({}, [v(0.0)])[1] == []
    # sym_cut hardening: string names in "and", inline dict regions, empty axis, opposing Z0/Z1 stops, shell symmetry, cyl CSYS
    st_str_and = {"regions": {"END1": {"plane": {"axis": "x", "at": 0}}, "BOT": {"plane": {"axis": "z", "at": 0}}, "ROOT1": {"and": ["END1", "BOT"]}}, "bcs": [{"region": "ROOT1", "dofs": [3]}]}
    res["sym_cut handles string 'and' regions without crashing"] = dfm.sym_cut(st_str_and, [v(0.0)])[1] == []
    st_inline = {"bcs": [{"region": {"plane": {"axis": "y", "at": 0}}, "dofs": [2]}]}
    res["sym_cut handles inline dict region"] = len(dfm.sym_cut(st_inline, [v(0.0), v(5.0)])[1]) == 1
    st_empty_ax = {"regions": {"BAD": {"plane": {"axis": "", "at": 0}}}, "bcs": [{"region": "BAD", "dofs": [1]}]}
    res["sym_cut rejects empty plane axis"] = dfm.sym_cut(st_empty_ax, [v(0.0)])[1] == []
    st_stops = {"regions": {"Z0": {"plane": {"axis": "z", "at": 0}}, "Z1": {"plane": {"axis": "z", "at": 10}}}, "bcs": [{"region": "Z0", "dofs": [3]}, {"region": "Z1", "dofs": [3]}]}
    res["sym_cut excludes opposing axial stops"] = dfm.sym_cut(st_stops, [{"rule": "min_wall", "where": {"point": [1.0, 2.0, 0.0]}}])[1] == []
    st_shell = {"regions": {"SYMY": {"plane": {"axis": "y", "at": 0}}}, "bcs": [{"region": "SYMY", "dofs": [2, 4, 6]}]}
    res["sym_cut matches shell symmetry dofs"] = len(dfm.sym_cut(st_shell, [v(0.0), v(5.0)])[1]) == 1
    L = dfm.limits({"process": "laser cut 3 mm sheet, press brake", "material": "6061-T6"})
    res["6061-T6 sheet: bend r 2t, hole >= t"] = (L["process"], L["bend_r_mm"], L["min_hole_d_mm"]) == ("sheet_metal", 6.0, 3.0)
    L = dfm.limits({"process": "laser cut 12 mm plate", "material": "7075-T6"})
    res["12 mm laser plate: wider web, as-cut corner, 7xxx laser rule"] = L["min_web_mm"] > 3 and L["inside_corner_r_mm"] == 0.5 and L["laser_edge_rule"]
    res["process keywords"] = [dfm.process({"process": p}) for p in ("CNC milled", "CNC milled pocket and outer profile", "SLA resin print", "SLS nylon", "DMLS", "direct metal laser sintering", "turned on a lathe", "FDM")] == \
        ["cnc_3axis", "cnc_3axis", "am_sla", "am_sls", "am_metal", "am_metal", "turning", "am_fdm"]
    res["extended process keywords"] = [
        dfm.process({"process": "3D printed stainless steel", "material": "304 stainless"}),
        dfm.process({"process": "laser sintered 316L", "material": "316L"}),
        dfm.process({"process": "laser sintered metal"}),
        dfm.process({"process": "laser sintered nylon", "material": "PA12"}),
        dfm.process({"process": "electron beam melting", "material": "Ti-6Al-4V"}),
        dfm.process({"process": "CNC milling and turning", "material": "6061-T6"}),
        dfm.process({"process": "CNC lathe with live tooling", "material": "4140 steel"}),
    ] == ["am_metal", "am_metal", "am_metal", "am_sls", "am_metal", "mill_turn", "mill_turn"]
    res["mill-turn keywords"] = [dfm.process({"process": p}) for p in ("Mill-turn", "mill turn", "turn-mill", "Turned and milled", "CNC turn/mill")] == ["mill_turn"] * 5
    res["mill_turn limits = CNC corner/wall rules"] = (lambda L: (L["process"], L["min_wall_mm"], L["inside_corner_r_mm"]) == ("mill_turn", 0.8, 1.0))(dfm.limits({"process": "Mill-turn", "material": "7075-T6"}))
    res["brief dfm override wins & propagates"] = (lambda L: L["min_wall_mm"] == 2.0 and L["min_web_mm"] == 2.0)(dfm.limits({"process": "CNC milled", "dfm": {"min_wall_mm": 2.0}}))
    res["plastic CNC wall 1.5 (incl PP/UHMWPE/PET)"] = all(dfm.limits({"process": "CNC", "material": m})["min_wall_mm"] == 1.5 for m in ("Delrin", "Polypropylene", "PP", "PET", "UHMWPE"))
    res["plastic CNC wall override propagates"] = (lambda L: L["min_wall_mm"] == 2.5 and L["min_web_mm"] == 2.5)(dfm.limits({"process": "CNC", "material": "Delrin", "dfm": {"min_wall_plastic_mm": 2.5}}))
    res["sheet override propagation"] = (lambda L: L["bend_r_mm"] == 5.0 and L["hole_to_bend_mm"] == 10.0 and L["relief_depth_mm"] == 7.0)(dfm.limits({"process": "2 mm sheet, press brake", "material": "5052-H32", "dfm": {"bend_r_mm": 5.0}}))
    res["sheet ratio override propagation"] = (lambda L: L["bend_r_mm"] == 3.0 and L["hole_to_bend_mm"] == 8.0)(dfm.limits({"process": "2 mm sheet, press brake", "material": "5052-H32", "dfm": {"bend_r_ratio": 1.5}}))
    res["sheet temper edge cases"] = (dfm.limits({"process": "2 mm sheet", "material": "5052-H34"})["hard_temper"] is True
                                      and dfm.limits({"process": "2 mm sheet", "material": "7075-O"})["hard_temper"] is False
                                      and dfm.limits({"process": "2 mm sheet", "material": "part6 aluminum"})["hard_temper"] is False)
    res["thickness regex hyphenated alloy & reversed"] = (dfm.limits({"process": "waterjet", "description": "6.35 mm 6061-T6 plate"})["thickness_mm"] == 6.35
                                                          and dfm.limits({"process": "waterjet", "description": "plate 10 mm thick"})["thickness_mm"] == 10.0)
    res["waterjet as-cut finish is not mill_finish"] = (dfm.limits({"process": "waterjet, as-cut finish", "material": "6061-T6"})["mill_finish"] is False
                                                        and dfm.limits({"process": "waterjet, no mill finish", "material": "6061-T6"})["mill_finish"] is False)
    res["SLA unsupported wall is 1.0, supported is 0.5"] = (dfm.limits({"process": "SLA resin"})["min_wall_mm"] == 1.0
                                                            and dfm.limits({"process": "SLA resin", "dfm": {"supports": True}})["min_wall_mm"] == 0.5)
    res["default cnc_3axis setups: all six axis directions; override recorded"] = len(dfm.limits({"process": "CNC milled"})["setup_dirs"]) == 6 and \
        dfm.limits({"process": "CNC milled", "dfm": {"setup_dirs": [[0, 0, 1]]}})["setup_dirs"] == [[0, 0, 1]]
    # write_block safety when markers are reversed
    tmp = tempfile.mkdtemp(prefix="dfm-wb-")
    try:
        old_p = dfm.P; dfm.P = tmp
        rp = os.path.join(tmp, "report.md")
        with open(rp, "w", encoding="utf-8") as f: f.write("intro\n<!-- dfm:end -->\nmid\n<!-- dfm:begin -->\ntail\n")
        dfm.write_block("BODY")
        txt = open(rp, encoding="utf-8").read()
        res["write_block handles reversed markers without duplicating"] = txt.count("mid") == 1 and "<!-- dfm:begin -->\nBODY\n<!-- dfm:end -->" in txt
        dfm.P = old_p
    finally: shutil.rmtree(tmp, ignore_errors=True)
    # _validate_limits / limits rejects bad types, null required limits, thickness_mm<=0, empty setup_dirs
    bad_ok = True
    for bad in ({"process": "CNC", "dfm": {"min_wall_mm": -1}}, {"process": "CNC", "dfm": {"setup_dirs": []}}, {"process": "CNC", "dfm": {"min_wall_mm": "x"}},
                {"process": "2 mm sheet", "dfm": {"bend_r_ratio": "x"}}, {"process": "2 mm sheet", "dfm": {"thickness_mm": 0}}, {"process": "CNC", "dfm": {"min_wall_mm": None}}):
        try: dfm._validate_limits(dfm.limits(bad)); bad_ok = False
        except ValueError: pass
    res["_validate_limits rejects invalid overrides"] = bad_ok
    return res

def bench_checks(names):
    tmp = tempfile.mkdtemp(prefix="dfm-"); res = {}
    try:
        for b in names:
            os.makedirs(os.path.join(tmp, b, "cad"), exist_ok=True)
            if b in SYNTH:
                with open(os.path.join(tmp, b, "brief.json"), "w", encoding="utf-8") as f: json.dump(SYNTH[b][0], f)
                with open(os.path.join(tmp, b, "cad", "part.py"), "w", encoding="utf-8") as f: f.write(SYNTH[b][1])
                continue
            for f in ("brief.json", os.path.join("cad", "part.py")): shutil.copy(os.path.join(APP, "parts", b, f), os.path.join(tmp, b, f))
        # Also prepare an exit-5 invalid-override check dir
        os.makedirs(os.path.join(tmp, "dfm-bad-input", "cad"), exist_ok=True)
        with open(os.path.join(tmp, "dfm-bad-input", "brief.json"), "w", encoding="utf-8") as f: json.dump({"process": "CNC", "dfm": {"setup_dirs": []}}, f)
        with open(os.path.join(tmp, "dfm-bad-input", "cad", "part.step"), "w", encoding="utf-8") as f: f.write("stub")
        t0 = time.time(); rc = {}
        for b in names:  # engine faces, then dfm only when faces succeeded
            e = testkit.run("engine.py", os.path.join(tmp, b), "faces")
            rc[b] = e.returncode if e.returncode else testkit.run("dfm.py", os.path.join(tmp, b)).returncode
        rc["dfm-bad-input"] = testkit.run("dfm.py", os.path.join(tmp, "dfm-bad-input")).returncode
        print(f"benchmarks: {time.time() - t0:.0f} s")
        res["invalid dfm override exits 5"] = int(rc.get("dfm-bad-input", -1)) == 5
        for b, (code, want) in ((b, BENCH[b]) for b in names):
            try:
                with open(os.path.join(tmp, b, "dfm.json"), encoding="utf-8") as f: D = json.load(f)
            except OSError: res[b] = False; print(f"  {b}: no dfm.json (exit {rc.get(b)})"); continue
            got = {}
            for v in D["violations"]: got[v["rule"]] = got.get(v["rule"], 0) + 1
            if b == "dfm-cnc-step":
                rep = open(os.path.join(tmp, b, "report.md"), encoding="utf-8").read()
                res["dfm.json records settings (defaults used, no overrides)"] = D.get("settings", {}).get("overrides") == {} and "setup_dirs" in D["settings"]["defaults_used"]
                res["report.md has dfm block"] = "<!-- dfm:begin -->" in rep and "<!-- dfm:end -->" in rep
            if b == "dfm-cnc-thin":  # the report table shows the value at dfm.json's 3 decimals (0.098), not rounded to 2 (0.1)
                rep = open(os.path.join(tmp, b, "report.md"), encoding="utf-8").read()
                wv = [v["value"] for v in D["violations"] if v["rule"] == "min_wall"]
                res["report.md DFM table value matches dfm.json"] = bool(wv) and f"| min_wall | {wv[0]:g} |" in rep
            if b == "dfm-cnc-thinweb":
                tw = [x for x in D["advisories"] if x.startswith("Thin wall: ")]
                res["thin web under 3 mm named in an advisory"] = len(tw) == 1 and float(tw[0].split()[2]) < 3; print("  ", tw)
            ok =int(rc.get(b, -1)) == code and set(got) == set(want) and all(n is None or got[k] == n for k, n in want.items()) and D["pass"] == (code == 0)
            res[b] = ok; print(f"  {b}: exit {rc.get(b)}, {got or 'clean'}")
    finally: shutil.rmtree(tmp, ignore_errors=True)
    return res

def reuse_checks():
    """The last answer is used again only while nothing it came from has changed: every input alone, then what may change, then a damaged file and a failed run."""
    tmp = tempfile.mkdtemp(prefix="dfm-reuse-"); res = {}; looks = []; real, old_p = dfm.check_part, dfm.P
    read = lambda *a: open(os.path.join(pd, *a), "rb").read()
    def put(name, x):
        with open(os.path.join(pd, name), "wb") as f: f.write(x if isinstance(x, bytes) else json.dumps(x).encode())
    def look():  # (exit code, what it printed, how often it measured)
        looks.clear(); out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8"); argv, sys.argv = sys.argv, ["dfm.py", pd]
        try:
            with contextlib.redirect_stdout(out): dfm.main()
        except SystemExit as e: rc = e.code
        finally: sys.argv = argv
        out.flush(); return rc, out.buffer.getvalue().decode(), len(looks)
    try:
        pd = os.path.join(tmp, "part"); os.makedirs(os.path.join(pd, "cad"))
        from build123d import Box, Cylinder, export_step
        export_step(Box(30, 20, 10) - Cylinder(0.3, 20), os.path.join(pd, "cad", "part.step")); export_step(Box(30, 20, 12), os.path.join(tmp, "other.step"))
        dfm.check_part = lambda *a: (looks.append(1), real(*a))[1]
        brief = {"part": "part", "material": "PLA", "process": "FDM"}
        setup = {"material": {"name": "PLA"}, "fdm": {"build_dir": [0, 0, 1]}, "regions": {"A": {"plane": {"axis": "x", "at": -15}}}, "bcs": [{"region": "A", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "vector": [0, 0, -1]}], "mesh": {"size_mm": 3}}
        put("brief.json", brief); put("setup.json", setup); first = look(); J, R = read("dfm.json"), read("report.md")
        res["reuse: the first check measures and finds the small hole"] = first[0] == 1 and first[2] == 1
        put("report.md", b"a new report\n"); os.utime(os.path.join(pd, "dfm.json"), (1, 1))
        put("setup.json", {**setup, "loads": [{"type": "force", "vector": [0, 0, -9]}], "steps": [{"name": "s", "loads": []}], "mesh": {"size_mm": 1}}); again = look()
        res["reuse: another load, load case and mesh size give the same answer without measuring"] = again == (*first[:2], 0) and read("dfm.json") == J and read("report.md").split() == b"a new report".split() + R.split() and os.path.getmtime(os.path.join(pd, "dfm.json")) > 1
        def reruns(what, name, x):  # one input alone, then back
            was = read(name); put(name, x); n = look(); put(name, was); back = look(); res[f"reuse: {what} measures again"] = n[2] == 1 and back[2] == 1 and look()[2] == 0
        reruns("a key of the brief", "brief.json", {**brief, "objective": "x"})
        reruns("the material", "setup.json", {**setup, "material": {"name": "PETG"}})
        reruns("the print direction", "setup.json", {**setup, "fdm": {"build_dir": [1, 0, 0]}})
        reruns("a region", "setup.json", {**setup, "regions": {"A": {"plane": {"axis": "x", "at": 15}}}})
        reruns("a support", "setup.json", {**setup, "bcs": [{"region": "A", "dofs": [1]}]})
        reruns("a setup key nobody knows", "setup.json", {**setup, "later": 1})
        reruns("the shape", os.path.join("cad", "part.step"), open(os.path.join(tmp, "other.step"), "rb").read())
        f = os.path.join(tmp, "native.dll"); load, keys = dfm._load_native, []
        try:
            for lib in (None, b"one", b"two"):  # the fallback, a native library, another build of it
                if lib: open(f, "wb").write(lib)
                dfm._load_native = lambda: lib and types.SimpleNamespace(_name=f); keys.append(dfm._inputs(b"", None, b""))
        finally: dfm._load_native = load
        res["reuse: the native library, its absence and another build of it are three inputs"] = None not in keys and len(set(keys)) == 3
        look(); good = read("dfm.json"); D = json.loads(good)
        for what, x in (("cut short", good[:len(good) // 2]), ("empty", b""), ("without its key", {k: v for k, v in D.items() if k != "key"}), ("with a verdict changed by hand", {**D, "pass": True, "violations": []}), ("no object", [1])):
            put("dfm.json", x); n = look(); res[f"reuse: a dfm.json {what} is measured again"] = n[0] == 1 and n[2] == 1 and read("dfm.json") == good
        step = read("cad", "part.step"); put(os.path.join("cad", "part.step"), b"no step file"); bad = look(), look(); put(os.path.join("cad", "part.step"), step)
        res["reuse: a failed run is never an answer"] = all(b[0] == 5 for b in bad) and read("dfm.json") == good and look()[0] == 1
        # the code: a copy of just the files of dfm.CODE runs, so no other file of the app has a part in the answer
        app = os.path.join(tmp, "app"); os.makedirs(app); os.remove(os.path.join(pd, "dfm.json"))
        for f in dfm.CODE: shutil.copy(os.path.join(APP, f), app)
        go = "import runpy, sys\nsys.argv = ['dfm.py', sys.argv[1]]\ntry: runpy.run_path('dfm.py', run_name='__main__')\nexcept SystemExit as e: print('rc', e.code, 'measured', 'numpy' in sys.modules)"
        run = lambda: subprocess.run([sys.executable, "-c", go, pd], cwd=app, capture_output=True, text=True, encoding="utf-8").stdout.strip().splitlines()[-1]
        runs = [run(), run()]
        for f in dfm.CODE:
            with open(os.path.join(app, f), "a", encoding="utf-8") as h: h.write("\n" if f.endswith((".c", ".toml")) else "\n# changed\n")
            runs += [run()]
        res["reuse: a change of any code file measures again, and an answer used again loads no numpy"] = runs == ["rc 1 measured " + str(i != 1) for i in range(2 + len(dfm.CODE))]
    finally: dfm.check_part, dfm.P = real, old_p; shutil.rmtree(tmp, ignore_errors=True)
    return res

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(CASES)
    names = [b for c in chosen for b in CASES[c]]
    res = {**(limits_checks() if "limits" in chosen else {}), **(reuse_checks() if "reuse" in chosen else {}), **(bench_checks(names) if names else {})}
    for k, v in res.items(): print(f"{'PASS' if v else 'FAIL'}  {k}")
    sys.exit(0 if all(res.values()) else 1)
