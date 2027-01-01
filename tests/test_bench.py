"""FEA benchmark suite: closed-form cases (stress, deflection, buckling, modal) run through engine.py natively, each in a fresh temp
copy, then compared with the textbook answer. The new cases live here as data (CAD snippet + setup + formula); the 13 older benchmark parts in
parts/ are run too, so one table covers everything. Writes BENCH.md (table) and bench-results.json.
Usage (from the repository folder): pixi run python tests/test_bench.py [-j 2] [--resume] [--list] [name-substring ...]
--list prints every target without running anything (no solves). Exit 0 when every check passes, 1 otherwise."""
import argparse, concurrent.futures as cf, json, math, os, shutil, subprocess, sys, tempfile, time
import testkit

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEEL = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
ALU = {"name": "aluminium 6061", "E_MPa": 70000, "nu": 0.33, "yield_MPa": 240, "density_t_mm3": 2.7e-9}
OLD = ["cantilever-01", "plate-hole-01", "nafems-le10", "cantilever-modal-01", "column-buckle-01", "loop-b-3pt-bend-01", "loop-b-beam-uniform-01",
       "loop-b-cantilever-modal-01", "loop-b-clamped-plate-01", "loop-b-column-buckle-01", "loop-b-fixed-fixed-modal-01", "loop-b-lame-cylinder-01",
       "loop-b-shaft-torsion-01"]
HEAD = "from build123d import *\nMIN3 = (Align.MIN, Align.MIN, Align.MIN)\nCZ = (Align.CENTER, Align.CENTER, Align.MIN)\n"
MESH = {"size_mm": 2.5, "refine": 1.5, "curvature_pts": 0}
CASES = []  # {"name", "group", "title", "cad", "setup", "checks": [(probe, target, tol_pct, source)]}


def G(m): return m["E_MPa"] / (2 * (1 + m["nu"]))
def k_rect(nu): return 10 * (1 + nu) / (12 + 11 * nu)  # Cowper shear coefficient, rectangle
def k_circ(nu): return 6 * (1 + nu) / (7 + 6 * nu)
def k_tube(nu, m):  # Cowper, thick tube, m = Ri/Ro
    s = (1 + m * m) ** 2; return 6 * (1 + nu) * s / ((7 + 6 * nu) * s + (20 + 12 * nu) * m * m)
def pl(axis, at): return {"plane": {"axis": axis, "at": at}}
def box(**kw): return {"box": {k: list(v) for k, v in kw.items()}}
def cyl(r, axis="z", c=(0, 0, 0)): return {"cylinder": {"center": list(c), "axis": axis, "radius": r}}
def pr(region, field, comp, reduce="mean"): return {"region": region, "field": field, "comp": comp, "reduce": reduce}
def add(name, group, title, cad, setup, checks, mat=STEEL, mesh=None):
    s = {"analysis": "static", "material": mat, "mesh": mesh or MESH, "probes": {}, **setup}
    s.setdefault("convergence", {"probes": [c[0] for c in checks[:2]], "tol_pct": 2})
    s["checks"] = [{"probe": p, "target": t, "tol_pct": tol, "source": src} for p, t, tol, src in checks]
    CASES.append({"name": "bench-" + name, "group": group, "title": title, "cad": HEAD + cad, "setup": s, "checks": checks})


# ---------- beams (rectangular 20 x 10 steel unless stated; Timoshenko shear included in every deflection target) ----------
def beams():
    E, nu = STEEL["E_MPa"], STEEL["nu"]; Gm = G(STEEL); b, h = 20, 10; A = b * h; I = b * h ** 3 / 12; k = k_rect(nu); kGA = k * Gm * A
    cad = lambda L: f"part = Box({L}, {b}, {h}, align=MIN3)\n"
    # cantilever, uniform pressure on the top face
    L, p = 200, 0.05; w = p * b; x = 50
    add("beam-cantilever-udl", "beam", "Cantilever, uniform load", cad(L),
        {"regions": {"ROOT": pl("x", 0), "TIP": pl("x", L), "TOP": pl("z", h), "BAND": box(x=(x - 2.5, x + 2.5)), "MIDTOP": {"and": ["TOP", "BAND"]}},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "pressure", "region": "TOP", "p_MPa": p}],
         "probes": {"tip_uz": pr("TIP", "U", "uz"), "sig_x50": pr("MIDTOP", "S", "sxx")}},
        [("tip_uz", -(w * L ** 4 / (8 * E * I) + w * L * L / (2 * kGA)), 3, "w L^4/(8EI) + w L^2/(2 kGA), Roark 8th ed. Table 8.1 case 2a + Timoshenko shear"),
         ("sig_x50", w * (L - x) ** 2 / 2 * (h / 2) / I, 5, "M c/I, M = w (L-x)^2/2 at x = 50 (tension at the top), Roark Table 8.1 case 2a")])
    # simply supported, uniform pressure
    L, p = 200, 0.5; w = p * b
    add("beam-simple-udl", "beam", "Simply supported beam, uniform load", cad(L),
        {"regions": {"TOP": pl("z", h), "BOT": pl("z", 0), "END0": pl("x", 0), "END1": pl("x", L), "BAND": box(x=(97.5, 102.5)), "MIDBOT": {"and": ["BOT", "BAND"]},
                     "ROOT0": {"and": ["END0", "BOT"]}, "ROOT1": {"and": ["END1", "BOT"]}},
         "bcs": [{"region": "ROOT0", "dofs": [1, 2, 3]}, {"region": "ROOT1", "dofs": [3]}], "loads": [{"type": "pressure", "region": "TOP", "p_MPa": p}],
         "probes": {"mid_uz": pr("BAND", "U", "uz"), "sig_mid": pr("MIDBOT", "S", "sxx")}},
        [("mid_uz", -(5 * w * L ** 4 / (384 * E * I) + w * L * L / (8 * kGA)), 3, "5 w L^4/(384 EI) + w L^2/(8 kGA), Roark Table 8.1 case 2e + Timoshenko shear"),
         ("sig_mid", w * L * L / 8 * (h / 2) / I, 5, "w L^2 c/(8 I) tension at the bottom fibre, Roark Table 8.1 case 2e")])
    # fixed-fixed, central load on a 5 mm band
    L, P = 200, 2000
    add("beam-fixed-center", "beam", "Fixed-fixed beam, central load", cad(L),
        {"regions": {"E0": pl("x", 0), "E1": pl("x", L), "TOP": pl("z", h), "BOT": pl("z", 0), "BAND": box(x=(97.5, 102.5)), "MIDTOP": {"and": ["TOP", "BAND"]},
                     "MIDBOT": {"and": ["BOT", "BAND"]}},
         "bcs": [{"region": "E0", "dofs": [1, 2, 3]}, {"region": "E1", "dofs": [1, 2, 3]}], "loads": [{"type": "distributed", "region": "MIDTOP", "vector": [0, 0, -P]}],
         "probes": {"mid_uz": pr("BAND", "U", "uz"), "sig_mid": pr("MIDBOT", "S", "sxx")}},
        [("mid_uz", -(P * L ** 3 / (192 * E * I) + P * L / (4 * kGA)), 3, "P L^3/(192 EI) + P L/(4 kGA), Roark Table 8.1 case 1d + Timoshenko shear"),
         ("sig_mid", 3 * P * (L - 5) / (4 * b * h * h), 5, "M = P (L - c)/8 for a load spread over c = 5 mm, sigma = 6M/(b h^2) at mid-span bottom, Roark Table 8.1 case 1d")])
    # propped cantilever (fixed at 0, roller at L), uniform pressure; max deflection at 0.5785 L
    L, p = 300, 0.2; w = p * b; xm = 0.5784 * L
    add("beam-propped-udl", "beam", "Propped cantilever, uniform load", cad(L),
        {"regions": {"E0": pl("x", 0), "E1": pl("x", L), "TOP": pl("z", h), "BOT": pl("z", 0), "BAND": box(x=(xm - 2.5, xm + 2.5)), "R1": {"and": ["E1", "BOT"]}},
         "bcs": [{"region": "E0", "dofs": [1, 2, 3]}, {"region": "R1", "dofs": [3]}], "loads": [{"type": "pressure", "region": "TOP", "p_MPa": p}],
         "probes": {"max_uz": pr("BAND", "U", "uz")}, "convergence": {"probes": ["max_uz"], "tol_pct": 2}},
        [("max_uz", -0.0054167 * w * L ** 4 / (E * I), 3, "delta_max = w L^4/(184.6 EI) at 0.4215 L from the roller, Roark Table 8.1 case 2c")])
    # cantilever with an end moment (about +y: tip goes down, top fibre in tension)
    L, M = 100, 50000; x = 50
    add("beam-cantilever-moment", "beam", "Cantilever, end moment", cad(L),
        {"regions": {"ROOT": pl("x", 0), "TIP": pl("x", L), "TOP": pl("z", h), "BAND": box(x=(x - 2.5, x + 2.5)), "MIDTOP": {"and": ["TOP", "BAND"]}},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}],
         "loads": [{"type": "remote", "name": "M", "region": "TIP", "force": [0, 0, 0], "moment": [0, M, 0], "at": [L, b / 2, h / 2], "coupling": "distributing"}],
         "probes": {"tip_uz": pr("TIP", "U", "uz"), "sig_top": pr("MIDTOP", "S", "sxx")}},
        [("tip_uz", -M * L * L / (2 * E * I), 3, "M L^2/(2 EI), Roark Table 8.1 case 3a"), ("sig_top", M * (h / 2) / I, 3, "M c/I, uniform along the beam")])
    # axial bar
    L, F = 200, 20000
    add("bar-axial", "beam", "Axial bar", cad(L),
        {"regions": {"ROOT": pl("x", 0), "TIP": pl("x", L), "BAND": box(x=(97.5, 102.5))}, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}],
         "loads": [{"type": "force", "region": "TIP", "vector": [F, 0, 0]}], "probes": {"tip_ux": pr("TIP", "U", "ux"), "sig_mid": pr("BAND", "S", "sxx")}},
        [("tip_ux", F * L / (A * E), 3, "F L/(A E)"), ("sig_mid", F / A, 3, "F/A")])
    # round rod cantilever (along z, load in -x), outer-fibre stress = max over the surface band
    r, L, P = 6, 100, 100; I = math.pi * r ** 4 / 4; A = math.pi * r * r; kk = k_circ(nu)
    add("beam-rod-cantilever", "beam", "Round rod cantilever", f"part = Cylinder({r}, {L}, align=CZ)\n",
        {"mesh": {"size_mm": 2.5, "refine": 1.5, "curvature_pts": 24},
         "regions": {"ROOT": pl("z", 0), "TIP": pl("z", L), "SURF": cyl(r), "BAND": box(z=(47.5, 52.5)), "SB": {"and": ["SURF", "BAND"]}},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [-P, 0, 0]}],
         "probes": {"tip_ux": pr("TIP", "U", "ux"), "sig_z50": pr("SB", "S", "szz", "max")}},
        [("tip_ux", -(P * L ** 3 / (3 * E * I) + P * L / (kk * Gm * A)), 3, "P L^3/(3EI) + P L/(kGA), k = 6(1+nu)/(7+6nu)"),
         ("sig_z50", P * (L - 47.5) * r / I, 5, "M r/I, M = P (L - z); the max over the band 47.5 < z < 52.5 sits at its root-side edge z = 47.5")])
    # tube cantilever
    Ro, Ri, L, P = 10, 7, 150, 200; I = math.pi * (Ro ** 4 - Ri ** 4) / 4; A = math.pi * (Ro ** 2 - Ri ** 2); kk = k_tube(nu, Ri / Ro)
    add("beam-tube-cantilever", "beam", "Tube cantilever", f"part = Cylinder({Ro}, {L}, align=CZ) - Cylinder({Ri}, {L}, align=CZ)\n",
        {"regions": {"ROOT": pl("z", 0), "TIP": pl("z", L), "SURF": cyl(Ro), "BAND": box(z=(72.5, 77.5)), "SB": {"and": ["SURF", "BAND"]}},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [-P, 0, 0]}],
         "probes": {"tip_ux": pr("TIP", "U", "ux"), "sig_z75": pr("SB", "S", "szz", "max")}},
        [("tip_ux", -(P * L ** 3 / (3 * E * I) + P * L / (kk * Gm * A)), 4, "P L^3/(3EI) + P L/(kGA), Cowper k for a thick tube"),
         ("sig_z75", P * (L - 72.5) * Ro / I, 5, "M Ro/I, M = P (L - z); the max over the band 72.5 < z < 77.5 sits at its root-side edge z = 72.5")],
        mesh={"size_mm": 2.0, "refine": 1.5, "curvature_pts": 24})


# ---------- torsion ----------
def torsion():
    Gm = G(STEEL)
    for name, Ro, Ri, T in (("solid", 10, 0, 200000), ("tube", 12, 8, 200000)):
        L = 100; J = math.pi * (Ro ** 4 - Ri ** 4) / 2
        cad = f"part = Pos({L / 2}, 0, 0) * Rot(0, 90, 0) * Cylinder({Ro}, {L})" + (f" - Pos({L / 2}, 0, 0) * Rot(0, 90, 0) * Cylinder({Ri}, {L})\n" if Ri else "\n")
        add(f"shaft-{name}-torsion", "torsion", f"{name.capitalize()} shaft, torque",
            cad, {"mesh": {"size_mm": 4, "refine": 1.5, "curvature_pts": 24},
                  "regions": {"ROOT": pl("x", 0), "TIP": pl("x", L), "SURF": cyl(Ro, "x", (L / 2, 0, 0)), "TIPSURF": {"and": ["TIP", "SURF"]}},
                  "bcs": [{"region": "ROOT", "dofs": [1, 2, 3, 4, 5, 6], "coupling": "distributing"}],
                  "loads": [{"type": "remote", "name": "torque", "region": "TIP", "force": [0, 0, 0], "moment": [T, 0, 0], "coupling": "distributing"}],
                  "probes": {"tau": pr("SURF", "S", "szx", "max"), "tip_rim_u": pr("TIPSURF", "U", "umag")}},
            [("tau", T * Ro / J, 5, "tau = T r/J, Roark Table 10.1"), ("tip_rim_u", T * L / (Gm * J) * Ro, 4, "twist T L/(G J) times the outer radius = rim displacement at the tip")])


# ---------- stress concentration (plate with a hole, uniform tension, quarter model) ----------
def holes():
    w, t, Lh, sg = 80, 5, 160, 100.0  # width 80, half length 60, gross stress 100 MPa
    for dw in (0.1, 0.2, 0.3, 0.4):
        d = dw * w; r = d / 2; Kt = 3.00 - 3.13 * dw + 3.66 * dw ** 2 - 1.53 * dw ** 3; F = sg * (w / 2) * t
        add(f"hole-dw{int(dw * 100):02d}", "stress concentration", f"Plate with a central hole, d/w = {dw}",
            f"part = Box({Lh}, {w / 2}, {t}, align=MIN3) - Cylinder({r}, {t}, align=CZ)\n",
            {"mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 24},
             "regions": {"XSYM": pl("x", 0), "YSYM": pl("y", 0), "END": pl("x", Lh), "HOLE": cyl(r), "HE": {"and": ["HOLE", box(x=(0, 0.3))]}, "CORNER": {"point": [Lh, w / 2, 0]}},
             "bcs": [{"region": "XSYM", "dofs": [1]}, {"region": "YSYM", "dofs": [2]}, {"region": "CORNER", "dofs": [3]}],
             "loads": [{"type": "distributed", "region": "END", "vector": [F, 0, 0]}], "probes": {"sig_hole": pr("HE", "S", "sxx")},
             "convergence": {"probes": ["sig_hole"], "tol_pct": 3}},
            [("sig_hole", Kt * sg / (1 - dw), 3, f"Kt(net) = 3.00 - 3.13 d/w + 3.66 (d/w)^2 - 1.53 (d/w)^3 = {Kt:.3f} on sigma_net = sigma_gross/(1 - d/w) (Howland/Heywood, Roark Table 17.1 case 4)")])
    # elliptical hole, semi-axis 10 across the load (y) and 20 along it (x): Inglis Kt = 1 + 2 a/b = 2
    ay, bx, t, S = 10, 20, 4, 100.0; Hh = 200
    add("hole-ellipse", "stress concentration", "Elliptical hole, a/b = 0.5", f"part = Box({Hh}, {Hh}, {t}, align=MIN3) - extrude(Ellipse({bx}, {ay}), amount={t})\n",
        {"mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 24},
         "regions": {"XSYM": pl("x", 0), "YSYM": pl("y", 0), "END": pl("x", Hh), "TIPN": box(x=(0, 0.3), y=(ay - 1.0, ay + 1.0)), "CORNER": {"point": [Hh, Hh, 0]}},
         "bcs": [{"region": "XSYM", "dofs": [1]}, {"region": "YSYM", "dofs": [2]}, {"region": "CORNER", "dofs": [3]}],
         "loads": [{"type": "distributed", "region": "END", "vector": [S * Hh * t, 0, 0]}], "probes": {"sig_tip": pr("TIPN", "S", "sxx", "max")},
         "convergence": {"probes": ["sig_tip"], "tol_pct": 3}},
        [("sig_tip", (1 + 2 * ay / bx) * S, 4, "Inglis: sigma_max = sigma (1 + 2a/b) = 2 sigma, a = semi-axis across the load; plate 400 mm wide, 2a/W = 0.05, finite-width effect about +1%")])


# ---------- thick-wall cylinders, plane strain (ends held in z) ----------
def cylinders():
    E, nu = STEEL["E_MPa"], STEEL["nu"]; a = 20
    def make(name, b, internal, size):
        p = 100.0; t = 10; c = (1 + nu) / E
        if internal:
            hb = p * (b * b + a * a) / (b * b - a * a); ho = 2 * p * a * a / (b * b - a * a); ur = c * p * a * a / (b * b - a * a) * ((1 - 2 * nu) * a + b * b / a)
            load = {"type": "pressure", "region": "BORE", "p_MPa": p}; src = "Lame, internal pressure: sigma_t(a) = p (b^2+a^2)/(b^2-a^2); sigma_t(b) = 2 p a^2/(b^2-a^2); u_r(a) plane strain, Roark Table 13.5 case 1"
            probes = {"hoop_bore": pr("BOREY0", "S", "syy"), "hoop_out": pr("OUTY0", "S", "syy"), "ur_bore": pr("BOREY0", "U", "ux")}
            chk = [("hoop_bore", hb, 5, src), ("hoop_out", ho, 5, src), ("ur_bore", ur, 5, src)]
        else:
            hb = -2 * p * b * b / (b * b - a * a); ho = -p * (b * b + a * a) / (b * b - a * a); ur = -c * p * b * b / (b * b - a * a) * ((1 - 2 * nu) * b + a * a / b)
            load = {"type": "pressure", "region": "OUT", "p_MPa": p}; src = "Lame, external pressure: sigma_t(a) = -2 p b^2/(b^2-a^2); sigma_t(b) = -p (b^2+a^2)/(b^2-a^2); u_r(b) plane strain, Roark Table 13.5 case 2"
            probes = {"hoop_bore": pr("BOREY0", "S", "syy"), "hoop_out": pr("OUTY0", "S", "syy"), "ur_out": pr("OUTY0", "U", "ux")}
            chk = [("hoop_bore", hb, 5, src), ("hoop_out", ho, 5, src), ("ur_out", ur, 5, src)]
        add(name, "cylinder", f"Thick cylinder b/a = {b / a:g}, {'internal' if internal else 'external'} pressure",
            f"part = (Pos(0, 0, {t / 2}) * (Cylinder({b}, {t}) - Cylinder({a}, {t}))) & (Pos({b / 2}, {b / 2}, {t / 2}) * Box({b}, {b}, {t}))\n",
            {"mesh": {"size_mm": size, "refine": 1.5, "curvature_pts": 24},
             "regions": {"XSYM": pl("x", 0), "YSYM": pl("y", 0), "Z0": pl("z", 0), "Z1": pl("z", t), "BORE": cyl(a, "z", (0, 0, t / 2)), "OUT": cyl(b, "z", (0, 0, t / 2)),
                         "BOREY0": {"and": ["BORE", "YSYM"]}, "OUTY0": {"and": ["OUT", "YSYM"]}},
             "bcs": [{"region": "XSYM", "dofs": [1]}, {"region": "YSYM", "dofs": [2]}, {"region": "Z0", "dofs": [3]}, {"region": "Z1", "dofs": [3]}],
             "loads": [load], "probes": probes, "convergence": {"probes": [chk[0][0]], "tol_pct": 2}}, chk)
    make("cylinder-lame-b30", 30, True, 2.5); make("cylinder-lame-b60", 60, True, 4); make("cylinder-lame-ext-b40", 40, False, 3)


# ---------- plates ----------
def plates():
    E, nu = STEEL["E_MPa"], STEEL["nu"]; Gm = G(STEEL); D = lambda t: E * t ** 3 / (12 * (1 - nu * nu))
    a, t, q = 50, 5, 2.0  # circular, simply supported rim
    w0 = (5 + nu) / (1 + nu) * q * a ** 4 / (64 * D(t)) + q * a * a / (4 * (5 / 6) * Gm * t)
    add("plate-circular-simple", "plate", "Circular plate, simply supported, uniform pressure", f"part = (Pos(0, 0, {t / 2}) * Cylinder({a}, {t})) & (Pos({a / 2}, {a / 2}, {t / 2}) * Box({a}, {a}, {t}))\n",
        {"mesh": {"size_mm": 2.0, "refine": 1.5, "curvature_pts": 0},
         "regions": {"XSYM": pl("x", 0), "YSYM": pl("y", 0), "TOP": pl("z", t), "BOT": pl("z", 0), "RIM": cyl(a), "CB": box(x=(0, 2), y=(0, 2)), "CBOT": {"and": ["BOT", "CB"]}},
         "bcs": [{"region": "XSYM", "dofs": [1]}, {"region": "YSYM", "dofs": [2]}, {"region": "RIM", "dofs": [3]}], "loads": [{"type": "pressure", "region": "TOP", "p_MPa": q}],
         "probes": {"center_uz": pr("CB", "U", "uz"), "sig_center": pr("CBOT", "S", "sxx")}},
        [("center_uz", -w0, 4, "w0 = (5+nu)/(1+nu) q a^4/(64D) + q a^2/(4 k G h), Roark Table 11.2 case 10a + shear (k = 5/6)"),
         ("sig_center", 3 * (3 + nu) * q * a * a / (8 * t * t), 5, "sigma = 3 (3+nu) q a^2/(8 h^2), Roark Table 11.2 case 10a")])
    # rectangular, quarter model, short side b = 100, t = 2; Roark Table 11.4 coefficients: w = alpha q b^4/(E t^3), sigma = beta q b^2/t^2
    b, t = 100, 2; E3 = E * t ** 3
    for tag, ar, alpha, beta in (("ss-a1", 1.0, 0.0444, 0.2874), ("ss-a14", 1.4, 0.0770, 0.4530), ("ss-a2", 2.0, 0.1110, 0.6102)):
        q = 0.4; aa = ar * b
        add(f"plate-rect-{tag}", "plate", f"Rectangular plate a/b = {ar:g}, simply supported, uniform pressure",
            f"part = Box({aa / 2}, {b / 2}, {t}, align=MIN3)\n",
            {"mesh": {"size_mm": 1.2, "refine": 1.5, "curvature_pts": 0},
             "regions": {"XSYM": pl("x", 0), "YSYM": pl("y", 0), "XEND": pl("x", aa / 2), "YEND": pl("y", b / 2), "TOP": pl("z", t), "BOT": pl("z", 0), "CB": box(x=(0, 2), y=(0, 2)), "CBOT": {"and": ["BOT", "CB"]}},
             "bcs": [{"region": "XSYM", "dofs": [1]}, {"region": "YSYM", "dofs": [2]}, {"region": "XEND", "dofs": [3]}, {"region": "YEND", "dofs": [3]}],
             "loads": [{"type": "pressure", "region": "TOP", "p_MPa": q}], "probes": {"center_uz": pr("CB", "U", "uz"), "sig_center": pr("CBOT", "S", "syy")}},
            [("center_uz", -alpha * q * b ** 4 / E3, 4, f"w = alpha q b^4/(E t^3), alpha = {alpha}, Roark Table 11.4 case 1 (nu = 0.3)"),
             ("sig_center", beta * q * b * b / (t * t), 3, f"sigma = beta q b^2/t^2 across the short span, beta = {beta}, Roark Table 11.4 case 1. FEA models a hard simple support on the whole edge face; the 3D answer exceeds Kirchhoff by about 0.7% per mm of thickness at b = 100, so t = 2 mm")])
    for tag, ar, coef in (("clamped-a1", 1.0, 0.00126), ("clamped-a2", 2.0, 0.00254)):  # Timoshenko: w = coef q b^4 / D
        q = 0.4; aa = ar * b; w = coef * q * b ** 4 / D(t)
        add(f"plate-rect-{tag}", "plate", f"Rectangular plate a/b = {ar:g}, clamped edges, uniform pressure", f"part = Box({aa / 2}, {b / 2}, {t}, align=MIN3)\n",
            {"mesh": {"size_mm": 1.2, "refine": 1.5, "curvature_pts": 0},
             "regions": {"XSYM": pl("x", 0), "YSYM": pl("y", 0), "XEND": pl("x", aa / 2), "YEND": pl("y", b / 2), "TOP": pl("z", t), "CB": box(x=(0, 2), y=(0, 2))},
             "bcs": [{"region": "XSYM", "dofs": [1]}, {"region": "YSYM", "dofs": [2]}, {"region": "XEND", "dofs": [1, 2, 3]}, {"region": "YEND", "dofs": [1, 2, 3]}],
             "loads": [{"type": "pressure", "region": "TOP", "p_MPa": q}], "probes": {"center_uz": pr("CB", "U", "uz")}, "convergence": {"probes": ["center_uz"], "tol_pct": 2}},
            [("center_uz", -w, 3, f"w = {coef} q b^4/D, Timoshenko & Woinowsky-Krieger Table 35 (clamped, a/b = {ar:g}); thin-plate theory, corner-support effect grows with thickness (about 0.4% per mm here)")])


# ---------- thin ring squeezed across a diameter (quarter model) ----------
def ring():
    E = STEEL["E_MPa"]; R, h, w, P = 50, 5, 10, 500; Ro, Ri = R + h / 2, R - h / 2; I = w * h ** 3 / 12
    add("ring-diametral", "ring", "Thin ring, diametral compression",
        f"part = (Cylinder({Ro}, {w}, align=CZ) - Cylinder({Ri}, {w}, align=CZ)) & Box({Ro}, {Ro}, {w}, align=MIN3)\n",
        {"mesh": {"size_mm": 2.0, "refine": 1.5, "curvature_pts": 24},
         "regions": {"XPL": pl("x", 0), "YPL": pl("y", 0), "OUTER": cyl(Ro), "PATCH": {"and": ["OUTER", box(x=(0, 3))]}, "ANCH": {"point": [0, Ri, 0]}},
         "bcs": [{"region": "XPL", "dofs": [1]}, {"region": "YPL", "dofs": [2]}, {"region": "ANCH", "dofs": [3]}],
         "loads": [{"type": "distributed", "region": "PATCH", "vector": [0, -P / 2, 0]}], "probes": {"top_uy": pr("XPL", "U", "uy")},
         "convergence": {"probes": ["top_uy"], "tol_pct": 3}},
        [("top_uy", -0.1488 * P * R ** 3 / (E * I) / 2, 5, "vertical diameter closes by 0.1488 P R^3/(EI) (half at the top), Roark Table 9.2 case 1; thin-ring theory (h/R = 0.1), axial/shear terms about 1-2%")])


# ---------- modal ----------
def beam_freqs(m, A, L, I, lams, kappa):  # Euler-Bernoulli, times the first-order Timoshenko (shear + rotary inertia) factor 1 - (rg k)^2 (1 + E/(kappa G))/2, k = lam/L
    E, rho = m["E_MPa"], m["density_t_mm3"]; rg2 = I / A
    return [lam ** 2 / (2 * math.pi) * math.sqrt(E * I / (rho * A * L ** 4)) * (1 - 0.5 * rg2 * (lam / L) ** 2 * (1 + E / (kappa * G(m)))) for lam in lams]
def modal():
    S = STEEL; E, rho = S["E_MPa"], S["density_t_mm3"]
    # slender cantilever: weak and strong axis bending, 5 modes (torsion sits at about 1450 Hz, above mode 5)
    L, b, h = 400, 20, 10; A = b * h; lam = [1.8751, 4.6941, 7.8548]
    ms = sorted([(f, f"weak-axis bending {i + 1}") for i, f in enumerate(beam_freqs(S, A, L, b * h ** 3 / 12, lam, k_rect(S["nu"])))] +
                [(f, f"strong-axis bending {i + 1}") for i, f in enumerate(beam_freqs(S, A, L, h * b ** 3 / 12, lam, k_rect(S["nu"])))])[:5]
    add("modal-cantilever-slender", "modal", "Slender cantilever, 5 bending modes", f"part = Box({L}, {b}, {h}, align=MIN3)\n",
        {"analysis": "modal", "modes": 5, "mesh": {"size_mm": 4, "refine": 1.5, "curvature_pts": 0}, "regions": {"ROOT": pl("x", 0)}, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}],
         "convergence": {"probes": ["f1", "f5"], "tol_pct": 2}},
        [(f"f{i + 1}", f, 3, f"Euler-Bernoulli cantilever, {lab}, (lambda^2/2pi) sqrt(EI/(rho A L^4)), Roark Table 16.1 case 1, with the first-order Timoshenko correction") for i, (f, lab) in enumerate(ms)])
    # aluminium tube cantilever: bending modes come in degenerate pairs
    Ro, Ri, L = 10, 7, 300; I = math.pi * (Ro ** 4 - Ri ** 4) / 4; A = math.pi * (Ro ** 2 - Ri ** 2); f = beam_freqs(ALU, A, L, I, [1.8751, 4.6941], k_tube(ALU["nu"], Ri / Ro))
    add("modal-tube-aluminium", "modal", "Aluminium tube cantilever, 4 bending modes", f"part = Cylinder({Ro}, {L}, align=CZ) - Cylinder({Ri}, {L}, align=CZ)\n",
        {"analysis": "modal", "modes": 4, "mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 24}, "regions": {"ROOT": pl("z", 0)}, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}],
         "convergence": {"probes": ["f1", "f3"], "tol_pct": 2}},
        [("f1", f[0], 3, "Euler-Bernoulli cantilever mode 1 (pair), Roark Table 16.1 case 1, Timoshenko-corrected"), ("f2", f[0], 3, "mode 1, second of the degenerate pair"),
         ("f3", f[1], 3, "mode 2 (pair), Timoshenko-corrected"), ("f4", f[1], 3, "mode 2, second of the pair")], mat=ALU)
    # fixed-fixed
    L, b, h = 300, 20, 10; A = b * h; lam = [4.7300, 7.8532, 10.9956]
    ms = sorted([(f, f"weak-axis bending {i + 1}") for i, f in enumerate(beam_freqs(S, A, L, b * h ** 3 / 12, lam, k_rect(S["nu"])))] +
                [(f, f"strong-axis bending {i + 1}") for i, f in enumerate(beam_freqs(S, A, L, h * b ** 3 / 12, lam, k_rect(S["nu"])))])[:4]
    add("modal-fixed-fixed", "modal", "Fixed-fixed beam, 4 bending modes", f"part = Box({L}, {b}, {h}, align=MIN3)\n",
        {"analysis": "modal", "modes": 4, "mesh": {"size_mm": 3.5, "refine": 1.5, "curvature_pts": 0}, "regions": {"E0": pl("x", 0), "E1": pl("x", L)},
         "bcs": [{"region": "E0", "dofs": [1, 2, 3]}, {"region": "E1", "dofs": [1, 2, 3]}], "convergence": {"probes": ["f1", "f4"], "tol_pct": 2}},
        [(f"f{i + 1}", f, 3, f"Euler-Bernoulli fixed-fixed, {lab}, Roark Table 16.1 case 3, with the first-order Timoshenko correction") for i, (f, lab) in enumerate(ms)])
    # clamped circular plate, quarter model: only modes symmetric about both planes appear: (0,1), (2,1), (0,2)
    a, t = 50, 4; D = E * t ** 3 / (12 * (1 - S["nu"] ** 2)); base = math.sqrt(D / (rho * t)) / (2 * math.pi * a * a); mind = lambda l2: 1 / math.sqrt(1 + l2 / a ** 2 * t * t / 12 * (1 + 2 / (5 / 6 * (1 - S["nu"]))))  # first-order Mindlin factor
    add("modal-circular-plate", "modal", "Clamped circular plate, quarter model, 3 symmetric modes", f"part = (Pos(0, 0, {t / 2}) * Cylinder({a}, {t})) & (Pos({a / 2}, {a / 2}, {t / 2}) * Box({a}, {a}, {t}))\n",
        {"analysis": "modal", "modes": 3, "mesh": {"size_mm": 2.5, "refine": 1.5, "curvature_pts": 0}, "regions": {"XSYM": pl("x", 0), "YSYM": pl("y", 0), "RIM": cyl(a)},
         "bcs": [{"region": "XSYM", "dofs": [1]}, {"region": "YSYM", "dofs": [2]}, {"region": "RIM", "dofs": [1, 2, 3]}], "convergence": {"probes": ["f1", "f2"], "tol_pct": 2}},
        [("f1", 10.216 * base * mind(10.216), 4, "f = (lambda^2/2pi a^2) sqrt(D/(rho h)), lambda^2 = 10.216 (0 nodal diameters), Leissa, times a first-order Mindlin shear + rotary-inertia factor"),
         ("f2", 34.877 * base * mind(34.877), 4, "lambda^2 = 34.877 (2 nodal diameters), Leissa, Mindlin-corrected"), ("f3", 39.771 * base * mind(39.771), 4, "lambda^2 = 39.771 (0 diameters, 2nd radial mode), Leissa, Mindlin-corrected")])


# ---------- buckling ----------
def buckling():
    S = STEEL; nu = S["nu"]; Gm = G(S)
    eng = lambda Pe, kGA: Pe / (1 + Pe / kGA)  # Engesser shear correction
    # fixed-free round rod
    r, L, P = 6, 250, 1000; I = math.pi * r ** 4 / 4; A = math.pi * r * r; Pe = math.pi ** 2 * S["E_MPa"] * I / (4 * L * L); bf = eng(Pe, k_circ(nu) * Gm * A) / P
    add("buckle-rod-fixed-free", "buckling", "Round rod, fixed-free", f"part = Cylinder({r}, {L}, align=CZ)\n",
        {"analysis": "buckle", "buckle": 2, "mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 24}, "regions": {"ROOT": pl("z", 0), "TIP": pl("z", L)},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -P]}], "convergence": {"probes": ["bf1"], "tol_pct": 2}},
        [("bf1", bf, 3, "Euler pi^2 EI/(4L^2) with Engesser shear correction, over 1000 N, Roark Table 15.1 case 1a"), ("bf2", bf, 3, "second of the degenerate pair (round section)")])
    # fixed-free tube
    Ro, Ri, L, P = 10, 7, 200, 10000; I = math.pi * (Ro ** 4 - Ri ** 4) / 4; A = math.pi * (Ro ** 2 - Ri ** 2); Pe = math.pi ** 2 * S["E_MPa"] * I / (4 * L * L)
    bf = eng(Pe, k_tube(nu, Ri / Ro) * Gm * A) / P
    add("buckle-tube-fixed-free", "buckling", "Tube, fixed-free", f"part = Cylinder({Ro}, {L}, align=CZ) - Cylinder({Ri}, {L}, align=CZ)\n",
        {"analysis": "buckle", "buckle": 2, "mesh": {"size_mm": 2.5, "refine": 1.5, "curvature_pts": 24}, "regions": {"ROOT": pl("z", 0), "TIP": pl("z", L)},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -P]}], "convergence": {"probes": ["bf1"], "tol_pct": 2}},
        [("bf1", bf, 3, "Euler pi^2 EI/(4L^2) with Engesser shear correction (thick-tube Cowper k) over 10 kN"), ("bf2", bf, 3, "second of the degenerate pair")])
    # fixed-free aluminium rectangle
    b, h, L, P = 20, 10, 200, 1000; I = b * h ** 3 / 12; A = b * h; Pe = math.pi ** 2 * ALU["E_MPa"] * I / (4 * L * L); bf = eng(Pe, k_rect(ALU["nu"]) * G(ALU) * A) / P
    add("buckle-rect-aluminium", "buckling", "Aluminium bar, fixed-free", f"part = Box({L}, {b}, {h}, align=MIN3)\n",
        {"analysis": "buckle", "buckle": 2, "mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 0}, "regions": {"ROOT": pl("x", 0), "TIP": pl("x", L)},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": "TIP", "vector": [-P, 0, 0]}], "convergence": {"probes": ["bf1"], "tol_pct": 2}},
        [("bf1", bf, 3, "Euler pi^2 E I_weak/(4L^2) with Engesser shear correction, over 1000 N")], mat=ALU)
    # fixed-pinned rectangle: top face held laterally (uy, uz) and loaded by pressure so it can still rotate
    b, h, L, p = 20, 10, 300, 5.0; I = b * h ** 3 / 12; A = b * h; Pe = 20.19 * S["E_MPa"] * I / (L * L); bf = eng(Pe, k_rect(nu) * Gm * A) / (p * A)
    add("buckle-rect-fixed-pinned", "buckling", "Bar, fixed-pinned", f"part = Box({L}, {b}, {h}, align=MIN3)\n",
        {"analysis": "buckle", "buckle": 2, "mesh": {"size_mm": 3, "refine": 1.5, "curvature_pts": 0}, "regions": {"ROOT": pl("x", 0), "TOP": pl("x", L)},
         "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}, {"region": "TOP", "dofs": [2, 3]}], "loads": [{"type": "pressure", "region": "TOP", "p_MPa": p}],
         "convergence": {"probes": ["bf1"], "tol_pct": 2}},
        [("bf1", bf, 3, "Pcr = 20.19 EI/L^2 (K = 0.699) with Engesser shear correction, over 1000 N, Roark Table 15.1 case 1c")])
    # simply supported plate under uniaxial compression, quarter model; k = (m b/a + a/(m b))^2 with m = 1
    E = S["E_MPa"]; t, b = 2, 100
    for tag, ar in (("a1", 1.0), ("a15", 1.5)):
        a = ar * b; k = (b / a + a / b) ** 2; sc = k * math.pi ** 2 * E / (12 * (1 - nu * nu)) * (t / b) ** 2; bf = sc / (1 + sc * b * b / (a * a + b * b) / (5 / 6 * Gm))
        add(f"buckle-plate-{tag}", "buckling", f"Simply supported plate a/b = {ar:g}, uniaxial compression", f"part = Box({a / 2}, {b / 2}, {t}, align=MIN3)\n",
            {"analysis": "buckle", "buckle": 2, "mesh": {"size_mm": 1.2, "refine": 1.5, "curvature_pts": 0},
             "regions": {"XSYM": pl("x", 0), "YSYM": pl("y", 0), "XEND": pl("x", a / 2), "YEND": pl("y", b / 2)},
             "bcs": [{"region": "XSYM", "dofs": [1]}, {"region": "YSYM", "dofs": [2]}, {"region": "XEND", "dofs": [3]}, {"region": "YEND", "dofs": [3]}],
             "loads": [{"type": "pressure", "region": "XEND", "p_MPa": 1.0}], "convergence": {"probes": ["bf1"], "tol_pct": 2}},
            [("bf1", bf, 4, f"sigma_cr = k pi^2 E/(12 (1-nu^2)) (t/b)^2, k = {k:.3f}, with the Mindlin shear correction 1/(1 + sigma_cr b^2/((a^2+b^2) 5/6 G)); the 3D hard-support model sits about 1.1% per mm of thickness below it; over 1 MPa, Roark Table 15.1 case 5a")])


# ---------- NAFEMS plane-stress cases as half-thickness solids (mid-plane z = 0 held in z: exact for in-plane load, removes bending modes) ----------
def nafems():
    # LE1 elliptic membrane, quarter model, t = 100 mm (modelled 0..50 mm), 10 MPa outward on the outer ellipse
    le1 = {"name": "steel (NAFEMS LE1)", "E_MPa": 210000, "nu": 0.3}
    add("nafems-le1", "nafems", "NAFEMS LE1 elliptic membrane",
        "part = extrude((Ellipse(3250, 2750) - Ellipse(2000, 1000)) & Rectangle(4000, 4000, align=(Align.MIN, Align.MIN)), 50)\n",
        {"regions": {"XS": pl("x", 0), "YS": pl("y", 0), "Z0": pl("z", 0), "OUTER": {"ellipse": {"center": [0, 0], "axis": "z", "a": 3250, "b": 2750}},
                     "INNER": {"ellipse": {"center": [0, 0], "axis": "z", "a": 2000, "b": 1000}}, "D": {"and": ["INNER", "YS"]}},
         "bcs": [{"region": "XS", "dofs": [1]}, {"region": "YS", "dofs": [2]}, {"region": "Z0", "dofs": [3]}],
         "loads": [{"type": "pressure", "region": "OUTER", "p_MPa": -10.0}], "probes": {"syy_D": pr("D", "S", "syy")}},
        [("syy_D", 92.7, 3, "NAFEMS LE1 target sigma_yy = 92.7 MPa at D (2000, 0), plane stress; FEA = mean over the thickness at D (NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3, 1990)")],
        mat=le1, mesh={"size_mm": 60, "refine": 1.5, "curvature_pts": 0})
    # FV32 cantilevered tapered membrane: 10 m long, 5 m deep at the root, 1 m at the tip, t = 50 mm (modelled 0..25 mm), root edge u = v = 0
    fv32 = {"name": "steel (NAFEMS FV32)", "E_MPa": 200000, "nu": 0.3, "density_t_mm3": 8e-9}
    ref = [44.623, 130.03, 162.70, 246.05, 379.90, 391.44]
    add("nafems-fv32", "nafems", "NAFEMS FV32 tapered membrane, 6 in-plane modes",
        "part = extrude(Polygon((0, -2500), (10000, -500), (10000, 500), (0, 2500), align=None), 25)\n",
        {"analysis": "modal", "modes": 6, "regions": {"ROOT": pl("x", 0), "Z0": pl("z", 0)},
         "bcs": [{"region": "ROOT", "dofs": [1, 2]}, {"region": "Z0", "dofs": [3]}], "convergence": {"probes": ["f1", "f6"], "tol_pct": 2}},
        [(f"f{i + 1}", f, 3, f"NAFEMS FV32 mode {i + 1} reference {f} Hz, plane stress (NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3, 1990)") for i, f in enumerate(ref)],
        mat=fv32, mesh={"size_mm": 120, "refine": 1.5, "curvature_pts": 0})


for f in (beams, torsion, holes, cylinders, plates, ring, modal, buckling, nafems): f()


NOTES = {"nafems": "NAFEMS LE1 and FV32 are plane-stress problems; the engine is 3D solid only, so each is a solid of half the specified thickness with the mid-plane z = 0 held in z. "
                    "By symmetry that is exact for in-plane loading, leaves the faces free to thin (plane stress, not plane strain) and removes the out-of-plane bending and twisting modes, "
                    "so FV32 modes 1-6 are the in-plane ones. LE1 syy_D is the mean over the thickness of the nodes on the inner ellipse at y = 0. Geometry, material, supports and targets "
                    "checked against the NAFEMS problem statements as reproduced in the Abaqus Benchmarks Guide (4.2.1 LE1, 4.4.7 FV32 and its input file) and the Seamplex/COMSOL LE1 write-ups."}


# ---------- running ----------
def stage(tmp, src, part):
    if os.path.isdir(os.path.join(src, "inputs")): shutil.copytree(os.path.join(src, "inputs"), os.path.join(tmp, part, "inputs"))
    for f in ("brief.json", "setup.json", os.path.join("cad", "part.py")):
        if os.path.exists(os.path.join(src, f)):
            os.makedirs(os.path.dirname(os.path.join(tmp, part, f)), exist_ok=True); shutil.copy(os.path.join(src, f), os.path.join(tmp, part, f))

def read_results(d, name, group, title, t0, r):
    out = {"name": name, "group": group, "title": title, "exit": r.returncode, "seconds": round(time.time() - t0), "checks": [], "converged": None, "nodes": None}
    p = os.path.join(d, name, "results.json")
    if os.path.exists(p):
        rj = json.load(open(p)); out["converged"] = rj.get("converged"); out["nodes"] = (rj.get("levels", {}).get("fine") or {}).get("nodes")
        out["checks"] = [{k: c.get(k) for k in ("probe", "fea", "target", "err_pct", "tol_pct", "pass", "source")} for c in rj.get("checks", [])]
    if not out["checks"]: out["error"] = ((r.stdout or "")[-600:] + (r.stderr or "")[-400:]).strip()
    return out

def run_case(c):
    tmp = tempfile.mkdtemp(prefix="bench-"); t0 = time.time()
    try:
        if "cad" in c:
            d = os.path.join(tmp, c["name"]); os.makedirs(os.path.join(d, "cad"))
            open(os.path.join(d, "cad", "part.py"), "w").write(c["cad"]); json.dump(c["setup"], open(os.path.join(d, "setup.json"), "w"), indent=1)
            json.dump({"part": c["name"], "title": c["title"], "objective": "benchmark"}, open(os.path.join(d, "brief.json"), "w"))
        else: stage(tmp, os.path.join(APP, "parts", c["name"]), c["name"])
        return read_results(tmp, c["name"], c["group"], c["title"], t0, testkit.run("engine.py", os.path.join(tmp, c["name"]), timeout=3600))
    except Exception as e:
        return {"name": c["name"], "group": c["group"], "title": c["title"], "exit": -1, "seconds": round(time.time() - t0), "checks": [], "error": repr(e)}
    finally: shutil.rmtree(tmp, ignore_errors=True)

def old_cases():
    out = []
    for n in OLD:
        s = json.load(open(os.path.join(APP, "parts", n, "setup.json"))); b = json.load(open(os.path.join(APP, "parts", n, "brief.json")))
        out.append({"name": n, "group": {"static": "classic static", "modal": "classic modal", "buckle": "classic buckling"}[s.get("analysis", "static")], "title": b.get("title", n),
                    "checks": [(c["probe"], c["target"], c["tol_pct"], c.get("source", "")) for c in s["checks"]]})
    return out

TEXTBOOK = [ "## Textbook cases of 1.0", "", "`tests/reference/` holds 107 more cases, each with its source, for the analyses added for 1.0. They are not part of `pixi run bench`: run them with `pixi run python tests/run_reference.py`. The numbers below are the largest difference from the known answer in each group, from one run of all cases on CalculiX on 2026-12-25; every value is in `docs/textbook-cases.md`. Fatigue and topology optimization have no textbook case.", "", "| Analysis | Cases | Largest difference |", "|---|---|---|", "| Static: loads and supports | 17 | 0.85 % |", "| Contact (flat blocks, Hertz) | 3 | 1.57 % |", "| Friction | 3 | 0.51 % |", "| Preloaded bolts | 3 | 0.16 % |", "| Natural frequencies | 6 | 1.31 % |", "| Frequencies of a preloaded part | 4 | 0.54 % |", "| Buckling | 5 | 1.44 % |", "| Harmonic response | 4 | 0.48 % |", "| Random vibration | 3 | 0.35 % |", "| Shock spectrum | 4 | 0.47 % |", "| Heat, steady and over time | 8 | 0.46 % |", "| Thermal stress | 4 | 0.23 % |", "| Properties that change with temperature | 4 | 0.89 % |", "| Plasticity | 4 | 6.82 % |", "| Reversing loads with plasticity | 3 | 2.88 % |", "| Large deflection | 4 | 0.73 % |", "| Rubber | 12 | 0.01 % |", "| Orthotropic material | 6 | 0.54 % |", "| Motion over time | 4 | 0.77 % |", "| Thin shells | 3 | 0.84 % |", "| Tube frames | 3 | 0.41 % |", "" ]

def write_report(results):
    rows = [(r, c) for r in results for c in (r["checks"] or [None])]; n_ok = sum(1 for r, c in rows if c and c["pass"]); n_chk = sum(1 for r, c in rows if c)
    errs = sorted(abs(c["err_pct"]) for r, c in rows if c and c["err_pct"] is not None)
    L = ["# FEA benchmark table", "", f"Generated by `pixi run bench` on {time.strftime('%Y-%m-%d')}. Solver: CalculiX 2.24; coarse + fine C3D10 mesh, results from the fine level. "
         "Another build of CalculiX (with SPOOLES or with PARDISO) may differ in the last digits. Run `pixi run bench` to regenerate this table; it takes about an hour. "
         "These cases show agreement with textbook values, not a certification. The `loop-b-` prefix on case names marks the second set of closed-form cases; the names match the folders in `parts/`.", "",
         f"**{len({r['name'] for r in results})} cases, {n_chk} checks, {n_ok} within tolerance.** Median |error| {errs[len(errs) // 2]:.2f}%, 90th percentile {errs[int(len(errs) * 0.9)]:.2f}%, worst {errs[-1]:.2f}%." if errs else "No results.", ""]
    L += TEXTBOOK
    for g in dict.fromkeys(r["group"] for r in results):
        L += [f"## {g}", ""] + ([NOTES[g], ""] if g in NOTES else []) + ["| Case | Check | FEA | Target | Error % | Tol % | Mesh conv. | Result | Source |", "|---|---|---|---|---|---|---|---|---|"]
        for r in [r for r in results if r["group"] == g]:
            if not r["checks"]: L.append(f"| `{r['name']}` | (no results, exit {r['exit']}) | | | | | | ERROR | {r.get('error', '')[-120:].replace('|', '/').replace(chr(10), ' ')} |"); continue
            for c in r["checks"]:
                L.append(f"| `{r['name']}` | {c['probe']} | {c['fea']:.5g} | {c['target']:.5g} | {c['err_pct']:+.2f} | {c['tol_pct']} | {'yes' if r['converged'] else 'no'} | {'PASS' if c['pass'] else 'FAIL'} | {c['source'].replace('|', '/')} |")
        L.append("")
    open(os.path.join(APP, "BENCH.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L))
    return n_ok, n_chk

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("filters", nargs="*"); ap.add_argument("-j", type=int, default=2); ap.add_argument("--resume", action="store_true"); ap.add_argument("--list", action="store_true")
    a = ap.parse_args(); cases = CASES + old_cases()
    if a.filters: cases = [c for c in cases if any(f in c["name"] for f in a.filters)]
    if a.list:
        for c in cases:
            for p, t, tol, src in c["checks"]: print(f"{c['name']:36s} {p:12s} target {t:12.5g} tol {tol}%")
        print(f"{len(cases)} cases, {sum(len(c['checks']) for c in cases)} checks"); sys.exit(0)
    rp = os.path.join(APP, "bench-results.json"); done = {}
    if a.resume and os.path.exists(rp): done = {r["name"]: r for r in json.load(open(rp)) if r["checks"]}
    todo = [c for c in cases if c["name"] not in done]; results = dict(done); t0 = time.time()
    with cf.ThreadPoolExecutor(a.j) as ex:
        for r in ex.map(run_case, todo):
            results[r["name"]] = r; bad = [c["probe"] for c in r["checks"] if not c["pass"]]
            print(f"{r['name']:36s} exit {r['exit']} {r['seconds']:4d}s  " + ("  ".join(f"{c['probe']} {c['err_pct']:+.2f}%" for c in r["checks"]) or r.get("error", "")[-200:]) + (f"   FAIL {bad}" if bad else ""), flush=True)
            json.dump(list(results.values()), open(rp, "w"), indent=1)
    ordered = [results[c["name"]] for c in cases if c["name"] in results]; ok, n = write_report(ordered)
    print(f"{ok}/{n} checks within tolerance, {time.time() - t0:.0f} s; table in BENCH.md"); sys.exit(0 if ok == n and n else 1)
