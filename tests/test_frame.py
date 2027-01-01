"""Tests for frame.py against closed forms (numpy only). Run from the repository folder: pixi run python tests/test_frame.py
Each benchmark folder parts/frame-*/ is copied to a temp dir, so the repo stays clean."""
import json, math, os, subprocess, sys, tempfile
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PI = math.pi
ROWS, BAD = [], []

def run(name, *extra, edit=None):
    d = tempfile.mkdtemp()
    S = json.load(open(os.path.join(APP, "parts", "frame-" + name, "setup.json")))
    if edit: edit(S)
    json.dump(S, open(os.path.join(d, "setup.json"), "w"))
    p = subprocess.run([sys.executable, os.path.join(APP, "frame.py"), d, *extra], capture_output=True, text=True)
    R = json.load(open(os.path.join(d, "results.json"))) if os.path.exists(os.path.join(d, "results.json")) else None
    return S, R, p, d

def row(case, what, exact, got, tol=0.5):
    err = 100 * (abs(got) / abs(exact) - 1) if exact else abs(got)
    ROWS.append((case, what, exact, got, err));
    if abs(err) > tol: BAD.append(f"{case} {what}: {got:.6g} vs {exact:.6g} ({err:+.3f}% > {tol}%)")

def eq(R, case):
    e = R["equilibrium_max_pct"]; ROWS.append((case, "equilibrium residual %", 0, e, e))
    if e > 1e-6: BAD.append(f"{case}: equilibrium {e:.2e}% > 1e-6")

def tube(S):
    s = S["frame"]["sections"]["main"]["tube"]; od, t = s["od_mm"], s["wall_mm"]; I = PI / 64 * (od ** 4 - (od - 2 * t) ** 4)
    return od / 2, I, 2 * I, S["material"]["E_MPa"], S["material"]["E_MPa"] / 2 / (1 + S["material"]["nu"])

def cantilever():
    S, R, p, _ = run("cantilever"); Rr, I, J, E, G = tube(S); F = 300; L = 500
    d = R["steps"]["static"]["displacements"]["B"]; v = R["members"][0]["steps"]["static"]
    row("cantilever", "tip deflection", F * L ** 3 / (3 * E * I), d[2]); row("cantilever", "tip rotation", F * L ** 2 / (2 * E * I), d[4])
    row("cantilever", "root stress (MPa)", F * L * Rr / I, v["vm_MPa"]); row("cantilever", "root moment", F * L, abs(v["a"]["My"])); eq(R, "cantilever")

def torsion():
    S, R, p, _ = run("torsion"); Rr, I, J, E, G = tube(S); T = 1e5; L = 500
    row("torsion", "twist", T * L / (G * J), R["steps"]["static"]["displacements"]["B"][3])
    row("torsion", "shear stress (MPa)", T * Rr / J, R["members"][0]["steps"]["static"]["vm_MPa"] / 3 ** .5); eq(R, "torsion")

def box_torsion():  # twist and shear of rectangular tubes against finite elements of the cross-section (Poisson's equation for the stress function, 8 and 16 elements over the wall, extrapolated)
    for (w, h, t), J in {(50, 50, 2): 225515, (50, 10, 2): 11083.3, (100, 10, 3): 28891.7, (100, 10, 4): 30768.9, (100, 20, 5): 198832, (40, 40, 10): 330554}.items():
        def edit(S): S["frame"]["sections"]["main"] = {"box": {"w_mm": w, "h_mm": h, "wall_mm": t}}
        S, R, p, _ = run("torsion", edit=edit); G = S["material"]["E_MPa"] / 2 / (1 + S["material"]["nu"])
        row(f"box {w}x{h}x{t}", "twist", 1e5 * 500 / (G * J), R["steps"]["static"]["displacements"]["B"][3], .1)
        # Bredt's flux over the outside of the wall is the least the shear can be; a wall this thick carries more there
        if 3 ** -.5 * R["members"][0]["steps"]["static"]["vm_MPa"] < 1e5 / (2 * (w - t) * (h - t) * t): BAD.append(f"box {w}x{h}x{t}: shear under Bredt's")

def fixed_fixed():
    S, R, p, _ = run("fixed-fixed"); Rr, I, J, E, G = tube(S); F, L = 500, 1000
    row("fixed-fixed", "mid deflection", F * L ** 3 / (192 * E * I), R["steps"]["static"]["displacements"]["C"][2])
    row("fixed-fixed", "end moment", F * L / 8, abs(R["reactions"]["static"]["A"][4])); eq(R, "fixed-fixed")

def truss():
    S, R, p, _ = run("truss"); n = {m["name"]: m["steps"]["static"]["a"]["N"] for m in R["members"]}; r = R["reactions"]["static"]
    row("truss", "N in AB (tension)", 500, n["AB"]); row("truss", "N in AC (compression)", -1000 / 2 ** .5, n["AC"]); row("truss", "N in BC (compression)", -1000 / 2 ** .5, n["BC"])
    row("truss", "reaction Az", 500, r["A"][2]); row("truss", "reaction Bz", 500, r["B"][2])
    if abs(r["A"][0]) > 1e-6: BAD.append(f"truss: Ax = {r['A'][0]} not 0")
    eq(R, "truss")

def portal():
    S, R, p, _ = run("portal"); Rr, I, J, E, G = tube(S); H, h, L = 300, 1000, 1000
    a = 4 * I / h + 6 * I / L; D = H * h ** 3 / (24 * E * I) * (4 + 6 * h / L) / (1 + 6 * h / L)
    th = 6 * I * D / (h * h * a); Mb = abs(2 * E * I * th / h - 6 * E * I * D / h ** 2)  # base moment, slope-deflection
    row("portal", "sway", D, R["steps"]["static"]["displacements"]["B"][0], 0.5); row("portal", "base moment", Mb, abs(R["reactions"]["static"]["A"][4]), 0.5)
    row("portal", "base shear", H / 2, R["reactions"]["static"]["A"][0], 0.5); eq(R, "portal")

def gravity():
    S, R, p, _ = run("gravity"); Rr, I, J, E, G = tube(S); A = PI / 4 * (25.4 ** 2 - 22.1 ** 2); w = 7.85e-9 * A * 9810; L = 1000
    row("gravity", "mid deflection", 5 * w * L ** 4 / (384 * E * I), R["steps"]["static"]["displacements"]["M"][2], 1.0)
    row("gravity", "mass (kg)", 7.85e-9 * A * L * 1e3, R["mass_kg"]); eq(R, "gravity")

def buckle():
    S, R, p, _ = run("buckle-pinned"); E = S["material"]["E_MPa"]; I = 30 * 5 ** 3 / 12
    row("buckle pinned", "global factor", PI ** 2 * E * I / 500 ** 2 / 1000, R["buckling"]["global"]["value"], 2.0)
    row("buckle pinned", "member Euler SF", PI ** 2 * E * I / 500 ** 2 / 1000, R["buckling"]["member"]["value"], 0.5); eq(R, "buckle pinned")
    S, R, p, _ = run("buckle-cantilever"); Rr, I, J, E, G = tube(S)
    row("buckle cantilever", "global factor", PI ** 2 * E * I / (2 * 500) ** 2 / 1000, R["buckling"]["global"]["value"], 2.0)
    row("buckle cantilever", "member Euler SF (k=2)", PI ** 2 * E * I / (2 * 500) ** 2 / 1000, R["buckling"]["member"]["value"], 0.5); eq(R, "buckle cantilever")

def buckle_bending():  # what end moments and shear forces do to the global factor
    def square(S): S["frame"]["sections"]["main"] = {"rect": {"w_mm": 20, "h_mm": 20}}
    _, R, p, _ = run("portal", edit=square); row("buckle portal", "global factor (solid elements)", 53.49, R["buckling"]["global"]["value"], 3.0)  # 4416 C3D10, feet clamped over their whole face
    def strip(S): S["frame"]["sections"]["main"] = {"rect": {"w_mm": 2, "h_mm": 40}}; S["frame"]["loads"][0]["force"] = [0, 0, -1]
    S, R, p, _ = run("cantilever", edit=strip); E = S["material"]["E_MPa"]; G = E / 2 / 1.29  # Timoshenko and Gere, Theory of Elastic Stability: a strip on edge under a tip load tips over
    row("buckle strip", "sideways, 4.013 sqrt(EI GJ)/L^2", 4.0126 * (E * 40 * 8 / 12 * G * 40 * 8 / 3 * (1 - .63 * 2 / 40)) ** .5 / 500 ** 2, R["buckling"]["global"]["value"], 2.0)
    for f, want in ((1, 1.088), (-1, 0.680)):  # Argyris et al. 1979: an L of two 240 mm legs, strip 0.6 x 30 in the plane of the frame, a force along the clamped leg at the free end
        def corner(S):
            S["material"].update(E_MPa=71240, nu=0.31); S["frame"].update(nodes={"A": [0, 0, 0], "B": [240, 0, 0], "C": [240, -240, 0]}, sections={"main": {"rect": {"w_mm": 0.6, "h_mm": 30}}}, loads=[{"node": "C", "force": [f, 0, 0]}],
                members=[{"name": "AB", "a": "A", "b": "B", "section": "main", "up": [0, 1, 0]}, {"name": "BC", "a": "B", "b": "C", "section": "main", "up": [1, 0, 0]}])
        _, R, p, _ = run("cantilever", edit=corner); row("buckle corner", f"global factor, force {f:+d}", want, R["buckling"]["global"]["value"], 1.0)

def rejects():
    S, R, p, d = run("mechanism")
    ok = p.returncode == 5 and "ERROR: mechanism" in p.stdout and not os.path.exists(os.path.join(d, "results.json")); print("mechanism ->", p.returncode, p.stdout.strip().splitlines()[-1:])
    if not ok: BAD.append(f"mechanism not rejected with exit 5: {p.returncode} {p.stdout[-200:]}")
    def bad(S):
        S["frame"]["members"][0]["b"] = "Z"; S["frame"]["steps"] = [{"name": "s", "loads": []}]; S["criteria"] = {}
    S, R, p, d = run("cantilever", "check", edit=bad); errs = [l for l in p.stdout.splitlines() if l.startswith("ERROR: ")]
    if not (p.returncode == 5 and len(errs) >= 3 and sorted(os.listdir(d)) == ["setup.json"]): BAD.append(f"check on a bad setup: {p.returncode} {p.stdout}")
    S, R, p, d = run("cantilever", "check")
    if not (p.returncode == 0 and p.stdout.strip() == "OK" and sorted(os.listdir(d)) == ["setup.json"]): BAD.append(f"check on a good setup: {p.returncode} {p.stdout}")
    S, R, p, d = run("cantilever", edit=lambda S: S["frame"]["loads"].append({"node": "B", "force": [0, 0, 1e6]}))  # overload: exit 1
    if p.returncode != 1: BAD.append(f"overload exit {p.returncode}, want 1")
    S, R, p, d = run("cantilever"); subprocess.run([sys.executable, os.path.join(APP, "frame.py"), d], capture_output=True)  # rerun: the report block replaces itself
    t = open(os.path.join(d, "report.md")).read()
    if t.count("<!-- frame:begin -->") != 1 or not os.path.exists(os.path.join(d, "pics", "frame.png")) and "matplotlib" not in open(os.path.join(d, "log.jsonl")).read(): BAD.append("report block or picture")
    S, R, p, d = run("cantilever", edit=lambda S: (S["frame"].pop("loads"), S["frame"].update(steps=[{"name": "a", "loads": [{"node": "B", "force": [0, 0, -300]}]}, {"name": "b", "loads": [{"node": "B", "force": [0, 0, -150]}]}])))
    if not (R and abs(R["steps"]["b"]["displacements"]["B"][2] / R["steps"]["a"]["displacements"]["B"][2] - .5) < 1e-9): BAD.append("two steps not linear")

def colour_and_box():  # an SF above the bar top is the green end (cm(1.0)), never the red end; equal cube, zero axis centred on 0
    import numpy as np, matplotlib.pyplot as plt; cm = plt.get_cmap("RdYlGn"); sys.path.insert(0, APP); import frame as F
    if F.sf_colour(48.3, 3.0) != cm(1.0) or F.sf_colour(None, 3.0) != cm(1.0): BAD.append("sf_colour: high or no-stress SF not green")
    if F.sf_colour(0.5, 3.0) != cm(0.5 / 3.0) or F.sf_colour(0.5, 3.0)[0] <= F.sf_colour(0.5, 3.0)[1]: BAD.append("sf_colour: low SF not red")
    if F.sf_colour(float("nan"), 3.0) != cm(0.0): BAD.append("sf_colour: NaN not red")
    lo, hi = F.frame_box(np.array([[0, 0, 0], [10, 0, 0], [0, 0, 0]], float), 10.0)  # planar frame in xz: y span is 0
    spans = hi - lo
    if not np.allclose(spans, spans[0]) or abs(lo[1] + hi[1]) > 1e-9 or abs(hi[0] - lo[0] - 11.0) > 1e-9: BAD.append(f"frame_box: spans {spans} not equal and centred")

def missing_node_named():  # the error names the node and the member
    _, R, p, _ = run("truss", edit=lambda S: S["frame"]["members"][0].update(b="E"))
    if p.returncode == 0 or "node E is not in frame.nodes" not in p.stdout + p.stderr: BAD.append(f"missing node not named: rc {p.returncode} {(p.stdout + p.stderr)[-200:]}")

def missing_node_one_wording():  # a missing node name gets the same error from a member end, a support and a load, and never a second wording
    def edit_all(S): S["frame"]["members"][0]["b"] = "Q"; S["frame"]["supports"][0]["node"] = "Q"; S["frame"]["loads"][0]["node"] = "Q"
    _, R, p, _ = run("truss", "check", edit=edit_all); out = p.stdout + p.stderr
    for want in ("member AB: node Q is not in frame.nodes", "support 0: node Q is not in frame.nodes", "load 0 (step static): node Q is not in frame.nodes"):
        if want not in out: BAD.append(f"missing node: {want!r} not in {out[-300:]!r}")
    if "must be a name" in out or "must be a node name" in out: BAD.append(f"missing node: old wording still used: {out[-300:]!r}")
    if p.returncode != 5: BAD.append(f"missing node: exit {p.returncode}, want 5")
    _, R, p, _ = run("truss", "check", edit=lambda S: S["frame"]["supports"][0].pop("node"))  # a missing node key is named the same way
    if "support 0: node (none) is not in frame.nodes" not in p.stdout + p.stderr: BAD.append(f"no node key: {(p.stdout + p.stderr)[-200:]!r}")

def report_member_forces_and_na():  # N/V/M end forces in the member table; 'n/a' for a tension member's Euler SF, no raw None; residuals rounded
    _, R, p, d = run("truss"); t = open(os.path.join(d, "report.md")).read()
    if "N end a / b" not in t or "abs V end a / b" not in t or "abs M end a / b" not in t: BAD.append("report: no member N/V/M columns")
    if "n/a (tension)" not in t: BAD.append("report: tension member Euler SF not n/a")
    if "| None |" in t or "None" in t.split("Equilibrium")[0]: BAD.append("report: None shown in member table")
    if "| static | 0 | 0 |" not in t: BAD.append("report: equilibrium residual not rounded to 0")
    for st, e in (R or {}).get("equilibrium", {}).items():
        for k in ("force_residual_pct", "moment_residual_pct"):
            if e[k] is not None and e[k] != round(e[k], 6): BAD.append(f"equilibrium {st} {k} = {e[k]!r} not rounded")

def zero_length_named_and_clean_report():  # names both nodes and the point; float-noise reactions read 0; report lists material, supports, loads, picture
    def dup(S): k = list(S["frame"]["nodes"]); S["frame"]["nodes"]["E"] = list(S["frame"]["nodes"][k[0]]); S["frame"]["members"].append(dict(S["frame"]["members"][0], name="DE", a=k[0], b="E"))
    _, R, p, _ = run("truss", "check", edit=dup)
    if "nodes" not in p.stdout or "(zero length)" not in p.stdout or "both at [" not in p.stdout: BAD.append(f"zero length message: {p.stdout[-200:]}")
    _, R, p, d = run("truss"); t = open(os.path.join(d, "report.md")).read()
    for w in ("- Material:", "- Supports:", "- Loads:", "Units: mm, N, MPa", "Governing margin"): 
        if w not in t: BAD.append(f"frame report lacks {w!r}")
    if os.path.exists(os.path.join(d, "pics", "frame.png")) and "](pics/frame.png)" not in t: BAD.append("frame report has no picture link")
    for st, dd in R["reactions"].items():
        for n, r in dd.items():
            if any(x != 0 and abs(x) < 1e-6 for x in r): BAD.append(f"reaction {st} {n} keeps float noise {r}")

def zero_length_only_member_named():  # a node whose only member is zero-length is named as such, not 'in no member'
    def dd(S):
        k = list(S["frame"]["nodes"]); S["frame"]["nodes"]["D"] = list(S["frame"]["nodes"][k[0]]); S["frame"]["nodes"]["E"] = list(S["frame"]["nodes"][k[0]])
        S["frame"]["members"] += [dict(S["frame"]["members"][0], name="DD", a="D", b="D"), dict(S["frame"]["members"][0], name="DE", a="D", b="E")]
        S["frame"]["loads"] = [dict(node="E", force=[0, 0, -1000])]
    _, R, p, _ = run("truss", "check", edit=dd); out = p.stdout + p.stderr
    if "node E is only in zero-length member DE" not in out: BAD.append(f"zero-length-only node not named: {out[-300:]}")
    if "is in no member" in out: BAD.append(f"zero-length-only node reported as in no member: {out[-300:]}")
    if "(zero length)" not in out: BAD.append("zero-length members not reported")
    def orphan(S):  # a support on a node that no member touches at all keeps the old wording
        S["frame"]["nodes"]["Z"] = [9, 9, 9]; S["frame"]["supports"].append(dict(node="Z", dofs=[1]))
    _, R, p, _ = run("truss", "check", edit=orphan)
    if "support 3: node Z is in no member" not in p.stdout + p.stderr: BAD.append(f"untouched node wording: {(p.stdout + p.stderr)[-200:]}")

def report_unloaded_and_round_off():  # SF yield 'unloaded' (not None); |N| round-off is unloaded, not tension; round-off reads 0, small values in e-notation
    sys.path.insert(0, APP); import frame as F
    eq = lambda: {"static": {"applied_force": [0, 0, -1000.0], "applied_moment": [0, 0, 0], "reaction_force": [0, 0, 1000.0], "reaction_moment": [0, 0, 0], "force_residual_pct": 0, "moment_residual_pct": 0}}
    st = lambda N, vm, sf, eu: {"static": {"a": dict(N=N, Vy=0, Vz=0, T=0, My=0, Mz=0), "b": dict(N=N, Vy=0, Vz=0, T=0, My=0, Mz=0), "vm_MPa": vm, "at": "0% of the length", "sf": sf, "euler_sf": eu}}
    mem = lambda n, steps, sf, eu: dict(name=n, section="rod", length_mm=100.0, steps=steps, sf=sf, euler_sf=eu)
    res = dict(sf={"value": None, "required": 1.5, "member": None, "step": None, "pass": True}, buckling={"global": None, "member": None, "required": 2.0, "pass": True}, mass_kg=None, **{"pass": True},
               members=[mem("AB", st(-3.69936e-13, 1.905e-13, None, None), None, None), mem("BC", st(500.0, 200.0, 1.25, None), 1.25, None)],
               reactions={"static": {"A": [0.0, 0.0, 500.0, 0.0, 0.0, 0.0]}}, equilibrium=eq())
    S = {"material": {"name": "steel", "E_MPa": 205000, "nu": 0.29, "yield_MPa": 435, "density_t_mm3": 7.85e-9}, "frame": {"supports": [{"node": "A", "dofs": [1, 2, 3]}], "loads": []}}
    t = F.report(None, res, S)
    ab = [l for l in t.splitlines() if l.startswith("| AB |")][0]; bc = [l for l in t.splitlines() if l.startswith("| BC |")][0]
    if "| unloaded |" not in ab or "n/a (unloaded)" not in ab: BAD.append(f"AB row not unloaded: {ab}")
    if "(tension)" in ab: BAD.append(f"AB round-off force called tension: {ab}")
    if "None" in t: BAD.append("None printed in report")
    if "e-13" in ab or "0.0000000000" in ab or "| 0 / 0 |" not in ab: BAD.append(f"AB round-off not 0: {ab}")
    if "n/a (tension)" not in bc or "| 1.25 |" not in bc: BAD.append(f"BC row wrong: {bc}")
    if "density 7850 kg/m3" not in t: BAD.append("density not in kg/m3: " + [l for l in t.splitlines() if "density" in l][0])
    if "Yield safety factor n/a (unloaded)" not in t: BAD.append("summary SF yield None not readable")

def self_loop_roundoff_and_picture():  # self-loop wording; |N| round-off stored as 0; bar spans the member SFs, axes in mm, governing member marked
    def loop(S): S["frame"]["members"].append(dict(S["frame"]["members"][0], name="BB", a="B", b="B"))
    _, R, p, _ = run("truss", "check", edit=loop); out = p.stdout + p.stderr
    if "member BB connects node B to itself (zero length)" not in out: BAD.append(f"self-loop message: {out[-200:]}")
    if "nodes B and B" in out: BAD.append("self-loop still says 'nodes B and B'")
    sys.path.insert(0, APP); import frame as F
    eq = {"static": {"applied_force": [0, 0, -1000.0], "applied_moment": [0, 0, 0], "reaction_force": [0, 0, 1000.0], "reaction_moment": [0, 0, 0]}}
    z = dict(N=-4.0905e-14, Vy=0, Vz=1e-12, T=0, My=0, Mz=0)
    res = dict(equilibrium=eq, members=[dict(steps={"static": {"a": dict(z), "b": dict(z, N=250.0), "vm_MPa": 1e-13}})])
    F.snap_roundoff(res); v = res["members"][0]["steps"]["static"]
    if v["a"]["N"] != 0 or v["a"]["Vz"] != 0 or v["vm_MPa"] != 0 or v["b"]["N"] != 250.0: BAD.append(f"round-off not snapped: {v}")
    _, R, p, d = run("truss")
    if any(0 < abs(e["N"]) < 1e-6 for m in R["members"] for s in m["steps"].values() for e in (s["a"], s["b"])): BAD.append("results.json keeps |N| round-off")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.figure as mf
    seen = {}; orig = mf.Figure.savefig
    mf.Figure.savefig = lambda self, *a, **k: seen.update(fig=self)
    try:
        M, _ = F.parse(json.load(open(os.path.join(d, "setup.json")))); X, U, r2 = F.analyse(M); F.summarize(M, r2); F.picture(M, X, U, r2, os.path.join(d, "pics", "t.png"))
    finally: mf.Figure.savefig = orig
    fig = seen["fig"]; ax = fig.axes[0]; cb = fig.axes[1]; top = cb.get_ylim()[1]
    sfs = [m["sf"] for m in r2["members"] if m["sf"] is not None]
    cap = max(10.0, 5 * M["sf_req"])  # the bar spans the member SFs up to a display cap, and says so when one is above it
    if top < min(max(sfs), cap) - 1e-9: BAD.append(f"colour bar top {top} below member SF {min(max(sfs), cap)}")
    if max(sfs) > cap and (top > cap + 1e-9 or "capped" not in cb.get_ylabel()): BAD.append(f"colour bar not capped: top {top}, label {cb.get_ylabel()!r}")
    if "mm" not in ax.get_xlabel() or "mm" not in ax.get_ylabel() or "mm" not in ax.get_zlabel(): BAD.append("axes not labelled in mm")
    if not any("lowest yield SF:" in t.get_text() for t in ax.texts): BAD.append("lowest-yield-SF member not marked")  # wording

if __name__ == "__main__":
    for f in (self_loop_roundoff_and_picture,cantilever, torsion, box_torsion, fixed_fixed, truss, portal, gravity, buckle, buckle_bending, rejects, colour_and_box, missing_node_named, missing_node_one_wording, report_member_forces_and_na, zero_length_named_and_clean_report, zero_length_only_member_named, report_unloaded_and_round_off):
        try: f()
        except Exception as e: BAD.append(f"{f.__name__} crashed: {type(e).__name__}: {e}")
    print(f"{'case':18} {'check':26} {'closed form':>14} {'result':>14} {'err %':>9}")
    for c, w, x, g, e in ROWS: print(f"{c:18} {w:26} {x:14.6g} {g:14.6g} {e:+9.4f}")
    print("\n".join(BAD) or "ALL PASS"); sys.exit(1 if BAD else 0)
