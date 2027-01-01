"""Shell element (S6) benchmarks and feature checks: runs parts/shell-*/ plus modal, buckle, surface-body ("faces": "all"),
mesh.local, multi-step static, and exit-5 validation rejections through engine.py natively, each in a fresh temp copy.
Usage (from the repository folder): pixi run python tests/test_shell.py [name ...]   Exit 1 on any failure."""
import copy, json, math, os, shutil, subprocess, sys, tempfile, time
import testkit

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0
base_strip_nodes = None


def run_dir(pd, *args):
    t = time.time()
    r = testkit.run("engine.py", pd, *args)
    p = os.path.join(pd, "results.json")
    return r, (json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None), time.time() - t


def run_part(part, edit=None, extra_check=None, part_py=None):  # part_py: this cad/part.py instead of its own
    tmp = tempfile.mkdtemp(prefix="shell-")
    try:
        pd = os.path.join(tmp, part)
        shutil.copytree(os.path.join(APP, "parts", part), pd)
        if part_py: open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write(part_py)
        if edit:
            sp = os.path.join(pd, "setup.json")
            s = json.load(open(sp, encoding="utf-8"))
            edit(s)
            json.dump(s, open(sp, "w", encoding="utf-8"), indent=2)
        r, res, dt = run_dir(pd)
        extra = extra_check(pd, r, res) if extra_check else None
        return r, res, dt, extra
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_one_solid():  # a sheet that is one solid of a file with several: the same answer as the sheet in a file of its own, its own mass, and no face of the other solid
    print("shell-one-solid:"); alone = "from build123d import Align, Box, Compound, Pos\nA = (Align.MIN,) * 3; plate = Box(100, 20, 2, align=A)\n"; tmp = tempfile.mkdtemp(prefix="shell-one-")
    base = {"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 5, "auto_passes": 0}, "regions": {}, "probes": {"u": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}}, "convergence": {"probes": ["u"], "tol_pct": 5}}
    try:
        got = {}
        for name, py in (("alone", "part = plate\n"), ("two", "part = Compound(children=[Pos(0, 0, 2) * Box(20, 20, 20, align=A), plate])\n")):
            pd = os.path.join(tmp, name); os.makedirs(os.path.join(pd, "cad")); open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write(alone + py); put = lambda s: json.dump(s, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8")); put({**base, "bcs": [], "loads": []}); testkit.run("engine.py", pd, "faces")
            F = json.load(open(os.path.join(pd, "cad", "faces.json"), encoding="utf-8")); F = F.get("faces", F) if isinstance(F, dict) else F; at = lambda *c: min(F, key=lambda f: math.dist(f["centroid"], c))["id"]
            s = {**base, **({"part_solid": 2} if name == "two" else {}), "shell": {"faces": [at(50, 10, 0)], "thickness_mm": 2}, "bcs": [{"region": {"faces": [at(0, 10, 1)]}, "dofs": [1, 2, 3]}], "loads": [{"type": "distributed", "region": {"faces": [at(100, 10, 1)]}, "vector": [0, 0, -5]}]}
            put(s); r = testkit.run("engine.py", pd); f = os.path.join(pd, "results.json"); got[name] = json.load(open(f, encoding="utf-8")) if r.returncode in (0, 1) and os.path.exists(f) else None; cond(f"{name}: solved", got[name], f"exit {r.returncode} {'' if got[name] else (r.stdout + r.stderr)[-300:]}")
        put({**s, "shell": {"faces": [at(10, 10, 22)], "thickness_mm": 2}}); r = testkit.run("engine.py", pd); t = r.stdout + r.stderr; cond("a face of the other solid is refused, and said", r.returncode == 5 and "shell: face" in t and "solid 1" in t, f"exit {r.returncode} {t[-260:].strip()}")
        if all(got.values()): u, m = ([(L := got[k]["levels"]["fine"]).get(w) or L["probes"][w] for k in ("alone", "two")] for w in ("u", "mass_kg")); cond("it moves as the sheet alone", abs(u[1] / u[0] - 1) < 0.01, u); cond("its mass is that of the sheet, 31.4 g", all(abs((x or 0) / 0.0314 - 1) < 0.01 for x in m), m)
    finally: shutil.rmtree(tmp, ignore_errors=True)


def check_mode(pd, setup):
    r = subprocess.run([sys.executable, os.path.join(APP, "engine.py"), pd, "check"],
                       input=json.dumps(setup), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout + r.stderr


def cond(label, ok, note=""):
    global fails
    fails += not ok
    print(f"  {label}: {note} {'PASS' if ok else 'FAIL'}")


def checks(res):  # the analytic checks written in the part's setup.json, and the reactions: a load on a held edge is part of them
    for s, q in (res["levels"]["fine"].get("equilibrium") or {}).items(): cond(f"reactions balance the loads ({s})", q["force_residual_pct"] is None or q["force_residual_pct"] < 0.01, f"residual {q['force_residual_pct'] or 0:.2g}%")
    for c in res["checks"]:
        cond(c["probe"], c["pass"], f"{c['fea']:.6g} vs {c['target']:.6g} ({c['err_pct']:+.2f}%, limit {c['tol_pct']}%, {c['source']})")


def solved(r, res):  # an engine run that ended well: its checks; else the end of its log and a failed check
    if res is None: print(r.stdout[-800:], r.stderr[-400:]); cond("results.json written", False); return False
    cond("engine exit 0", r.returncode == 0, f"exit {r.returncode}"); checks(res); return True


def bracket(res):  # shell vs the same STEP solved with tet10
    sh = res["levels"]["fine"]["probes"]["tip_ux"]
    so = solid["levels"]["fine"]["probes"]["tip_ux"]
    err = 100 * (sh / so - 1)
    cond("tip_ux shell vs solid", abs(err) <= 5, f"{sh:.5g} vs {so:.5g} ({err:+.2f}%, limit 5%)")
    print(f"  nodes shell {res['levels']['coarse']['nodes']}/{res['levels']['fine']['nodes']}, solid {solid['levels']['coarse']['nodes']}/{solid['levels']['fine']['nodes']} (coarse/fine)")


def verify_mode_viz(pd, want_modes):
    """Verify viz/fine.json + mode files exist, plus standalone viz.py (non-preloaded path) succeeds on shell U-only frd."""
    vp = os.path.join(pd, "viz", "fine.json")
    ok_pre = os.path.exists(vp)
    if ok_pre:
        vj = json.load(open(vp, encoding="utf-8"))
        ok_pre = bool(vj.get("fields", {}).get("umag")) and "extremes" in vj and vj.get("mode") == 1
        if want_modes > 1:
            ok_pre = ok_pre and os.path.exists(os.path.join(pd, "viz", "fine--mode-2.json"))
    vr = subprocess.run([sys.executable, os.path.join(APP, "viz.py"), pd, "fine"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok_cli = vr.returncode == 0 and os.path.exists(vp)
    if ok_cli:
        vj2 = json.load(open(vp, encoding="utf-8"))
        ok_cli = bool(vj2.get("fields", {}).get("umag")) and vj2.get("mode") == 1
    return ok_pre, ok_cli, vr.stderr[-300:] if not ok_cli else ""


def test_modal_strip():
    E, rho, L, b, t = 200000.0, 7.85e-9, 150.0, 10.0, 2.0
    Iy, Iz, A = b * t**3 / 12, t * b**3 / 12, b * t
    f_w1 = (1.875104**2 / (2 * math.pi)) * math.sqrt(E * Iy / (rho * A * L**4))
    f_s1 = (1.875104**2 / (2 * math.pi)) * math.sqrt(E * Iz / (rho * A * L**4))
    f_w2 = (4.694091**2 / (2 * math.pi)) * math.sqrt(E * Iy / (rho * A * L**4))
    def edit(s):
        s["analysis"] = "modal"; s["modes"] = 4
        s.pop("loads", None); s.pop("criteria", None); s["probes"] = {}
        s["convergence"] = {"probes": ["f1", "f3"], "tol_pct": 2}
        s["checks"] = [
            {"probe": "f1", "target": f_w1, "tol_pct": 3, "source": "Euler-Bernoulli cantilever weak mode 1"},
            {"probe": "f2", "target": f_s1, "tol_pct": 3, "source": "Euler-Bernoulli cantilever strong mode 1"},
            {"probe": "f3", "target": f_w2, "tol_pct": 3, "source": "Euler-Bernoulli cantilever weak mode 2"},
        ]
    r, res, dt, ex = run_part("shell-strip-01", edit, lambda pd, r_, res_: verify_mode_viz(pd, 4) if res_ else None)
    print(f"shell-modal-strip: exit {r.returncode} {dt:.0f} s")
    if not solved(r, res): return
    cond("viz preloaded + standalone U-only", bool(ex and ex[0] and ex[1]), f"pre={ex[0] if ex else None} cli={ex[1] if ex else None} {ex[2] if ex else ''}")


def test_modal_plate_ss():
    E, nu, rho, a, t = 200000.0, 0.3, 7.85e-9, 100.0, 2.0
    D = E * t**3 / (12 * (1 - nu * nu))
    f11 = (math.pi / 2) * (2.0 / (a * a)) * math.sqrt(D / (rho * t))
    f12 = 2.5 * f11
    def edit(s):
        s["analysis"] = "modal"; s["modes"] = 3
        s.pop("loads", None); s.pop("criteria", None); s["probes"] = {}
        s["convergence"] = {"probes": ["f1", "f2"], "tol_pct": 2}
        s["checks"] = [
            {"probe": "f1", "target": f11, "tol_pct": 3, "source": "Kirchhoff SS square plate f11"},
            {"probe": "f2", "target": f12, "tol_pct": 3, "source": "Kirchhoff SS square plate f12"},
        ]
    r, res, dt, ex = run_part("shell-plate-ss-01", edit, lambda pd, r_, res_: verify_mode_viz(pd, 3) if res_ else None)
    print(f"shell-modal-plate-ss: exit {r.returncode} {dt:.0f} s")
    if not solved(r, res): return
    cond("viz preloaded + standalone U-only", bool(ex and ex[0] and ex[1]), f"pre={ex[0] if ex else None} cli={ex[1] if ex else None}")


def test_buckle_strip():
    E, L, b, t, F = 200000.0, 150.0, 10.0, 2.0, 100.0
    Iy = b * t**3 / 12
    bf1_target = (math.pi**2 * E * Iy / (4 * L**2)) / F
    def edit(s):
        s["analysis"] = "buckle"; s["buckle"] = 2
        s["loads"] = [{"type": "force", "region": "TIP", "vector": [-F, 0, 0]}]
        s["probes"] = {}
        s["convergence"] = {"probes": ["bf1"], "tol_pct": 2}
        s["checks"] = [{"probe": "bf1", "target": bf1_target, "tol_pct": 3, "source": "Euler fixed-free pi^2 E Iy / (4 L^2) / F"}]
        s["criteria"] = {"buckle_required": 1.2}
    r, res, dt, ex = run_part("shell-strip-01", edit, lambda pd, r_, res_: verify_mode_viz(pd, 2) if res_ else None)
    print(f"shell-buckle-strip: exit {r.returncode} {dt:.0f} s")
    if not solved(r, res): return
    cond("buckling criteria pass", bool((res.get("buckling") or {}).get("pass")), str(res.get("buckling")))
    cond("viz preloaded + standalone U-only", bool(ex and ex[0] and ex[1]), f"pre={ex[0] if ex else None} cli={ex[1] if ex else None} {ex[2] if ex else ''}")


def test_buckle_distributed_strip():
    # Standing cantilever strip under uniform axial distributed load (Greenhill / Timoshenko §2.11): P_total_cr = 7.83735 E Iy / L^2
    E, L, b, t, F = 200000.0, 150.0, 10.0, 2.0, 100.0
    Iy = b * t**3 / 12
    bf1_target = (7.83735 * E * Iy / (L**2)) / F
    def edit(s):
        s["analysis"] = "buckle"; s["buckle"] = 2
        s["loads"] = [{"type": "distributed", "region": "ALL", "vector": [-F, 0, 0]}]
        s["probes"] = {}
        s["convergence"] = {"probes": ["bf1"], "tol_pct": 2}
        s["checks"] = [{"probe": "bf1", "target": bf1_target, "tol_pct": 3, "source": "Greenhill uniform axial load 7.83735 E Iy / L^2 / F"}]
        s["criteria"] = {"buckle_required": 4.0}
    r, res, dt, _ = run_part("shell-strip-01", edit)
    print(f"shell-buckle-distributed-strip: exit {r.returncode} {dt:.0f} s")
    if not solved(r, res): return


def test_surface_all():
    part_py = "from build123d import Face, Rectangle, Pos\npart = Pos(75, 5, 0) * Face(Rectangle(150, 10).wire())\n"
    def edit(s):
        s["shell"] = {"faces": "all", "thickness_mm": 2}
        s["probes"]["sig_x20"]["comp"] = "mises"  # surface body has no picked skin side (tie picks bottom fibre z=-t/2, -195 MPa); check outer-fibre von Mises = 195 MPa
    def extra(pd, r_, res_):
        # Also verify faces mode + check mode work on a surface-body STEP without offface falsely rejecting the edge BC
        rf = testkit.run("engine.py", pd, "faces")
        setup = json.load(open(os.path.join(pd, "setup.json"), encoding="utf-8")); rc, out = check_mode(pd, setup)
        # Pressure on surface-body shell (top-level and inside steps) must be refused with exit 5
        sp1 = copy.deepcopy(setup); sp1["loads"] = [{"type": "pressure", "region": "ALL", "p_MPa": 0.01}]
        json.dump(sp1, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8"))
        rp1 = testkit.run("engine.py", pd)
        sp2 = copy.deepcopy(setup); sp2.pop("loads"); sp2["steps"] = [{"name": "s1", "loads": [{"type": "pressure", "region": "ALL", "p_MPa": 0.01}]}]
        json.dump(sp2, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8"))
        rp2 = testkit.run("engine.py", pd)
        sp1["loads"] = [{"type": "bearing", "region": "ALL", "force": [0, 0, -10]}]  # a bearing load needs the inward side too
        json.dump(sp1, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8"))
        rp3 = testkit.run("engine.py", pd)
        return rf.returncode, rc, out, rp1.returncode, rp2.returncode, rp3.returncode
    r, res, dt, ex = run_part("shell-strip-01", edit, extra, part_py)
    print(f"shell-surface-all: exit {r.returncode} {dt:.0f} s")
    if not solved(r, res): return
    cond("faces + check ok on surface body", ex[0] == 0 and ex[1] == 0, f"faces={ex[0]} check={ex[1]} {ex[2].strip()[:120]}")
    cond("pressure refused on surface body (loads & steps)", ex[3] == 5 and ex[4] == 5, f"loads={ex[3]} steps={ex[4]}")
    cond("bearing load refused on surface body", ex[5] == 5, f"exit {ex[5]}")


def test_mesh_local():
    def edit(s):
        s["mesh"]["local"] = [{"box": {"x": [0, 30]}, "size_mm": 2.0}, {"faces": [6], "size_mm": 3.5}]
    r, res, dt, _ = run_part("shell-strip-01", edit)
    print(f"shell-mesh-local: exit {r.returncode} {dt:.0f} s")
    if not solved(r, res): return
    n_loc = res["levels"]["coarse"]["nodes"]
    if base_strip_nodes is not None:
        cond("mesh.local refines shell mesh", n_loc > 1.3 * base_strip_nodes, f"coarse nodes {base_strip_nodes} -> {n_loc}")
    # Unknown face id in mesh.local -> exit 5
    r_bad, _, _, _ = run_part("shell-strip-01", lambda s: s["mesh"].update(local=[{"faces": [99], "size_mm": 2.0}]))
    cond("mesh.local unknown face exits 5", r_bad.returncode == 5, f"exit {r_bad.returncode}")


def test_shell_steps():
    def edit(s):
        del s["loads"], s["checks"]
        s["steps"] = [
            {"name": "push", "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -10]}]},
            {"name": "pull", "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, 10]}]},
        ]
        s["probes"]["uz_push"] = {"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean", "step": "push"}
        s["probes"]["uz_pull"] = {"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean", "step": "pull"}
        s["convergence"] = {"probes": ["uz_push"], "tol_pct": 2}
    def check_viz(pd, r_, res_):
        return os.path.exists(os.path.join(pd, "viz", "fine.json")) and (
            os.path.exists(os.path.join(pd, "viz", "fine--push.json")) or os.path.exists(os.path.join(pd, "viz", "fine--pull.json"))
        )
    r, res, dt, has_viz = run_part("shell-strip-01", edit, check_viz)
    print(f"shell-steps: exit {r.returncode} {dt:.0f} s")
    if res is None: print(r.stdout[-800:], r.stderr[-400:]); cond("results.json written", False); return
    cond("engine exit 0", r.returncode == 0, f"exit {r.returncode}")
    st = res["levels"]["fine"].get("steps", {})
    up, dn = st.get("push", {}).get("tip_uz", 0), st.get("pull", {}).get("tip_uz", 0)
    at = (res.get("sf") or {}).get("at") or {}
    cond("steps push/pull opposite sign", set(st) == {"push", "pull"} and up < -8.0 and abs(up + dn) < 1e-3 * abs(up), f"push={up:.5g} pull={dn:.5g}")
    cond("sf.at.step & multi-step viz", at.get("step") in ("push", "pull") and bool(has_viz), f"step={at.get('step')} viz={has_viz}")


TIP = lambda comp: {"region": "TIP", "field": "U", "comp": comp, "reduce": "mean"}


def test_remote():  # beam theory for a remote force with an arm beyond the tip, and for a pure bending moment on the tip edge (a straight edge has no lever arm of its own)
    F, M, L, EI = 10.0, 500.0, 150.0, 200000.0 * 10 * 2**3 / 12
    uf, tf = -(F * L**3 / 3 + F * 50 * L**2 / 2) / EI, (F * L**2 / 2 + F * 50 * L) / EI
    um, tm = -M * L**2 / (2 * EI), M * L / EI
    for coupling in ("distributing", "kinematic"):  # kinematic: refused on a straight edge (test_bearing has it on a rim)
        def edit(s):
            s.pop("loads"); s.pop("criteria")
            s["steps"] = [{"name": "arm", "loads": [{"type": "remote", "name": "ARM", "region": "TIP", "force": [0, 0, -F], "at": [200, 5, 1], "coupling": coupling}]}]
            if coupling == "distributing": s["steps"].append({"name": "bend", "loads": [{"type": "remote", "name": "BEND", "region": "TIP", "moment": [0, M, 0]}]})  # two rigid bodies cannot share nodes
            s["probes"] = {"arm_uz": {**TIP("uz"), "step": "arm"}, **({"bend_uz": {**TIP("uz"), "step": "bend"}} if coupling == "distributing" else {})}
            s["convergence"] = {"probes": ["arm_uz"], "tol_pct": 2}
            s["checks"] = [{"probe": "arm_uz", "target": uf, "tol_pct": 2, "source": "F (L^3/3 + a L^2/2) / EI"}, *([{"probe": "bend_uz", "target": um, "tol_pct": 2, "source": "M L^2 / 2EI"}] if coupling == "distributing" else [])]
        r, res, dt, _ = run_part("shell-strip-01", edit)
        print(f"shell-remote {coupling}: exit {r.returncode} {dt:.0f} s")
        if coupling == "kinematic": cond("a straight edge is refused", r.returncode == 5 and "use coupling distributing" in r.stdout + r.stderr, f"exit {r.returncode}"); continue
        if not solved(r, res): continue
        c = res["levels"]["fine"]["connections"]
        for k, st, t, u in [("ARM", "arm", tf, uf - 50 * tf)] + ([("BEND", "bend", tm, um)] if coupling == "distributing" else []):
            v = c[k][st]; cond(f"{k}: rotation and motion of the load point", abs(v["rot"][1] / t - 1) < 0.02 and abs(v["u"][2] / u - 1) < 0.02, f"rot {v['rot'][1]:.5g} vs {t:.5g}, uz {v['u'][2]:.5g} vs {u:.5g}")


def test_centrifugal():  # strip spinning about z through its root: root force rho w^2 A L^2/2, tip displacement rho w^2 L^3 / 3E, stress rho w^2 (L^2 - x^2) / 2
    rho, w, L = 7.85e-9, 1000.0, 150.0
    def edit(s):
        s["loads"] = [{"type": "centrifugal", "omega_rad_s": w, "axis": [0, 0, 1], "center": [0, 5, 0]}]; s.pop("criteria")
        s["regions"]["MID"] = {"box": {"x": [70, 80]}}
        s["probes"] = {"tip_ux": TIP("ux"), "sxx_mid": {"region": "MID", "field": "S", "comp": "sxx", "reduce": "mean"}}
        s["convergence"] = {"probes": ["tip_ux"], "tol_pct": 2}
        s["checks"] = [{"probe": "tip_ux", "target": rho * w * w * L**3 / 3 / 200000, "tol_pct": 2, "source": "rho w^2 L^3 / 3E"}, {"probe": "sxx_mid", "target": rho * w * w * (L**2 - 75**2) / 2, "tol_pct": 2, "source": "rho w^2 (L^2 - x^2) / 2"}]
    r, res, dt, _ = run_part("shell-strip-01", edit)
    print(f"shell-centrifugal: exit {r.returncode} {dt:.0f} s")
    if not solved(r, res): return
    q, N = res["levels"]["fine"]["equilibrium"]["static"], rho * w * w * 20 * L**2 / 2
    cond("applied force and root reaction", abs(q["applied_force"][0] / N - 1) < 1e-3 and q["force_residual_pct"] < 0.1, f"{q['applied_force'][0]:.6g} vs {N:.6g} N, residual {q['force_residual_pct']:.2g}%")


def test_held_edge():  # a bent bracket, one element around the bend: loads over the whole skin also act on the nodes of the held edge, and must come back whole in the reactions; own weight, with every plate at its full size
    ALL = {"region": "ALL"}
    def edit(s):
        for k in ("loads", "criteria", "checks"): s.pop(k, None)
        s["material"]["density_t_mm3"] = 7.85e-9
        s["steps"] = [{"name": "skin", "loads": [{"type": "distributed", **ALL, "vector": [30, 20, -40]}]}, {"name": "weight", "loads": [{"type": "gravity", "vector": [0, 0, -9810]}]}]
        for p in s["probes"].values(): p["step"] = "skin"
    r, res, dt, _ = run_part("shell-lbracket-01", edit)
    print(f"shell-held-edge: exit {r.returncode} {dt:.0f} s")
    if res is None: print(r.stdout[-800:], r.stderr[-400:]); cond("results.json written", False); return
    checks(res)


def test_bearing():  # a clamped tube (inner skin picked, r 19, wall 2, length 200) with a bearing load in its bore: cantilever under an even load, bending + shear; and a force beyond the tip through a rigid coupling on the rim
    F, L, E = 1000.0, 200.0, 200000.0; I, A = math.pi / 4 * (21**4 - 19**4), math.pi * (21**2 - 19**2); u = -F * L**3 / (8 * E * I) - F * L / 2 / (0.5 * A * E / 2.6); v = -F * L**2 / (E * I) * (L / 3 + 50 / 2) - F * L / (0.5 * A * E / 2.6)
    part_py = "from build123d import Cylinder, Rot\npart = Rot(0, 90, 0) * (Cylinder(21, 200) - Cylinder(19, 200))\n"
    setup = {"analysis": "static", "material": {"name": "steel", "E_MPa": E, "nu": 0.3, "yield_MPa": 350}, "mesh": {"size_mm": 8, "refine": 1.5, "curvature_pts": 24}, "shell": {"faces": [0], "thickness_mm": 2},
             "regions": {"ROOT": {"plane": {"axis": "x", "at": -100}}, "TIP": {"plane": {"axis": "x", "at": 100}}}, "bcs": [{"region": "ROOT", "dofs": [1, 2, 3, 4, 5, 6]}], "steps": [{"name": "bearing", "loads": [{"type": "bearing", "region": "ALL", "force": [0, 0, -F]}]}, {"name": "arm", "loads": [{"type": "remote", "region": "TIP", "force": [0, 0, -F], "at": [150, 0, 0], "coupling": "kinematic"}]}],
             "probes": {"tip_uz": {**TIP("uz"), "step": "bearing"}, "arm_uz": {**TIP("uz"), "step": "arm"}}, "convergence": {"probes": ["tip_uz", "arm_uz"], "tol_pct": 3}, "checks": [{"probe": "arm_uz", "target": v, "tol_pct": 3, "source": "F L^2 (L / 3 + a / 2) / EI + F L / k A G"}, {"probe": "tip_uz", "target": u, "tol_pct": 3, "source": "F L^3 / 8EI + F L / 2 k A G"}]}
    tmp = tempfile.mkdtemp(prefix="shell-")
    try:
        pd = os.path.join(tmp, "tube"); os.makedirs(os.path.join(pd, "cad")); open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write(part_py)
        json.dump(setup, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8")); testkit.run("engine.py", pd, "faces")
        fs = json.load(open(os.path.join(pd, "cad", "faces.json"), encoding="utf-8")); setup["shell"]["faces"] = [f["id"] for f in fs if abs(f.get("radius", 0) - 19) < 1e-6]
        json.dump(setup, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8")); r, res, dt = run_dir(pd)
    finally: shutil.rmtree(tmp, ignore_errors=True)
    print(f"shell-bearing: exit {r.returncode} {dt:.0f} s")
    if not solved(r, res): return
    q = res["levels"]["fine"]["equilibrium"]["bearing"]
    cond("applied force = F, carried by the root", abs(q["applied_force"][2] + F) < 1e-3 * F and q["force_residual_pct"] < 0.1, f"{q['applied_force']} residual {q['force_residual_pct']:.2g}%")


def test_cut_edge():  # the same setup on the solid and on the thin sheet: supports and loads sit on the cut edges (the ends, the wall of a hole), by their CAD face ids
    part_py = "from build123d import Box, Cylinder, Pos\npart = Pos(50, 20, 1) * (Box(100, 40, 2) - Pos(20, 0, 0) * Cylinder(6, 2))\n"
    tmp = tempfile.mkdtemp(prefix="shell-edge-")
    try:
        pd = os.path.join(tmp, "plate"); os.makedirs(os.path.join(pd, "cad")); open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write(part_py)
        base = {"analysis": "static", "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}, "mesh": {"size_mm": 4, "refine": 1.5, "auto_passes": 0, "curvature_pts": 12},
                "probes": {"u": {"region": "ALL", "field": "U", "comp": "umag", "reduce": "max"}}, "convergence": {"probes": ["u"], "tol_pct": 5}}
        def go(s):
            json.dump(s, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8")); r = testkit.run("engine.py", pd); p = os.path.join(pd, "results.json")
            res = json.load(open(p, encoding="utf-8")) if r.returncode in (0, 1) and os.path.exists(p) else None; os.path.exists(p) and os.remove(p); return r, res
        json.dump({**base, "regions": {}, "bcs": [], "loads": []}, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8")); testkit.run("engine.py", pd, "faces")
        F = json.load(open(os.path.join(pd, "cad", "faces.json"), encoding="utf-8")); F = F.get("faces", F) if isinstance(F, dict) else F
        at = lambda *c: min(F, key=lambda f: math.dist(f["centroid"], c))["id"]
        left, right, hole, top, under = at(0, 20, 1), at(100, 20, 1), at(70, 20, 1), at(49, 20, 2), at(49, 20, 0)
        on = lambda f, d=(1, 2, 3): {"region": {"faces": [f]}, "dofs": list(d)}
        for name, bcs, ty, f, v in (("bent by a force on the end", [on(left)], "distributed", right, [0, 0, -10]), ("the same as one stiff end", [on(left)], "force", right, [0, 0, -10]), ("pulled at the hole", [on(left)], "distributed", hole, [500, 0, 0]), ("bent at the hole", [on(left)], "force", hole, [0, 0, -10]),
                                    ("sideways, held at the hole", [on(hole)], "distributed", right, [0, 100, 0]), ("a plane of symmetry", [on(left, [1]), on(right, [2, 3])], "distributed", top, [0, 0, -10]), ("load beside the support", [on(left), on(at(50, 0, 1))], "distributed", right, [0, 0, -10])):
            s = {**base, "regions": {}, "bcs": bcs, "loads": [{"type": ty, "region": {"faces": [f]}, "vector": v}]}
            a, so = go(s); b, sh = go({**s, "shell": {"faces": [top], "thickness_mm": 2}})
            if not so or not sh: cond(name, False, (a.stdout[-300:] if not so else "") + b.stdout[-600:]); continue
            U = [x["levels"]["fine"]["probes"]["u"] for x in (so, sh)]; q = [e["force_residual_pct"] for e in (sh["levels"]["fine"].get("equilibrium") or {}).values()]
            cond(name, abs(U[1] / U[0] - 1) < 0.05 and all(x is None or x < 0.05 for x in q), f"moves {U[1]:.5g} mm, the solid {U[0]:.5g} ({100 * (U[1] / U[0] - 1):+.1f} %), residual {q}")
        s = {**base, "shell": {"faces": [top], "thickness_mm": 2}, "regions": {}, "bcs": [on(left)]}
        for name, l, w in (("a pressure on a cut edge is refused", {"type": "pressure", "region": {"faces": [right]}, "p_MPa": 1}, "cut edge"), ("a load on the other side is refused", {"type": "distributed", "region": {"faces": [under]}, "vector": [0, 0, -10]}, "side of the thin sheet")):
            r, _ = go({**s, "loads": [l]}); cond(name, r.returncode == 5 and w in r.stdout + r.stderr, f"exit {r.returncode} {(r.stdout + r.stderr)[-260:].strip()}")
    finally: shutil.rmtree(tmp, ignore_errors=True)


def test_rejects():
    print("shell-rejects:")
    base = json.load(open(os.path.join(APP, "parts", "shell-strip-01", "setup.json"), encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="shell-rej-")
    try:
        pd = os.path.join(tmp, "strip")
        shutil.copytree(os.path.join(APP, "parts", "shell-strip-01"), pd)
        # Populate cad/faces.json so validate() can also check unknown shell face ids
        testkit.run("engine.py", pd, "faces")
        cases = [
            ("mating_parts", lambda s: s.update(mating_parts=[{"name": "M1", "step": "cad/part.step", "material": {"E_MPa": 200000, "nu": 0.3}}])),
            ("connections", lambda s: s.update(connections=[{"name": "C1", "type": "bonded", "a": "ROOT", "b": "TIP"}])),
            ("fatigue", lambda s: (s.pop("loads"), s.update(steps=[{"name": "a", "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -10]}]}, {"name": "b", "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, 10]}]}], fatigue={"Sf_MPa": 200, "Sut_MPa": 400}))),
            ("topology", lambda s: s.update(topology={"volume_fraction": 0.5})),
            ("optimize", lambda s: s.update(optimize={"params": {"t": [1, 3]}, "objective": "mass"})),
            ("fdm", lambda s: s.update(fdm={"build_dir": [1, 0, 0], "z_strength_MPa": 300})),
            ("bolts", lambda s: s.update(bolts=[{"name": "b", "support": "ROOT", "size": "M4", "class": "8.8", "at": [[2, 3, 0], [2, 7, 0]], "axis": [0, 0, 1]}])),
            ("welds", lambda s: s.update(welds=[{"name": "w", "support": "ROOT", "leg_mm": 2, "lines": [[[0, 0, 0], [0, 10, 0]]]}])),
            ("centrifugal on another body", lambda s: s.update(loads=[{"type": "centrifugal", "rpm": 1000, "axis": [0, 0, 1], "body": "ROTOR"}])),
            ("bc coupling", lambda s: s["bcs"][0].update(coupling="distributing")),
            ("bc cyl", lambda s: s["bcs"][0].update(cyl={"axis": "x", "center": [0, 0, 0]})),
            ("radial fibres", lambda s: s.update(material={"name": "ply", "orthotropic": {"E_MPa": [135000, 10000, 10000], "nu": [0.3, 0.3, 0.45], "G_MPa": [5000, 5000, 3500]}, "direction": {"axis": [1, 0, 0], "center": [0, 0, 0]}})),
            ("empty faces", lambda s: s["shell"].update(faces=[])),
            ("bad faces str", lambda s: s["shell"].update(faces="top")),
            ("bool face", lambda s: s["shell"].update(faces=[True])),
            ("unknown face", lambda s: s["shell"].update(faces=[99])),
            ("thickness 0", lambda s: s["shell"].update(thickness_mm=0)),
            ("thickness neg", lambda s: s["shell"].update(thickness_mm=-2)),
        ]
        for label, ed in cases:
            s = copy.deepcopy(base); ed(s)
            rc, out = check_mode(pd, s)
            cond(f"reject {label}", rc == 5 and "shell" in out.lower(), f"rc={rc} {out.strip().splitlines()[-1] if out.strip() else ''}")
        # "faces": "all" on a solid STEP -> exit 5 during meshing
        s_all = copy.deepcopy(base); s_all["shell"]["faces"] = "all"
        json.dump(s_all, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8"))
        r_all = testkit.run("engine.py", pd)
        cond('reject faces="all" on solid STEP', r_all.returncode == 5, f"rc={r_all.returncode}")
        # another thickness than the solid has: calculated, never a pass
        s_t = copy.deepcopy(base); s_t["shell"]["thickness_mm"] = 1.5; s_t["checks"] = []; json.dump(s_t, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8")); testkit.run("engine.py", pd)
        R = json.load(open(os.path.join(pd, "results.json"), encoding="utf-8")); f = [x["msg"] for x in R["levels"]["fine"]["plausibility"] if x["code"] == "sheet_thickness"]
        cond("a sheet thinner than the part is no pass, and says so", R.get("pass") is not True and len(f) == 1 and "1.5 mm" in f[0] and "2 mm" in f[0], f"{R.get('pass')} {R['levels']['fine']['plausibility']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


solid = None
PARTS = ["shell-strip-01", "shell-plate-ss-01", "shell-disc-01", "shell-lbracket-01"]
EXTRA = {
    "shell-modal-strip": test_modal_strip,
    "shell-modal-plate-ss": test_modal_plate_ss,
    "shell-buckle-strip": test_buckle_strip,
    "shell-buckle-distributed-strip": test_buckle_distributed_strip,
    "shell-surface-all": test_surface_all,
    "shell-mesh-local": test_mesh_local,
    "shell-steps": test_shell_steps,
    "shell-remote": test_remote,
    "shell-centrifugal": test_centrifugal,
    "shell-held-edge": test_held_edge,
    "shell-bearing": test_bearing,
    "shell-cut-edge": test_cut_edge,
    "shell-one-solid": test_one_solid,
    "shell-rejects": test_rejects,
}
want = sys.argv[1:] or (PARTS + list(EXTRA))
want_parts = [w for w in want if w in PARTS]
want_extra = [w for w in want if w in EXTRA]
if "shell-lbracket-01" in want_parts:
    r, solid, dt, _ = run_part("shell-lbracket-solid-01")
    print(f"shell-lbracket-solid-01: exit {r.returncode} {dt:.0f} s")
    cond("engine exit 0", r.returncode == 0, f"exit {r.returncode}")
    if solid is None:
        print(r.stdout[-800:], r.stderr[-400:]); fails += 1; want_parts.remove("shell-lbracket-01")
    else: cond("shell-lbracket-solid-01 ends with exit 0", r.returncode == 0, f"exit {r.returncode}")  # test_engine.py leaves the shell-* parts to this file
for part in want_parts:
    r, res, dt, _ = run_part(part)
    print(f"{part}: exit {r.returncode} {dt:.0f} s")
    if res is None:
        print(r.stdout[-800:], r.stderr[-400:]); fails += 1; continue
    if part == "shell-strip-01":
        base_strip_nodes = res["levels"]["coarse"]["nodes"]
    cond("engine exit 0", r.returncode == 0, f"exit {r.returncode}")
    try:
        (bracket if part == "shell-lbracket-01" else checks)(res)
    except (KeyError, TypeError, IndexError) as ex:
        print(f"  FAIL: results.json lacks {ex!r}"); fails += 1
for name in want_extra:
    EXTRA[name]()
sys.exit(1 if fails else 0)
