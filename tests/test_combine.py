"""Combinations of load cases (combine.py): each one against a solve of its own with the combined load, on a solid and on a shell part, and the setups that are refused.
The solid part also checks the raw results (rawout.py): the .vtu and the CSV tables against results.json, and the exported input file solved on its own.
Usage (from the repository folder): pixi run python tests/test_combine.py [solid | shell | refused]   Exit 1 on any failure."""
import base64, copy, csv, json, os, re, shutil, subprocess, sys, tempfile, zlib
import testkit
from testkit import FAIL, shown as check
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import contract  # noqa: E402


pl = lambda a, v: {"plane": {"axis": a, "at": v}}
steel = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
F, CF = {"uls": {"dead": 1.35, "wind": 1.5}, "lift": {"dead": 0.9, "wind": -2}}, ("uls", "lift")


def setup(mesh, regions, bc, push, bend, at, **more):  # two unit cases, the same two combinations solved as steps of their own, and combined
    dead = lambda f: {"type": "gravity", "vector": [0, 0, -981000 * f]}
    wind = lambda f: [{"type": "distributed", "region": push, "vector": [0, 30 * f, -40 * f]}, *([{"type": "remote", "region": bend, "at": at, "force": [0, 0, 5 * f], "moment": [300 * f, 0, 0]}] if at else [])]
    P = {n: {"region": "ALL", "field": f, "comp": c, "reduce": r} for n, f, c, r in (("vm", "S", "mises", "max"), ("s1", "S", "s1", "max"), ("sxx_min", "S", "sxx", "min"), ("umax", "U", "umag", "max"), ("uz", "U", "uz", "mean"))}
    return {"analysis": "static", "material": steel, "mesh": mesh, "regions": regions, "bcs": [bc], "probes": P, "convergence": {"probes": ["umax"]}, "criteria": {"stress_probe": "vm", "sf_required": 1.1}, **more,
            "steps": [{"name": "dead", "loads": [dead(1)]}, {"name": "wind", "loads": wind(1)}, *({"name": "solved_" + c, "loads": [dead(F[c]["dead"]), *wind(F[c]["wind"])]} for c in CF)],
            "combinations": [{"name": c, "factors": F[c]} for c in CF]}


def run(tmp, name, part, su, *mode):
    pd = os.path.join(tmp, name); os.makedirs(os.path.join(pd, "cad"), exist_ok=True)
    open(os.path.join(pd, "cad", "part.py"), "w", encoding="utf-8").write(part)
    json.dump(su, open(os.path.join(pd, "setup.json"), "w", encoding="utf-8"))
    r = testkit.run("engine.py", pd, *mode)
    if r.returncode not in (0, 3, 4): print((r.stdout + r.stderr)[-3000:])
    return pd, r


def same(name, L, vtol, remote=False):  # the combined case is the solved case, in every probe and force
    for c in CF:
        a, b = L["steps"][c], L["steps"]["solved_" + c]; e = {k: abs(a[k] - b[k]) / max(abs(b[k]), 1e-9) for k in b}
        check(f"{name}: {c}: probes as solved with the combined load", max(e.values()) < vtol, {k: f"{100 * v:.4f} %" for k, v in e.items()})
        d = max(abs(x - y) for r in L["reactions"].values() for k in ("force", "moment") for x, y in zip(r[c][k], r["solved_" + c][k])); top = max(abs(x) for r in L["reactions"].values() for k in ("force", "moment") for x in r["solved_" + c][k])
        check(f"{name}: {c}: support force and moment as solved", d < 1e-3 * top, f"{d:.3g} of {top:.4g}")
        cn = [(r[c][k], r["solved_" + c][k]) for r in (L.get("connections") or {}).values() if c in r for k in r[c]]
        if remote: check(f"{name}: {c}: remote load as solved", bool(cn) and all(abs(x - y) <= 2e-3 * max(map(abs, q)) + 1e-9 for p, q in cn for x, y in zip(p, q)), len(cn))
    check(f"{name}: the verdict stress is the largest of all cases", abs(L["stress"] - max(v["vm"] for v in L["steps"].values())) < 1e-9 * L["stress"])


def raw_results(pd, fi):
    r = testkit.run("rawout.py", pd); d = os.path.join(pd, "export", "raw"); names = sorted(os.listdir(d)) if os.path.isdir(d) else []
    check("raw: six files", r.returncode == 0 and names == ["README.txt", "cases.csv", "forces.csv", "probes.csv", "solid.inp", "solid.vtu"], (r.stdout + r.stderr)[-300:] if r.returncode else names)
    A = {}
    for kind, name, more, data in re.findall(r'<DataArray type="(\w+)" Name="([^"]+)"([^>]*)>([^<]+)<', open(os.path.join(d, "solid.vtu"), encoding="utf-8").read()):
        h = np.frombuffer(base64.b64decode(data[:44]), np.uint64); a = np.frombuffer(zlib.decompress(base64.b64decode(data[44:])), getattr(np, kind.lower())); assert h[1] == a.nbytes
        n = re.search(r'NumberOfComponents="(\d+)"', more); A[name] = a.reshape(-1, int(n[1])) if n else a
    x, c = A["Points"].astype(float), A["connectivity"].reshape(-1, 10); v = np.einsum("ij,ij->i", np.cross(x[c[:, 1]] - x[c[:, 0]], x[c[:, 2]] - x[c[:, 0]]), x[c[:, 3]] - x[c[:, 0]]) / 6
    mid = max(np.abs(x[c[:, 4 + i]] - (x[c[:, a]] + x[c[:, b]]) / 2).max() for i, (a, b) in enumerate(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))))
    check("raw: .vtu mesh: volume of the bar, every element the right way round, midside nodes on their edges", abs(v.sum() - 1e4) < 1e-2 and v.min() > 0 and mid < 1e-4 and set(A["types"]) == {24}, f"{v.sum():.6g} mm3, {mid:.2g} mm")
    check("raw: .vtu: peak stress and displacement of every case", all(abs(A[f"von Mises MPa [{s}]"].max() / L["vm"] - 1) < 1e-5 and abs(np.linalg.norm(A[f"displacement mm [{s}]"], axis=1).max() / L["umax"] - 1) < 1e-5 for s, L in fi["steps"].items()))
    T = {n: list(csv.DictReader(open(os.path.join(d, n + ".csv"), encoding="utf-8", newline=""))) for n in ("probes", "forces", "cases")}
    check("raw: tables as in results.json", {(p["probe"], p["case"]): float(p["fine"]) for p in T["probes"]} == {(n, s): x for s, L in fi["steps"].items() for n, x in L.items()}
          and all([float(f[k]) for k in ("Fx_N", "Fy_N", "Fz_N")] == fi["reactions"]["root"][f["case"]]["force"] for f in T["forces"] if f["name"] == "root") and [t["made_of"] for t in T["cases"]][-2:] == ["1.35 x dead + 1.5 x wind", "0.9 x dead - 2 x wind"], T["cases"][-1])
    w = os.path.join(os.path.dirname(pd), "alone"); os.makedirs(w); shutil.copy(os.path.join(d, "solid.inp"), os.path.join(w, "job.inp")); ccx = str(contract.ccx_exe())
    subprocess.run([ccx, "job"], cwd=w, env={**os.environ, "OMP_NUM_THREADS": "2", "PATH": os.path.dirname(ccx) + os.pathsep + os.environ["PATH"]}, capture_output=True)
    u = [max(np.linalg.norm([float(l[13 + 12 * i:25 + 12 * i]) for i in range(3)]) for l in b.split("\n") if l.startswith(" -1")) for b in re.findall(r" -4  DISP.*?\n -3", open(os.path.join(w, "job.frd")).read(), re.S)]
    check("raw: the .inp solves on its own to the same displacements", len(u) == 4 and all(abs(a / fi["steps"][s]["umax"] - 1) < 1e-4 for a, s in zip(u, ("dead", "wind", "solved_uls", "solved_lift"))), u)


part = lambda n: not sys.argv[1:] or n in sys.argv[1:]
tmp = tempfile.mkdtemp(prefix="combine-")
try:
    if part("solid"):
        bar = setup({"size_mm": 5, "curvature_pts": 0}, {"ROOT": pl("x", 0), "END": pl("x", 100), "TOP": pl("z", 5)}, {"name": "root", "region": "ROOT", "dofs": [1, 2, 3]}, "TOP", "END", [120, 0, 0])
        code = "from build123d import Box, Pos\npart = Pos(50, 0, 0) * Box(100, 10, 10)\n"
        pd, r = run(tmp, "solid", code, bar)
        res = json.load(open(os.path.join(pd, "results.json"), encoding="utf-8")); fi = res["levels"]["fine"]
        same("solid", fi, 1e-4, True)
        check("solid: stress of every case in stress_steps", set(fi["stress_steps"]) == {"dead", "wind", "solved_uls", "solved_lift", *CF}, fi["stress_steps"])
        check("solid: results.json keeps the combinations, the report names them", res["combinations"] == bar["combinations"] and "1.35 x dead + 1.5 x wind" in open(os.path.join(pd, "report.md"), encoding="utf-8").read())
        check("solid: no equilibrium row for a combination, nothing was solved for it", set(fi["equilibrium"]) == {s["name"] for s in bar["steps"]})
        V = {v["step"]: v for f in os.listdir(os.path.join(pd, "viz")) if f.startswith("fine") and f.endswith(".json") for v in [json.load(open(os.path.join(pd, "viz", f), encoding="utf-8"))]}
        v = V["uls"]; w = v["fields"]["mises_worst"]
        check("solid: a 3D file per case, all with the worst case field", len(V) == 6 and all(x["fields"]["mises_worst"] == w and x["cases"] == [*(s["name"] for s in bar["steps"]), *CF] for x in V.values()), sorted(V))
        def named(m, k): t = (1 - contract.TIE) * max(m); return m[k] >= t - 1e-3 and all(x < t + 1e-3 for x in m[:k])  # the first of the cases that tie; the file has the stresses rounded to 0.001 MPa, the choice was made before
        check("solid: mises_worst is the largest of all cases at every point, worst_case names the case", all(w[i] == max(m := [V[c]["fields"]["mises"][i] for c in v["cases"]]) and named(m, v["fields"]["worst_case"][i]) for i in range(len(w))))
        top = v["extremes"]["mises_worst"]["max"]; check("solid: its peak is the verdict stress, with the case", abs(top["value"] - fi["stress"]) < 1e-6 * fi["stress"] and top["step"] in V, top)

        raw_results(pd, fi)

        two = copy.deepcopy(bar); two["combinations"][0]["factors"]["wind"] = 3
        pd, r = run(tmp, "solid", code, two); res2 = json.load(open(os.path.join(pd, "results.json"), encoding="utf-8")); f2 = res2["levels"]["fine"]
        check("solid: other factors solve nothing again", r.stdout.count("nothing to solve") == 2, r.stdout.count("nothing to solve"))
        check("solid: other factors, other result", f2["steps"]["uls"]["vm"] > 1.2 * fi["steps"]["uls"]["vm"] and f2["steps"]["lift"] == fi["steps"]["lift"])
        check("solid: a combination is one more load case: it governs the probes, the verdict and the limits, and the mesh check compares it", f2["probe_at"]["vm"] == f2["probe_at"]["umax"] == res2["sf"]["step"] == "uls" and f2["probes"]["vm"] == f2["steps"]["uls"]["vm"]
              and contract.limit_value(f2, "umax", "max") == f2["steps"]["uls"]["umax"] and res2["change_at"]["umax"] in f2["steps"], (f2["probe_at"], res2["sf"].get("step"), res2.get("change_at")))
        check("raw: a new result removes the files of the last one", not os.path.exists(os.path.join(pd, "export", "raw")))
        os.remove(os.path.join(pd, "fea", "fine", "job.inp")); r = testkit.run("rawout.py", pd); check("raw: one sentence when the solver files are gone", r.returncode == 5 and "run the analysis again" in r.stdout, r.stdout.strip())
    if part("shell"):
        sheet = setup({"size_mm": 8}, {"X0": pl("x", 0), "X1": pl("x", 100), "SKIN": {"faces": [6]}}, {"name": "edge", "region": "X0", "dofs": [1, 2, 3, 4, 5, 6]}, "SKIN", None, None, shell={"faces": [6], "thickness_mm": 4})
        pd, r = run(tmp, "sheet", "from build123d import Box, Pos\npart = Pos(50, 25, 2) * Box(100, 50, 4)\n", sheet, "coarse")
        same("shell", json.load(open(os.path.join(pd, "fea", "coarse", "level.json"), encoding="utf-8")), 1e-3)
finally: shutil.rmtree(tmp, ignore_errors=True)

base = {"analysis": "static", "material": steel, "mesh": {"size_mm": 5}, "bcs": [{"region": pl("x", 0), "dofs": [1, 2, 3]}], "probes": {"vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
        "steps": [{"name": s, "loads": [{"type": "gravity", "vector": [0, 0, -9810]}]} for s in ("dead", "wind")], "combinations": [{"name": "uls", "factors": {"dead": 1.35, "wind": 1.5}}]}
said = lambda **k: [x for x in contract.check_setup({**base, **k}) if "ombination" in x]
if part("refused"):
    check("a linear setup is taken", not said())
    for what, k, want in (("contact", {"connections": [{"name": "SEAT", "type": "contact", "a": "A", "b": "B"}]}, "the contact SEAT makes it nonlinear"), ("bolt", {"connections": [{"name": "B1", "type": "bolt"}]}, "the bolt B1 makes it nonlinear"),
                          ("plasticity", {"nonlinear": {"plasticity": True}}, "nonlinear"), ("large deflection", {"nonlinear": {"large_deflection": True}}, "nonlinear"), ("no steps", {"steps": None}, "steps"),
                          ("unknown step", {"combinations": [{"name": "u", "factors": {"snow": 1}}]}, "no step is named 'snow'"), ("name of a step", {"combinations": [{"name": "dead", "factors": {"dead": 1}}]}, "taken"),
                          ("factor that is no number", {"combinations": [{"name": "u", "factors": {"dead": "x"}}]}, "number")):
        m = said(**k); check(f"refused in one sentence: {what}", len(m) == 1 and want in m[0], m)
print(f"{len(FAIL)} failed"); sys.exit(bool(FAIL))
