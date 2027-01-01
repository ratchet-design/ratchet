"""SiMPL topology optimisation (topo.py) on a real external solver: the cantilever plate with one solver iteration per design step against every step
converged, and against every step solved from scratch. A layout at most 1 % less stiff, the kept regions solid, the mirror symmetric, the
volume at its target, and fewer solver iterations and less time with one iteration per step. Then the start on a coarser mesh, and the fallback to
the normal start.
RATCHET_TEST_EXTERNAL_SOLVER names the manifest of the external solver (else SKIP). RATCHET_TEST_SOLVER_COLD_ENV, "NAME=VALUE", is what makes that
solver solve every step from scratch; without it that run is left out.
Usage (from app/): pixi run python tests/test_topo_simpl.py   Exit 1 on any failure."""
import json, os, re, sys, tempfile, time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "tests"))
import numpy as np
import testkit, viz
EXTERNAL = os.environ.get("RATCHET_TEST_EXTERNAL_SOLVER"); COLD = os.environ.get("RATCHET_TEST_SOLVER_COLD_ENV", "")
bad = []


def check(name, good, got=""):
    print(f"  {'ok' if good else 'FAILED'}  {name}" + (f": {got}" if got != "" else "")); bad.extend([] if good else [name])


def run(root, name, env=None, keep=None, **block):  # one optimisation -> (topo.json, density per element, seconds, solver iterations of every solve, the part folder)
    pd = testkit.copy_part("topo-cantilever-01", Path(root) / name); sp = pd / "setup.json"; S = json.loads(sp.read_text(encoding="utf-8"))
    S["topology"].update(mirror={"axis": "y", "at": 20}, **block); S["mesh"]["size_mm"] = 1.25; S["topology"]["keep"] += keep or []; sp.write_text(json.dumps(S), encoding="utf-8")
    t = time.perf_counter(); r = testkit.run("topo.py", pd, env={"RATCHET_EXTERNAL_SOLVER": EXTERNAL, "ENGINE_LOCK": str(pd / "lock"), "OMP_NUM_THREADS": "2", **(env or {})}); t = time.perf_counter() - t
    f = pd / "fea" / "topo" / "topo.json"
    if r.returncode not in (0, 1) or not f.exists(): check(f"{name}: topo.py ran", False, (r.returncode, r.stdout[-800:], r.stderr[-400:])); return None
    its = [int(m[1]) for lg in (pd / "fea" / "topo").glob("*.log") for m in re.finditer(r"^(\d+) iterations, ", lg.read_text(encoding="utf-8", errors="replace"), re.M)]
    T = json.loads(f.read_text(encoding="utf-8")); print(f"{name}: exit {r.returncode}, {T['iterations']} design steps, {len(its)} solves, {sum(its)} solver iterations, {t:.1f} s, compliance {T['compliance']:.6g}")
    return T, np.array(json.loads((pd / "fea" / "topo" / "density.json").read_text(encoding="utf-8"))), t, its, pd


def kept_and_mirror(pd):  # the elements topo.py keeps solid (bc regions: a node in them; keep regions: 3 corners), and each element's mirror image in y = 20
    ids, xyz, tets, *_ = viz.read_inp(str(pd / "mesh" / "part-coarse.inp")); txt = (pd / "mesh" / "part-coarse.inp").read_text(encoding="utf-8")
    sets = {m[1]: np.array([int(t) for t in re.split(r"[,\s]+", m[2].strip()) if t]) for m in re.finditer(r"^\*NSET, NSET=([^\n,]+)\n(.*?)(?=^\*|\Z)", txt, re.S | re.M)}
    kept = np.zeros(len(tets), bool)
    for nm, v in sets.items(): kept |= np.isin(tets, v).sum(1) >= 3 if nm == "LOADBOX" else np.isin(tets, v).any(1)
    from scipy.spatial import cKDTree
    c = xyz[np.searchsorted(ids, tets[:, :4])].mean(1); q = c.copy(); q[:, 1] = 40 - q[:, 1]; d, ix = cKDTree(c).query(q)
    return kept, ix, d


def main():
    if not EXTERNAL: return print("SiMPL on an external solver: SKIP (RATCHET_TEST_EXTERNAL_SOLVER is not set)")
    root = tempfile.mkdtemp(prefix="topo-test-"); R = {}
    R["one"] = run(root, "one cycle", cycles=1, coarse_start=False); R["exact"] = run(root, "converged", cycles=0, coarse_start=False)
    if COLD: k, _, v = COLD.partition("="); R["cold"] = run(root, "from scratch", {k: v}, cycles=0, coarse_start=False)
    R["coarse"] = run(root, "coarse start", coarse_start=True)
    if any(r is None for r in R.values()): return
    for nm, (T, x, _, its, pd) in R.items():
        check(f"{nm}: SiMPL on the external solver", T["method"] == "simpl" and T["solver"]["ran"] == "external", (T["method"], T["solver"]))
        check(f"{nm}: converged within the default max_iter", T["converged"], T["iterations"])
        check(f"{nm}: volume at the target", abs(T["volume_fraction"] / T["volume_fraction_target"] - 1) < 0.005, T["volume_fraction"])
        kept, ix, d = kept_and_mirror(pd)
        check(f"{nm}: the kept elements are solid", x[kept].all(), int((~x[kept].astype(bool)).sum()))
        near = d < 0.1  # an element whose mirror image is an element of the mesh
        check(f"{nm}: symmetric about y = 20", (x[near] == x[ix[near]]).mean() > 0.97, float((x[near] == x[ix[near]]).mean()))
    (T1, _, t1, i1, _), (T0, _, t0, i0, _) = R["one"], R["exact"]
    drift = T1["compliance"] / T0["compliance"] - 1
    check("one cycle: at most 1 % softer than with converged steps", drift <= 0.01, f"{drift:+.3%}")  # the two take different paths to a local optimum; a stiffer one is no loss
    check("one cycle: fewer solver iterations", sum(i1) < sum(i0), (sum(i1), sum(i0)))
    check("one cycle: less time", t1 < t0, f"{t1:.1f} s vs {t0:.1f} s")
    Tw, pw = R["coarse"][0], R["coarse"][4]
    check("the switch: only the run with coarse_start began on a coarser mesh", bool(Tw["coarse_start"]) and Tw["coarse_start"]["elements"] < Tw["elements"] / 5 and T1["coarse_start"] is None, Tw["coarse_start"])
    check("coarse start: at most 1 % softer", Tw["compliance"] / T1["compliance"] <= 1.01, f"{Tw['compliance'] / T1['compliance'] - 1:+.3%}")
    check("coarse start: no file of the coarser mesh is left", not (pw / "mesh" / "part-start.inp").exists() and not (pw / "fea" / "start").exists())
    fb = run(root, "too much to keep", coarse_start=True, keep=[{"box": {"x": [0, 25]}}])  # 31 % of the part, 62 % of the target volume
    if fb:
        said = [ln for ln in (fb[4] / "log.jsonl").read_text(encoding="utf-8").splitlines() if "no coarse start" in ln]
        check("fallback: too much of the coarse mesh must stay, so the search starts on the full mesh and says so", fb[0]["coarse_start"] is None and fb[0]["cycles"] == 1 and fb[0]["converged"] and len(said) == 1, said)
    if "cold" in R:
        Tc, _, tc, ic, _ = R["cold"]
        dc = max(abs(a["compliance"] / b["compliance"] - 1) for a, b in zip(T0["history"][:21], Tc["history"][:21]))  # later the paths may part: the step size amplifies a last-digit difference
        check("converged steps: the answers from scratch, step by step to step 20", dc <= 1e-3, f"{dc:.2e}")
        check("converged steps: faster than from scratch", t0 < tc, f"{t0:.1f} s vs {tc:.1f} s")
        print(f"one cycle vs from scratch: {tc / t1:.2f}x faster, {sum(ic)} vs {sum(i1)} solver iterations, compliance {T1['compliance'] / Tc['compliance'] - 1:+.3%}")


main()
sys.exit(1 if bad else 0)
