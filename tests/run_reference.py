"""Runs the textbook cases of tests/reference through the engine and compares with the known answers.
    python tests/run_reference.py                      every case
    python tests/run_reference.py modal                one type
    python tests/run_reference.py static-lame-cylinder one case (any mix of types and cases)
Options: --solver ccx|external (default ccx), --mesher gmsh|external (default gmsh), --keep DIR (keep the run folders there), --json FILE, --list.
Status per case: ok, MISS (a value outside its tolerance), ERROR (the run failed), "not built" (the engine has no such
analysis yet, or the case has no setup.json until its format exists), "fallback" (--solver external: the values match
but CalculiX gave them; the reason is printed; --mesher external: some mesh came from Gmsh). Exit 1 on any MISS or ERROR.
Run it from app/ under pixi."""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
REF = APP / "tests" / "reference"
EXPORT = "import sys, build123d as bd; g = {}; exec(open(sys.argv[1], encoding='utf-8').read(), g); bd.export_step(g['part'], sys.argv[2])"


def cases(picks):
    every = [json.loads((d / "case.json").read_text(encoding="utf-8")) for d in sorted(REF.iterdir()) if (d / "case.json").is_file()]
    if not picks: return every
    out = [c for c in every if c["name"] in picks or c["type"] in picks]
    unknown = [p for p in picks if not any(p in (c["name"], c["type"]) for c in every)]
    if unknown: sys.exit(f"no such case or type: {', '.join(unknown)}; types: {', '.join(sorted({c['type'] for c in every}))}")
    return out


def pick_solver(name):
    """Environment that makes the engine use `name`. ccx: the external solver is switched off, so an installed one does not
    take the run. external: the external solver installed on this PC, which app/solvers.py picks by itself."""
    if name == "ccx": return {"RATCHET_EXTERNAL_SOLVER": "off"}
    sys.path.insert(0, str(APP))
    import solvers
    found, why = solvers.external()
    if not found: sys.exit(f"the external solver cannot be chosen: {why}")
    return {}


def pick_mesher(name):
    """The same for the mesher (app/meshers.py)."""
    if name == "gmsh": return {"RATCHET_EXTERNAL_MESHER": "off"}
    sys.path.insert(0, str(APP)); import meshers
    found, why = meshers.external()
    if not found: sys.exit(f"the external mesher cannot be chosen: {why}")
    return {}


def prepare(c, work, src=None):
    src = src or REF / c["name"]
    if work.exists(): shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy(src / "setup.json", work / "setup.json")
    if (src / "cad").is_dir():
        shutil.copytree(src / "cad", work / "cad", ignore=shutil.ignore_patterns("__pycache__", "*.step"))
    if (src / "inputs").is_dir(): shutil.copytree(src / "inputs", work / "inputs")
    for step, script in c.get("mating", {}).items():
        (work / step).parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "-c", EXPORT, str(src / script), str(work / step)], capture_output=True, text=True, timeout=300)
        if r.returncode: raise RuntimeError(f"{script} failed: {r.stderr.strip().splitlines()[-1]}")


def dig(o, keys):
    for k in keys: o = o[k]
    return o


def read_value(res, at):
    """One measured number of results.json. at: {"probe"} | {"connection", "step", "key"} | {"result": [path]}, optional "index" (size of that component) and "factor"."""
    if "result" in at: v = dig(res, at["result"])
    else:  # probes and connection forces are per mesh level: take the finest that has them
        kind, name = ("probes", at["probe"]) if "probe" in at else ("connections", at["connection"])
        for level in ("fine", "coarse"):
            found = res.get("levels", {}).get(level, {}).get(kind, {})
            if name in found: v = found[name]; break
        else: raise KeyError(name)
        if kind == "connections": v = v[at["step"]][at["key"]]
    if "index" in at: v = abs(v[at["index"]])  # one component of a force vector, whichever body it is reported on
    return v * at.get("factor", 1.0)


def run(c, work, env, timeout, external, ext_mesh=False):
    """(status, note, [(name, expected, got, error %, tol %, ok)], seconds)"""
    if not (REF / c["name"] / "setup.json").is_file():
        return ("not built", "no setup format yet: " + ", ".join(c["needs"]), [], 0.0) if c["needs"] else ("ERROR", "setup.json is missing", [], 0.0)
    setup = (REF / c["name"] / "setup.json").read_text(encoding="utf-8")
    frame = json.loads(setup).get("analysis") == "frame"
    engine = [sys.executable, str(APP / ("frame.py" if frame else "engine.py"))]
    prepare(c, work)
    r = subprocess.run(engine + [str(work), "check"], input=setup, capture_output=True, text=True, env=env, cwd=APP, timeout=120)
    if r.returncode:
        first = next((ln for ln in (r.stdout + r.stderr).splitlines() if "ERROR" in ln), (r.stdout + r.stderr).strip()[-200:])
        return ("not built" if c["needs"] else "ERROR"), first[:160], [], 0.0
    t = time.perf_counter()
    try: r = subprocess.run(engine + [str(work)] + ([] if frame else ["full"]), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=APP, timeout=timeout)
    except subprocess.TimeoutExpired: return "ERROR", f"no result after {timeout} s", [], float(timeout)
    secs = time.perf_counter() - t
    (work / "run.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    result = work / "results.json"
    if r.returncode not in (0, 1) or not result.is_file():
        lines = [ln for ln in (r.stdout + r.stderr).strip().splitlines() if ln.strip()]
        bad = next((ln for ln in lines if "ERROR" in ln), lines[-1] if lines else "")
        return "ERROR", f"engine exit {r.returncode}: {bad[:160]}", [], secs
    res = json.loads(result.read_text(encoding="utf-8"))
    rows = []
    for e in c["expected"]:
        try: got = read_value(res, e["at"])
        except (KeyError, IndexError, TypeError): return "ERROR", f"results.json has no value for {e['name']} {e['at']}", rows, secs
        want = e["value"]
        err = 100 * (got - want) / abs(want) if want else float("nan")
        ok = abs(got - want) <= (e["tol_abs"] if "tol_abs" in e else e["tol_pct"] / 100 * abs(want))
        rows.append((e["name"], want, got, err, e.get("tol_abs", e.get("tol_pct")), ok))
    note = "" if r.returncode == 0 else "engine exit 1 (a setup check or convergence flag)"
    status = "ok" if all(x[5] for x in rows) else "MISS"
    ran = res.get("solver") or {}
    if external and (ran.get("ran") != "external" or ran.get("mixed")):  # the engine fell back: these are not its numbers
        note = f"CalculiX ran, not the external solver: {ran.get('why') or 'results.json names no solver'}"
        if status == "ok": status = "fallback"
    mesh = res.get("mesher") or {}
    if ext_mesh and mesh.get("ran") != "external":
        note = f"Gmsh meshed it: {mesh.get('why') or 'results.json names no mesher'}"
        if status == "ok": status = "fallback"
    return status, note, rows, secs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("picks", nargs="*")
    ap.add_argument("--solver", choices=["ccx", "external"], default="ccx")
    ap.add_argument("--mesher", choices=["gmsh", "external"], default="gmsh")
    ap.add_argument("--keep")
    ap.add_argument("--json")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    picked = cases(a.picks)
    if a.list:
        for c in picked: print(f"{c['name']:38s} {c['type']:16s} {c['title']}")
        return 0
    root = Path(a.keep or tempfile.mkdtemp(prefix="ratchet-ref-")).resolve()
    env = {**os.environ, "ENGINE_LOCK": str(root / "engine.lock"), "PYTHONUTF8": "1", **pick_solver(a.solver), **pick_mesher(a.mesher)}
    print(f"solver {a.solver}, mesher {a.mesher}, {len(picked)} cases\n{'case':38s} {'value':16s} {'expected':>12s} {'got':>12s} {'error':>8s} {'tol':>5s}  status")
    out, count = [], {}
    try:
        for c in picked:
            try: status, note, rows, secs = run(c, root / c["name"], env, a.timeout, a.solver == "external", a.mesher == "external")
            except Exception as ex: status, note, rows, secs = "ERROR", f"{type(ex).__name__}: {ex}"[:200], [], 0.0
            count[status] = count.get(status, 0) + 1
            for i, (n, want, got, err, tol, ok) in enumerate(rows):
                print(f"{c['name'] if i == 0 else '':38s} {n:16s} {want:12.5g} {got:12.5g} {err:7.2f}% {tol:4g}{'%' if c['expected'][i].get('tol_abs') is None else ' '}  {'ok' if ok else 'MISS'}")
            if not rows: print(f"{c['name']:38s} {status}: {note}")
            elif note or secs > 120: print(f"{'':38s} {note}{' SLOW' if secs > 120 else ''} ({secs:.0f} s)")
            sys.stdout.flush()
            out.append({"case": c["name"], "type": c["type"], "status": status, "note": note, "seconds": round(secs, 1),
                        "values": [{"name": n, "expected": w, "got": g, "error_pct": e, "tol_pct": t, "ok": ok} for n, w, g, e, t, ok in rows]})
    finally:
        if not a.keep: shutil.rmtree(root, ignore_errors=True)
    print(", ".join(f"{v} {k}" for k, v in sorted(count.items())))
    if a.json: Path(a.json).write_text(json.dumps({"solver": a.solver, "mesher": a.mesher, "cases": out}, indent=1), encoding="utf-8")
    return 1 if count.get("MISS") or count.get("ERROR") else 0


if __name__ == "__main__": sys.exit(main())
