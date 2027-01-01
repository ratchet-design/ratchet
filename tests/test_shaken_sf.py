"""The stress a shaken part is judged by is one number on every surface: the steady part of a preload + the swing (random: 3 x RMS), node by node, with and without a needed safety factor.
The pictures and the probes hold the swing alone. By hand for the example "Beam under random vibration" (200 x 10 x 5 mm, held at one end, first mode of a cantilever): bending stress at the root
E (h/2) (1.875/L)^2 per mm of tip movement, tip 0.2365 mm RMS, so 3 x RMS = 31.2 MPa and SF 8.0; 10 N on the tip hold 6 F L / (b h^2) = 48 MPa on top of it.
Run: python tests/test_shaken_sf.py (cwd app), about a minute."""
import base64, datetime, json, os, re, shutil, subprocess, sys, tempfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import testkit
APP, TMP = testkit.APP, Path(tempfile.mkdtemp(prefix="shaken-")); os.environ["PARTS_DIR"] = str(TMP); sys.path.insert(0, str(APP / "console"))
import contract, mcp_server, rawout, report, solvers, vibration  # noqa: E402
server = mcp_server.console; bad = []; EX = APP / "examples" / "beam-random-vibration"; BASE = json.loads((EX / "setup.json").read_text(encoding="utf-8"))


def cond(name, ok, got=""):
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"\n      got {got}"), flush=True)
    if not ok: bad.append(name)


near = lambda a, b, pct: a is not None and abs(a - b) <= pct / 100 * abs(b)
HOLD = {"preload": {"loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -10]}]}}
need = lambda n: {"probes": {**BASE["probes"], "vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm_max", "sf_required": n}}
WAVE = {"analysis": "harmonic", "loads": [{"type": "base_accel", "accel_g": 0.5, "direction": [0, 0, 1]}], "harmonic": {"f_min_Hz": 50, "f_max_Hz": 1000, "points": 12}}
KNOCK = {"analysis": "shock", "shock": {"direction": [0, 0, 1], "spectrum_g": [[10, 2], [2000, 2]]}}
RUNS = {"free": {}, "held": HOLD, "need5": need(5), "need10": need(10), "held-need5": {**HOLD, **need(5)}, "wave": WAVE, "wave-held": {**WAVE, **HOLD}, "knock": KNOCK, "knock-held": {**KNOCK, **HOLD}}
ZONE = {**need(5), "criteria": {**need(5)["criteria"], "exclude": [{"region": "ROOT", "distance_mm": 21}]}}  # 21 mm: between two rows of 4 mm elements
ZONED = {"zone": ZONE, "zone-held": {**HOLD, **ZONE}, "zone-wave": {**WAVE, **ZONE}, "zone-knock": {**KNOCK, **HOLD, **ZONE}}; RUNS.update(ZONED)


def run(n):
    pd = TMP / n; shutil.copytree(EX, pd); su = {**BASE, **RUNS[n]}
    if su["analysis"] != "random": su.pop("random")
    (pd / "setup.json").write_text(json.dumps(su), encoding="utf-8"); at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    r = subprocess.run([sys.executable, str(APP / "engine.py"), str(pd), "full"], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=APP, env={**os.environ, "ENGINE_LOCK": str(pd / "lock"), "PYTHONUTF8": "1"})
    if not (pd / "results.json").is_file(): cond(f"{n}: the engine ran", False, (r.stdout + r.stderr)[-1500:]); return n, None
    (pd / ".console").mkdir(exist_ok=True); (pd / ".console" / "solve.json").write_text(json.dumps({"state": "done", "rc": r.returncode, "at": at}), encoding="utf-8"); (pd / ".console" / "solve.out").write_text(r.stdout, encoding="utf-8")
    return n, json.loads((pd / "results.json").read_text(encoding="utf-8"))


def note(r):
    if not shutil.which("node"): return None
    code = f"import {{ stressNote }} from {json.dumps((APP / 'console' / 'static' / 'report-text.js').as_uri())}; let s = ''; for await (const c of process.stdin) s += c; process.stdout.write(stressNote(JSON.parse(s)));"
    return subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(r), capture_output=True, text=True, encoding="utf-8", timeout=60).stdout


with ThreadPoolExecutor(min(6, max(3, (os.cpu_count() or 4) // 2))) as ex: R = dict(ex.map(run, RUNS))
J = {n: ((r or {}).get("levels") or {}).get("fine", {}).get("judged") or {} for n, r in R.items()}
rms = 200000 * 2.5 * (1.8751 / 200) ** 2 * R["free"]["levels"]["fine"]["probes"]["uz_rms"]; hold = 6 * 10 * 200 / (10 * 25)
cond("random, no needed factor: 3 x RMS, by hand", near(J["free"].get("stress_MPa"), 3 * rms, 5) and near(J["free"].get("sf"), 250 / (3 * rms), 5) and "steady_MPa" not in J["free"], (J["free"], 3 * rms))
cond("... with a preload: its stress once and 3 x RMS on top", near(J["held"].get("stress_MPa"), hold + 3 * rms, 5) and near(J["held"].get("steady_MPa"), hold, 5) and near(J["held"].get("sf"), 250 / (hold + 3 * rms), 5), (J["held"], hold + 3 * rms))
for n, what in (("wave", "steady shaking"), ("knock", "shock")):
    a, b = J[n], J[f"{n}-held"]; cond(f"{what}: the preload adds to the swing", near(b.get("stress_MPa"), (b.get("steady_MPa") or 0) + (a.get("stress_MPa") or 0), 3) and near(b.get("steady_MPa"), hold, 5), (a, b))
for n, passes in (("need5", True), ("need10", False), ("held-need5", False)):
    r = R[n]; sf = r["sf"]; pd = TMP / n
    cond(f"{n}: the factor stands on the judged stress", near(sf["stress_MPa"], J[n].get("stress_MPa"), 0.01) and near(sf["value"], 250 / (hold * ("held" in n) + 3 * rms), 5) and sf["pass"] is passes, (sf, J[n]))
    cond(f"{n}: the record agrees with itself", server.consistency(r) is None and "Untrusted" not in (note(r) or ""), (server.consistency(r), note(r)))
    L = report.limits(report.Ctx(pd, "mm"))["rows"][0]; cond(f"{n}: the report's limits", L[-1] == ("Pass" if passes else "Fail"), L)
    T = report.shaken_cases(report.Ctx(pd, "mm")); cond(f"{n}: the report's table holds that stress", report.units.say(sf["stress_MPa"], "peak", "mm") in [x[1] for x in T["rows"]], T)
    a = mcp_server.job_results(n); a = a if isinstance(a, list) else []; a = "\n".join(x for x in a if isinstance(x, str)); word = re.search(r"Result for \S+: (\w+)", a); cond(f"{n}: the AI's answer", word and word[1] == ("PASS" if passes else "FAIL") and f"{'safety factor'} {mcp_server.fac(sf['value'], sf.get('required'))}" in a, a[:900])
said = [*vibration.summary(R["held-need5"]["levels"]["fine"]), note(R["held-need5"]) or "added at that point (the preload alone gives"]
cond("a preload does not read as one number of a sum", sum("added at that point (the preload alone gives" in x for x in said) == 2 and not any(re.search(r"MPa \+", x) for x in said), said)
for n, plain in (("zone", "free"), ("zone-held", "held"), ("zone-wave", "wave"), ("zone-knock", "knock-held")):  # a zone round the support, as a static run reports it
    r, j = R[n], J[n]; sf, z = r["sf"], (r["sf"].get("zones") or [{}])[0]; at = sf.get("at") or {}
    cond(f"{n}: the stress is read on the zone's edge", at.get("zone_edge") is True and near((at.get("xyz") or [0])[0], 21, 0.1) and j.get("xyz") == at.get("xyz") and near(j.get("stress_MPa"), sf["stress_MPa"], 0.01), (at, j))
    cond(f"{n}: the zone, the peak in it and the stress with nothing left out", near(z.get("peak_MPa"), J[plain]["stress_MPa"], 0.1) and near(sf.get("stress_all_MPa"), J[plain]["stress_MPa"], 0.1) and z.get("step") == at.get("step") and sf["stress_MPa"] < z["peak_MPa"], (z, sf, J[plain]))
    if "held" in n: cond(f"{n}: the preload there, by hand", near(j.get("steady_MPa"), hold * 179 / 200, 3), j)
    pd = TMP / n; a = mcp_server.job_results(n); a = "\n".join(x for x in (a if isinstance(a, list) else [a]) if isinstance(x, str)); t = json.dumps(report.zones(report.Ctx(pd, "mm")), default=str)
    cond(f"{n}: the AI's answer and the report name it", "Left out of the verdict: ROOT and 21 mm around it" in a and "With nothing left out" in a and "21 mm" in t, (a[:1500], t[:600]))
for n in ("held", "wave-held", "knock-held"):  # the support holds the 10 N of the preload at 200 mm; the shaking adds none to it
    q = ((R[n]["levels"]["fine"].get("reactions") or {}).get("ROOT") or {}).get("preload") or {}; F, m = q.get("force") or [9] * 3, q.get("moment") or [9] * 3
    cond(f"{n}: what the support carries of the preload, by hand", abs(F[2] - 10) < 0.01 and max(map(abs, F[:2])) < 0.01 and near(m[1], -2000, 0.1), q)
    pd = TMP / n; a = mcp_server.job_results(n); a = "\n".join(x for x in (a if isinstance(a, list) else [a]) if isinstance(x, str)); T = report.reactions(report.Ctx(pd, "mm")); md = (pd / "report.md").read_text(encoding="utf-8")
    cond(f"{n}: the AI's answer and the reports name it as the preload's", "support ROOT, preload: force" in a and T and any("Preload" in x for x in T["rows"][0]) and "## Support forces" in md and "| Preload | 0, 0, 10 |" in md, ([x for x in a.splitlines() if x.startswith("support")], T, md[md.find("## Support"):][:900]))
def alone(n):  # the raw files of a run: (fields of the .vtu opened again, natural frequencies of the .inp solved on its own)
    out = {p.suffix: p for p in rawout.write(TMP / n)}; A = {}
    for kind, name, more, data in re.findall(r'<DataArray type="(\w+)" Name="([^"]+)"([^>]*)>([^<]+)<', out[".vtu"].read_text(encoding="utf-8")):
        a = np.frombuffer(zlib.decompress(base64.b64decode(data[44:])), getattr(np, kind.lower())); k = re.search(r'NumberOfComponents="(\d+)"', more); A[name] = a.reshape(-1, int(k[1])) if k else a
    w = TMP / f"{n}-alone"; w.mkdir(); shutil.copy(out[".inp"], w / "job.inp"); ccx = str(contract.ccx_exe())
    subprocess.run([ccx, "job"], cwd=w, env={**os.environ, "OMP_NUM_THREADS": "2", "PATH": os.path.dirname(ccx) + os.pathsep + os.environ["PATH"]}, capture_output=True)
    return A, solvers.eigenvalues(str(w), "modal")
with ThreadPoolExecutor(4) as ex: RAW = dict(zip(("free", "held", "zone-held", "zone-knock"), ex.map(alone, ("free", "held", "zone-held", "zone-knock"))))
for n, (A, fn) in RAW.items():  # raw results of random and shock
    fi = R[n]["levels"]["fine"]; q = "combined peak" if "knock" in n else "RMS (1 sigma)"; vm = A[f"von Mises MPa [{q}]"]; left = A.get("left out of the verdict", np.zeros(len(vm))) > 0; k = J[n].get("sigma", 1); pre = A.get("von Mises MPa [preload]", 0 * vm)
    cond(f"{n}: raw .vtu: the peak of results.json", near(k * float(vm.max()) + float(pre.max()), ((R[n]["sf"] or {}).get("stress_all_MPa") or J[n]["stress_MPa"]), 0.5), (k, float(vm.max()), float(pre.max()), J[n]))
    cond(f"{n}: raw .vtu: the preload and the nodes left out", ("displacement mm [preload]" in A) == ("preload" in fi) and ("preload" not in fi or near(float(pre[~left].max()), fi["preload"]["mises_max"], 0.01) and near(float(np.linalg.norm(A["displacement mm [preload]"], axis=1).max()), fi["preload"]["u_max"], 0.01))
         and left.any() == ("zone" in n) and (not left.any() or float(A["Points"][left, 0].max()) <= 21 < float(A["Points"][~left, 0].min())), sorted(A))
    cond(f"{n}: raw .inp solves on its own to the same natural frequencies", len(fn) == len(fi["modes"]) and all(near(a, m["f_Hz"], 0.01) for a, m in zip(fn, fi["modes"])), fn)
cond("without a preload no support forces", not R["free"]["levels"]["fine"].get("reactions"), R["free"]["levels"]["fine"].get("reactions"))
for n in ("held", "held-need5", "wave-held", "knock-held"): cond(f"{n}: its results belong to its setup", server.results_mismatch(TMP / n) is None, server.results_mismatch(TMP / n))
x = json.loads(json.dumps(R["need5"])); x["sf"]["stress_MPa"] /= 3; cond("a stress that does not belong to the run is still found", server.consistency(x) and (note(x) is None or "Untrusted" in note(x)), (server.consistency(x), note(x)))
x = json.loads(json.dumps(R["need5"])); x["levels"]["fine"].pop("judged", None); cond("a result from before the engine wrote it is no mismatch", server.consistency(x) is None and "Untrusted" not in (note(x) or ""), (server.consistency(x), note(x)))
print("all passed" if not bad else f"{len(bad)} FAILED: {bad}"); shutil.rmtree(TMP, ignore_errors=True); sys.exit(1 if bad else 0)
