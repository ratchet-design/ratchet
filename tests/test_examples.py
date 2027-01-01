"""The examples to start from: they are the reference cases (no drift), the route makes a part of each, and the report shows the textbook answer until the part is changed.
python tests/test_examples.py            (solving each one: python tests/test_examples.py solve [name ...], about 5 minutes)"""
import json, os, shutil, subprocess, sys, tempfile, threading, urllib.error, urllib.request
from pathlib import Path
from testkit import FAIL, ok as check

T = Path(tempfile.mkdtemp())
for k in ("RATCHET_UNITS", "RATCHET_COMPANY", "RATCHET_AUTHOR"): os.environ.pop(k, None)
os.environ["RATCHET_HOME"] = str(T / "home"); os.environ["PARTS_DIR"] = str(T / "parts"); os.environ["RATCHET_EXTERNAL_SOLVER"] = "off"
APP = Path(__file__).resolve().parent.parent; REF = APP / "tests" / "reference"
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import server as con
import examples, report


def rj(p): return json.loads(p.read_text(encoding="utf-8"))


NAMES = [x["name"] for x in examples.listing()][1:]
LIMIT = {"plate-hole-fatigue": 5, "post-on-bolts": 1, "cast-iron-bar": 1, "two-metal-bar": 1}  # percent; the reference cases say their own, and a mesh of a hole is allowed what parts/plate-hole-fatigue-01 allows


def solve(names):
    """Each example solved once by the engine; its answers against the textbook, read as the report reads them."""
    for n in names or NAMES:
        pd = T / "parts" / n; shutil.copytree(examples.HERE / n, pd)
        cmd = [sys.executable, "frame.py", str(pd)] if rj(pd / "setup.json")["analysis"] == "frame" else [sys.executable, "engine.py", str(pd), "full"]
        r = subprocess.run(cmd, cwd=APP, capture_output=True, text=True, encoding="utf-8", errors="replace")
        block = report.known(report.Ctx(pd, "mm")) if (pd / "results.json").is_file() else None
        ref = examples.load(n).get("reference"); tol = max(e["tol_pct"] for e in rj(REF / ref / "case.json")["expected"]) if ref else LIMIT[n]
        ok = r.returncode == 0 and block and len(block["rows"]) == len(examples.load(n)["answers"]) and all(float(x[3].removeprefix("under ")[:-1]) <= tol for x in block["rows"])
        check(f"solve {n}", ok, (r.stdout + r.stderr)[-700:] if not block else (r.returncode, r.stdout[-500:]))
        for x in (block or {"rows": []})["rows"]: print("   ", " | ".join(x), flush=True)


if sys.argv[1:2] == ["solve"]:
    solve(sys.argv[2:]); print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(bool(FAIL))

# ---- the files: every example is its reference case, the text is two lines, the answers are the case's
for n in NAMES:
    d, ex, su = examples.HERE / n, examples.load(n), rj(examples.HERE / n / "setup.json")
    bad = [] if ex["name"] == n and len(ex["text"]) == 2 and max(map(len, ex["text"])) <= 130 and ex["analysis"] == su["analysis"] else ["text"]
    if ref := ex.get("reference"):
        case, rs = rj(REF / ref / "case.json"), rj(REF / ref / "setup.json"); want = {json.dumps(e["at"]): e["value"] for e in case["expected"]}
        bad += [k for k in rs if (su.get(k) != rs[k] if k not in ("probes", "regions") else any(su[k].get(j) != v for j, v in rs[k].items()))]
        bad += [k for k in su if k not in rs and k not in ("criteria", "convergence")]
        bad += [a["what"] for a in ex["answers"] if abs(a["value"] / want[json.dumps(a["at"])] - 1) > 1e-5]
        if (d / "cad" / "part.py").read_text(encoding="utf-8") != (REF / ref / "cad" / "part.py").read_text(encoding="utf-8"): bad.append("cad/part.py")
        if sorted(case.get("mating") or {}) != sorted(m["step"] for m in su.get("mating_parts") or []) or any(not (d / s).is_file() for s in case.get("mating") or {}): bad.append("mating parts")
    check(f"files {n}", not bad, bad)

# ---- a named metal has the values of the library, in the examples and in the parts and models that ship as designs (the other parts/ are the engine's own cases)
import harness, materials
SHOWN = [(n, examples.load(n)["material"], rj(examples.HERE / n / "setup.json")) for n in NAMES] + [(p.parent.name, "", rj(p)) for p in sorted((APP / "parts").glob("loop-f-*/setup.json"))]
SHOWN += [(p.name, "", rj(p)) for p in sorted((APP / "live_stress" / "models").glob("*.setup.json"))] + [(n, "", x["setup"]) for n, x in harness.GOLD_EXAMPLES.items()]
for n, text, su in SHOWN:
    bad = []
    for m in [su["material"]] + [b["material"] for b in su.get("mating_parts") or [] if b.get("material")]:
        key = materials.resolve(m.get("name") or "") or next((k for k in ("A36", "6061-T6") if k in text), None)
        for k in ("E_MPa", "nu", "yield_MPa", "Sut_MPa", "density_t_mm3") if key else ():
            if k in m and m[k] != materials.MATERIALS[key][k] and not (k == "nu" and "Poisson's ratio %g as in the textbook" % m[k] in text): bad.append((key, k, m[k], materials.MATERIALS[key][k]))
    check(f"material of {n}", not bad, bad)

# ---- the routes
con.log = lambda *a: None; con.PARTS = (T / "parts").resolve(); con.PARTS.mkdir(); built = []; con.export_step = built.append
srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"


def ask(path, method="GET"):
    req = urllib.request.Request(BASE + path, method=method, data=b"{}" if method == "POST" else None, headers={"Origin": BASE})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())


code, rows = ask("/api/examples")
check("the list: the rocker arm first, then one per analysis", code == 200 and [x["name"] for x in rows] == ["rocker-arm"] + NAMES and all(set(x) == {"name", "title", "text", "analysis", "answers", "source"} for x in rows), rows)
check("the list covers every analysis of the contract", {x["analysis"] for x in rows} >= {"static", "modal", "buckle", "thermal", "thermal_stress", "harmonic", "random", "shock", "frame"}, {x["analysis"] for x in rows})
got = [ask(f"/api/examples/{n}", "POST") for n in NAMES]
check("each becomes a part, and its STEP is built", got == [(201, {"part": n}) for n in NAMES] and built == NAMES, got)
check("the part has its setup, shape and answer", all((con.PARTS / n / f).is_file() for n in NAMES for f in ("setup.json", "cad/part.py", "example.json", "brief.json")))
check("a second one gets its own name", (r := ask("/api/examples/cooling-fin", "POST"))[0] == 201 and r[1]["part"] not in NAMES and (con.PARTS / r[1]["part"] / "setup.json").is_file(), r)
late = {n: vars(con).pop(n) for n in ("areas", "cadlink", "estimate", "joints", "report", "studio")}; con.export_step = lambda n: built.append(con.studio)  # a console that has just opened its port
r = ask("/api/examples/cooling-fin", "POST"); check("one opened right after the start has what draws its shape", r[0] == 201 and built[-1] is late["studio"], r)
vars(con).update(late); con.export_step = built.append
check("an unknown example is a 404", ask("/api/examples/nope", "POST")[0] == 404)

# ---- the textbook answer beside the result, and only while the part is the example
P = con.PARTS / "bolted-joint"; su = rj(P / "setup.json")
(P / "results.json").write_text(json.dumps({"levels": {"fine": {"connections": {"B1": {"static": {"axial_N": 3009.0}}, "C1": {"static": {"normal_N": 950.0}}}}}}), encoding="utf-8")
b = report.known(report.Ctx(P, "mm"))
check("textbook, this run, apart", b and [x[1:] for x in b["rows"]] == [["2,950 N", "3,009 N", "2%"], ["950 N", "950 N", "under 0.01%"]], b)
su["mesh"] = {"size_mm": 1}; (P / "setup.json").write_text(json.dumps(su), encoding="utf-8")
check("a finer mesh keeps it", report.known(report.Ctx(P, "mm")))
su["loads"][0]["vector"] = [0, 0, 1000]; (P / "setup.json").write_text(json.dumps(su), encoding="utf-8")
check("another load drops it", report.known(report.Ctx(P, "mm")) is None)

srv.shutdown(); shutil.rmtree(T, ignore_errors=True)
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(bool(FAIL))
