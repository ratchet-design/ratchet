"""The real Onshape test: one run after the sign-in checks everything that was only tested against stand-ins.
1. Sign in, make API keys (bridge-onshape/README.md, "API keys", read, write and delete) and set ONSHAPE_ACCESS_KEY and ONSHAPE_SECRET_KEY in the shell.
2. From the repository folder: pixi run python tests/test_onshape.py [--public] [--all] [--keep] [part name ...]
It makes its own documents and moves them to Onshape's trash at the end (--keep leaves them); no other document is opened. --public makes them public: a free
account may have no private ones. link: a Part Studio is taken into the console, a variable and a configuration value are changed, the volumes must be right.
rebuild: export.py's push.py builds the parts of test_freecad.py (one per kind of feature; --all takes every part) and each must match within 0.1 %.
About 40 calls for the link and 12 to 25 for each part; a free account has 2,500 a year. Without keys it says SKIP."""
import base64, http.client, json, os, re, shutil, socket, subprocess, sys, tempfile, threading, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
AK, SK = os.environ.get("ONSHAPE_ACCESS_KEY", ""), os.environ.get("ONSHAPE_SECRET_KEY", "")
if __name__ == "__main__" and not (AK and SK):
    print("SKIP: ONSHAPE_ACCESS_KEY and ONSHAPE_SECRET_KEY are not set, so nothing was checked against Onshape"); sys.exit(0)
BASE = os.environ.setdefault("ONSHAPE_BASE_URL", "https://cad.onshape.com").rstrip("/")
TMP = Path(tempfile.mkdtemp(prefix="onshape-")); PARTS = TMP / "parts"; PARTS.mkdir()
with socket.socket() as _s: _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), PORT=str(PORT), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_NO_UPDATE_CHECK="1")
os.environ.pop("ENGINE_LOCK_HELD", None); os.environ.pop("ONSHAPE_URL", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import cadlink, testkit
from testkit import FAIL, ok
import server as con
from test_freecad import OWN, differences, extrude, make_own, rect, sketch, XY

ONE_EACH = ("own-through-all-both", "own-nested-loops", "own-extrude-both", "own-revolve", "own-fillet", "own-chamfer", "own-mirror-of-pattern", "own-spline", "own-import-base")
DOCS = []

near = lambda a, b: isinstance(a, (int, float)) and abs(a / b - 1) < 1e-3


def api(method, path, body=None):
    q = urllib.request.Request(BASE + path, None if body is None else json.dumps(body).encode(), method=method, headers={
        "Authorization": "Basic " + base64.b64encode(f"{AK}:{SK}".encode()).decode(), "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(q, timeout=120) as r: return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e: raise RuntimeError(f"{method} {path}: HTTP {e.code} {e.read()[:400].decode('utf-8', 'replace')}") from None


def page(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=400)
    c.request(method, path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{PORT}"})
    r = c.getresponse(); b = r.read(); c.close()
    return r.status, json.loads(b)


def studio(public):
    """The address of a new Part Studio: a 40 x 20 mm block, Length + Thk long. Length is a configuration value (60 mm), Thk a variable (10 mm)."""
    doc = api("POST", "/api/v9/documents", {"name": "Ratchet link test", "isPublic": public}); d, w = doc["id"], doc["defaultWorkspace"]["id"]; DOCS.append(d)
    e = api("GET", f"/api/v9/documents/d/{d}/w/{w}/elements?elementType=PARTSTUDIO")[0]["id"]; at = f"/d/{d}/w/{w}/e/{e}"
    c = api("GET", f"/api/v9/elements{at}/configuration")
    c.update(btType="BTConfigurationUpdateCall-2933", configurationParameters=[{"btType": "BTMConfigurationParameterQuantity-1826", "parameterId": "Len", "parameterName": "Len", "quantityType": "LENGTH",
             "rangeAndDefault": {"btType": "BTQuantityRange-181", "units": "millimeter", "defaultValue": 60, "minValue": 20, "maxValue": 200}}])
    api("POST", f"/api/v9/elements{at}/configuration", c)
    b = make_own("link-block", [sketch("sk", XY, rect(0, 0, 40, 20)), extrude("block", "sk", depth=70)], str(TMP)); r = testkit.run("export.py", b, "onshape")
    feats = json.load(open(os.path.join(b, "export", "onshape", "features.json"), encoding="utf-8"))["features"]; assert r.returncode == 0, r.stdout + r.stderr
    var = {"btType": "BTMFeature-134", "featureType": "assignVariable", "name": "Thk", "parameters": [{"btType": "BTMParameterString-149", "parameterId": "name", "value": "Thk"},
           {"btType": "BTMParameterQuantity-147", "parameterId": "value", "expression": "10 mm"}]}
    ids = {}
    for key, f in [("Thk", var)] + [(x["key"], x["feature"]) for x in feats]:
        s = re.sub(r"@([A-Za-z0-9_]+)", lambda m: ids[m[1]], json.dumps(f)).replace('"70 mm"', '"#Len + #Thk"')
        r = api("POST", f"/api/v9/partstudios{at}/features", {"btType": "BTFeatureDefinitionCall-1406", "feature": json.loads(s)}); st = (r.get("featureState") or {}).get("featureStatus")
        ok(f"feature {key} is accepted", st == "OK", json.dumps(r.get("featureState"))[:300]); ids[key] = r["feature"]["featureId"]
    return f"{BASE}/documents{at.replace('/d/', '/', 1)}"


def link(public):
    url = studio(public); print("     " + url)
    con_server = con.Server(("127.0.0.1", PORT), con.H); threading.Thread(target=con_server.serve_forever, daemon=True).start()
    s, b = con.create_part({"part": "block", "title": "Block", "objective": "Link test", "sf_required": "2"}, []); assert s == 201, b
    U = "/api/parts/block/cad"; vals = lambda b: {d["name"]: (d["value"], d["unit"]) for d in b["link"]["dims"]}
    s, b = page("POST", U + "/take", {"cad": "onshape", "url": url})
    if not ok("the Part Studio is taken in with the right volume", s == 200 and near(b["volume_mm3"], 56000), b): return
    ok("its dimensions, in mm (the variable's shape and the unit words of a configuration)", vals(b) == {"Len": (60, "mm"), "Thk": (10, "mm")}, vals(b))
    s, b = page("POST", U + "/dims", {"params": {"Thk": 20}}); ok("a changed variable comes back with the right volume", s == 200 and near(b["volume_mm3"], 64000), b)
    s, b = page("POST", U + "/dims", {"params": {"Len": 80}}); ok("a configuration value reaches the export (<number>+<unit>)", s == 200 and near(b["volume_mm3"], 80000), b)
    s, b = page("POST", U + "/dims", {"params": {"Thk": -200}}); ok("a rebuild with errors is said, and the old value is back", s == 422 and vals(page("GET", U)[1])["Thk"] == (20, "mm"), (s, b))
    a = cadlink.bridge("onshape", "block")[0].tool("get_active_part", url=url)
    ok("mass properties are in m3", near(a.get("volume_mm3"), 64000), a); size = a["bbox_mm"] and [h - l for l, h in zip(a["bbox_mm"]["min"], a["bbox_mm"]["max"])]
    ok("the bounding box is in metres (it is not tight)", size and all(0.99 < x / y < 1.3 for x, y in zip(size, (40, 20, 80))), size)


def rebuild(names, public):
    for n in names:
        d = make_own(n, OWN[n], str(TMP)) if n in OWN else str(testkit.copy_part(n, str(TMP))); r = testkit.run("export.py", d, "onshape"); out = os.path.join(d, "export", "onshape")
        if not os.path.exists(os.path.join(out, "push.py")): ok(f"rebuild {n}", False, (r.stdout + r.stderr)[-300:]); continue
        p = subprocess.run([sys.executable, os.path.join(out, "push.py")], capture_output=True, text=True, timeout=1200, env={**os.environ, "ONSHAPE_PUBLIC": "1" if public else ""})
        DOCS.extend(re.findall(r"^document \S+/documents/([0-9a-f]{24})", p.stdout, re.M))
        got = os.path.join(out, "rebuilt.step")
        if p.returncode == 2 or not os.path.exists(got): ok(f"rebuild {n}", False, (p.stdout + p.stderr).strip()[-500:]); continue
        dv, bad = differences(got, os.path.join(d, "cad", "part.step")); ok(f"rebuild {n} ({dv:+.4f} % volume)", not bad, bad)


if __name__ == "__main__":
    flags = {a for a in sys.argv[1:] if a.startswith("--")}; only = [a for a in sys.argv[1:] if a not in flags]
    repo = sorted(p.parent.parent.name for p in (HERE / "parts").glob("*/cad/features.json"))
    try:
        if not only: link("--public" in flags)
        rebuild(only or (repo + list(OWN) if "--all" in flags else ONE_EACH), "--public" in flags)
    except Exception as ex:  # an API error: said, and the documents are still cleaned up
        ok("the run", False, ex)
    finally:
        cadlink.close_all()
        for d in DOCS:
            if "--keep" in flags: print(f"kept: {BASE}/documents/{d}"); continue
            try: api("DELETE", f"/api/v9/documents/{d}")
            except RuntimeError as ex: print(f"note: delete {BASE}/documents/{d} yourself ({ex})")
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{'FAILED' if FAIL else 'ok'}: {len(FAIL)} failure(s)"); sys.exit(bool(FAIL))
