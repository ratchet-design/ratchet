"""The console's CAD links (cadlink.py) without a CAD program. Run from the repository folder: pixi run python tests/test_cadlink.py
SOLIDWORKS is a stand-in bridge with the answers of bridge/server.js. Onshape is the real bridge-onshape/server.js against a stand-in web server that
answers in the shapes of Onshape's published API (the pages are named in the header of that file). The geometry is built for real, so volumes are real."""
import http.client, subprocess, json, os, re, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from testkit import FAIL, free_port, ok

HERE = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="cadlink-test-")); PARTS = TMP / "parts"; PARTS.mkdir()


PORT, ONSHAPE = free_port(), free_port()
D, W, E = "d" * 24, "a" * 24, "e" * 24
os.environ.update(PARTS_DIR=str(PARTS), DATA_HOME=str(TMP), PORT=str(PORT), ENGINE_LOCK=str(TMP / "engine.lock"), RATCHET_NO_UPDATE_CHECK="1", ONSHAPE_BASE_URL=f"http://127.0.0.1:{ONSHAPE}",
                  BRIDGE_TEST_FAST_POLL="1", ONSHAPE_POLL_MS="30", ONSHAPE_ACCESS_KEY="test-access", ONSHAPE_SECRET_KEY="test-secret", ONSHAPE_URL=f"https://cad.onshape.com/documents/{D}/w/{W}/e/{E}")
os.environ.pop("ENGINE_LOCK_HELD", None)
sys.path[:0] = [str(HERE), str(HERE / "console")]
import oskit  # noqa: F401
import cadlink, events
import server as con



def req(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    c.request(method, path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{PORT}"})
    r = c.getresponse(); b = r.read(); c.close()
    return r.status, json.loads(b)


# ---------------------------------------------------------------- the stand-ins
BLOCK = (HERE / "console" / "static" / "sample-block.step").read_text()  # 200 x 20 x 10 mm
def block(length, thick):
    """The sample block with another length and thickness, as STEP."""
    k = (length / 200, 1, thick / 10)
    return re.sub(r"(CARTESIAN_POINT\('',\()([^,()]+),([^,()]+),([^,()]+)\)", lambda m: m[1] + ",".join(f"{float(m[i + 2]) * k[i]:.6f}" for i in range(3)) + ")", BLOCK).encode()


MODEL = TMP / "sw.json"  # what the stand-in SOLIDWORKS has open
BRIDGE = r"""
const fs = require('node:fs'), F = process.argv[2], BLOCK = fs.readFileSync(process.argv[3], 'utf8');
const read = () => JSON.parse(fs.readFileSync(F)), text = (s, isError = false) => ({ content: [{ type: 'text', text: typeof s === 'string' ? s : JSON.stringify(s) }], isError });
const step = (L, T) => L === 333 ? 'ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n' : BLOCK.replace(/(CARTESIAN_POINT\('',\()([^,()]+),([^,()]+),([^,()]+)\)/g, (m, h, x, y, z) => `${h}${(x * L / 200).toFixed(6)},${y},${(z * T / 10).toFixed(6)})`);
async function run(name, a) {
  const m = read(); m.calls.push([name, a.name, a.value].filter((x) => x !== undefined)); fs.writeFileSync(F, JSON.stringify(m));
  if (!m.running) return text('SOLIDWORKS is not running. Open your part in SOLIDWORKS and retry.', true);
  if (a.document && a.document !== m.path) return text(`Another part is in front in SOLIDWORKS (${m.path}).`, true);
  const v = m.dims, shape = { volume_mm3: v['D1@Bar'] * v['D2@Bar'] * 20, center_mm: [v['D1@Bar'] / 2 + (m.hole || 0) / 100, 0, 0], inertia_mm2: [100, 200, 300] };
  if (name === 'get_active_part') return text({ name: 'Bar', path: m.path, volume_mm3: shape.volume_mm3, shape });
  if (name === 'list_dimensions') return text({ dimensions: [...Object.keys(v).map((n) => ({ name: n, value: v[n], unit: 'mm', driven: false })), { name: 'RD1@Half', value: v['D1@Bar'] / 2, unit: 'mm', driven: true }] });
  if (name === 'set_dimension') { const old = v[a.name]; v[a.name] = a.value; fs.writeFileSync(F, JSON.stringify(m)); const bad = a.value > 500 ? ['Boss-Extrude1 (error 1)'] : []; return text({ name: a.name, old, new: a.value, unit: 'mm', rebuilt: !bad.length, rebuild_errors: bad, errors_before: [] }); }
  const r = await fetch(a.put_url, { method: 'PUT', body: step(v['D1@Bar'], v['D2@Bar']) });
  return r.ok ? text({ uploaded: true, part: 'Bar', document: m.path, shape }) : text('refused', true);
}
require('node:readline').createInterface({ input: process.stdin }).on('line', async (l) => { const m = JSON.parse(l); process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: m.id, result: await run(m.params.name, m.params.arguments) }) + '\n'); });
"""


def sw(**k):
    m = {**json.loads(MODEL.read_text()), **k} if MODEL.exists() else k; MODEL.write_text(json.dumps(m)); return m


OS = {"thick": "10 mm", "length_m": 0.2, "log": []}
class Onshape(BaseHTTPRequestHandler):
    def reply(self, d, code=200):
        b = d if isinstance(d, bytes) else json.dumps(d).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        p = self.path; quantity = lambda i, x: {"btType": "BTMParameterQuantity-147", "parameterId": i, "expression": x, "isInteger": False, "units": "", "value": 0.0}
        var = lambda n, x: {"btType": "BTMFeature-134", "featureType": "assignVariable", "featureId": "F" + n, "name": "#" + n, "parameters": [{"btType": "BTMParameterString-149", "parameterId": "name", "value": n}, quantity("value", x)]}
        if "/configuration" in p:
            return self.reply({"btType": "BTConfigurationResponse-2019", "currentConfiguration": [], "configurationParameters": [{"btType": "BTMConfigurationParameterQuantity-1826", "parameterId": "Len", "parameterName": "Length", "parameterType": "QUANTITY",
                               "quantityType": "LENGTH", "rangeAndDefault": {"btType": "BTQuantityRange-181", "units": "meter", "defaultValue": 0.2, "minValue": 0.05, "maxValue": 0.5}}]})
        if "/features" in p: return self.reply({"btType": "BTFeatureListResponse-2457", "features": [var("thick", OS["thick"]), var("twice", "#thick * 2")], "isComplete": True})
        if "/translations/" in p: return self.reply({"id": "T1", "requestState": "DONE", "resultExternalDataIds": ["X1"]})
        if "/externaldata/X1" in p: return self.reply(block(OS["length_m"] * 1000, float(OS["thick"].split()[0])))
        if "/elements?" in p: return self.reply([{"id": E, "name": "Part Studio 1"}])
        self.reply({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); OS["log"].append((self.path, body))
        if "/features/featureid/" in self.path:
            OS["thick"] = body["feature"]["parameters"][1]["expression"]
            return self.reply({"btType": "BTFeatureDefinitionResponse-1617", "featureState": {"btType": "BTFeatureState-1688", "featureStatus": "ERROR" if OS["thick"] == "99 mm" else "OK", "inactive": False}})
        m = re.fullmatch(r"Len=([\d.]+)\+meter", body.get("configuration", "")); OS["length_m"] = float(m[1]) if m else 0.2
        self.reply({"id": "T1", "requestState": "ACTIVE"})
    def log_message(self, *a): pass


# ---------------------------------------------------------------- the tests
GEOMETRY = [f for f in cadlink.GEOMETRY if not f.startswith(".console")]
def files(pd): return {f: (pd / f).read_bytes() for f in GEOMETRY if (pd / f).is_file()}
def vals(b): return {d["name"]: d["value"] for d in b["link"]["dims"]}
def new_part(name):
    s, b = con.create_part({"part": name, "title": name, "objective": "A bar", "sf_required": "2"}, []); assert s == 201, b
    return PARTS / name, f"/api/parts/{name}/cad"


def solidworks():
    sw(running=False, path="C:\\tmp\\Bar.SLDPRT", dims={"D1@Bar": 200, "D2@Bar": 10}, calls=[]); pd, U = new_part("bar")
    s, b = req("GET", "/api/cad"); ok("a closed SOLIDWORKS is said, Onshape is there", s == 200 and [(l["cad"], l["connected"]) for l in b["links"]] == [("solidworks", False), ("onshape", True)] and "not running" in b["links"][0]["message"], b)
    s, b = req("POST", U + "/take", {"cad": "solidworks"}); ok("take in from a closed SOLIDWORKS: its message, no part", s == 422 and "not running" in b["error"] and not files(pd), (s, b))
    sw(running=True); s, b = req("GET", "/api/cad"); ok("the open part is named", {**b["links"][0]["open"], "shape": 0} == {"name": "Bar", "document": "C:\\tmp\\Bar.SLDPRT", "volume_mm3": 40000, "shape": 0}, b)
    s, b = req("POST", U + "/dims", {"params": {"D1@Bar": 100}}); ok("no link yet: said", s == 422 and "Take it in first" in b["error"], b)
    s, b = req("POST", U + "/take", {"cad": "solidworks"}); ok("taken in with the right volume", s == 200 and abs(b["volume_mm3"] - 40000) < 1, b)
    ok("its dimensions: name, value, unit, and the calculated one cannot be set", vals(b) == {"D1@Bar": 200, "D2@Bar": 10, "RD1@Half": 100} and [d["settable"] for d in b["link"]["dims"]] == [True, True, False], b)
    t = time.time(); s, b = req("POST", U + "/dims", {"params": {"D1@Bar": 150}}); print(f"     a change, stand-in bridge: {time.time() - t:.1f} s")
    ok("a changed dimension comes back with the right volume", s == 200 and abs(b["volume_mm3"] - 30000) < 1 and vals(b) == {"D1@Bar": 150, "D2@Bar": 10, "RD1@Half": 75}, b)
    def moved():  # what the page says (studio/cad.js), without a browser
        js = "const [o, l, p] = JSON.parse(process.argv[1]), S = { b: { props: p } }, inFront = () => o, link = () => l;" + "\n".join(x for x in (HERE / "console/static/studio/cad.js").read_text(encoding="utf-8").splitlines() if x.startswith(("const far", "const moved"))) + "\n; console.log(moved())"
        o = req("GET", "/api/cad")[1]["links"][0]["open"]; return subprocess.run(["node", "-e", js, json.dumps([o, req("GET", U)[1]["link"], con.rj(pd / "cad" / "props.json")])], capture_output=True, text=True).stdout.strip()
    one = moved(); sw(hole=5); two = moved(); sw(hole=0); ok("a hole moved in SOLIDWORKS, with the same volume, is another shape", (one, two, moved()) == ("false", "true", "false"), (one, two))
    H = events.history(pd); ok("both are the user's events, in words", [(e["who"], e["what"]) for e in H] == [("user", "Bar taken in from SOLIDWORKS"), ("user", "Changed in SOLIDWORKS: D1@Bar 200 to 150 mm")], H)

    good, n = files(pd), len(H)
    for what, P, says in (("a wrong name", {"D9@Bar": 5}, "no dimension named D9@Bar"), ("a calculated dimension", {"RD1@Half": 5}, "cannot be set"), ("text", {"D1@Bar": "5"}, "needs a number"),
                          ("a failed rebuild", {"D2@Bar": 12, "D1@Bar": 600}, "could not rebuild"), ("a STEP without a solid", {"D1@Bar": 333}, "did not build")):
        s, b = req("POST", U + "/dims", {"params": P}); m = sw()
        ok(f"{what}: said, and the last good part, SOLIDWORKS and the history stay", s == 422 and says in b["error"] and files(pd) == good and m["dims"] == {"D1@Bar": 150, "D2@Bar": 10} and len(events.history(pd)) == n and vals(req("GET", U)[1])["D1@Bar"] == 150, (s, b, m["dims"]))
    sw(path="C:\\tmp\\Other.SLDPRT"); s, b = req("POST", U + "/dims", {"params": {"D1@Bar": 100}}); ok("another part in front: refused", s == 422 and "Another part" in b["error"] and sw()["dims"]["D1@Bar"] == 150, b)
    sw(path="C:\\tmp\\Bar.SLDPRT", running=False); s, b = req("POST", U + "/dims", {"params": {"D1@Bar": 100}}); ok("SOLIDWORKS closed since: said, the part stays", s == 422 and "not running" in b["error"] and files(pd) == good, b)

    sw(running=True); s, b = req("POST", f"/api/parts/bar/undo", {}); con.STEP_JOBS["bar"].join(); s, b = req("GET", U)
    ok("Undo puts the shape and the shown values back, and says what SOLIDWORKS still has to follow", vals(b)["D1@Bar"] == 200 and b["link"]["behind"] == {"D1@Bar": 200} and abs(con.rj(pd / "cad" / "props.json")["volume_mm3"] - 40000) < 1, b)
    s, b = req("POST", U + "/dims", {"params": {"D2@Bar": 5}}); ok("the next change starts from the undone shape", s == 200 and abs(b["volume_mm3"] - 20000) < 1 and sw()["dims"] == {"D1@Bar": 200, "D2@Bar": 5} and not b["link"]["behind"], (b, sw()["dims"]))
    (pd / "inputs" / "part.step").write_bytes(block(80, 10)); s, b = req("GET", U); ok("another STEP file ends the link", s == 200 and b["link"] is None, b)

    n = {p.name for p in PARTS.iterdir()}; sw(running=False); s, b = req("POST", "/api/cad/new", {"cad": "solidworks"}); ok("a new part from a closed SOLIDWORKS: its message, no part", s == 422 and "not running" in b["error"] and {p.name for p in PARTS.iterdir()} == n, (s, b))
    sw(running=True, dims={"D1@Bar": 100, "D2@Bar": 10}); s, b = req("POST", "/api/cad/new", {"cad": "solidworks"}); ok("a new part takes the next free name, bar is there already", s == 201 and b["part"] not in n and b["part"].startswith("bar"), (s, b))
    p = b["part"]; con.STEP_JOBS[p].join(); s, b = req("GET", f"/api/parts/{p}"); ok("it has the title with a number, a Bar is there already, the shape and the link", b["title"] == "Bar (2)" and abs(b["props"]["volume_mm3"] - 20000) < 1 and b["cad"]["name"] == "Bar" and vals({"link": b["cad"]})["D1@Bar"] == 100, (b["title"], b["props"], b["cad"]))
    seen, over = [], threading.Event(); w = threading.Thread(target=lambda: [seen.append(req("GET", f"/api/parts/{p}")[1]["cad"] is not None) for _ in iter(lambda: over.wait(0.05), True)]); w.start()
    s, b = req("POST", f"/api/parts/{p}/cad/dims", {"params": {"D1@Bar": 120}}); over.set(); w.join(); ok("and takes a changed dimension at once", s == 200 and abs(b["volume_mm3"] - 24000) < 1, b)
    ok("it is linked all the time its new shape is built", len(seen) > 3 and all(seen), seen)


def onshape():
    pd, U = new_part("studio")
    s, b = req("POST", U + "/take", {"cad": "onshape", "url": "https://example.com/x"}); ok("a wrong Onshape address: said", s == 422 and "Not an Onshape element URL" in b["error"], b)
    s, b = req("POST", U + "/take", {"cad": "onshape"}); ok("a Part Studio taken in with the right volume", s == 200 and abs(b["volume_mm3"] - 40000) < 1 and vals(b) == {"Length": 200, "thick": 10, "twice": None} and b["link"]["name"] == "Part Studio 1", b)
    s, b = req("POST", U + "/dims", {"params": {"thick": 20}}); ok("a variable: right volume", s == 200 and abs(b["volume_mm3"] - 80000) < 1 and OS["thick"] == "20 mm", b)
    held, send = [], con.H.send; con.H.send = lambda h, *x, **k: (held.append(cadlink.lock("part", "studio").locked()), send(h, *x, **k))[1]
    req("POST", U + "/dims", {"params": {"nope": 1}}); con.H.send = send; ok("the part is free for the next change before the answer goes out", held == [False], held)
    good = files(pd); s, b = req("POST", U + "/dims", {"params": {"thick": 99}}); ok("a rebuild with errors: the old value is back, the part stays", s == 422 and "ERROR" in b["error"] and OS["thick"] == "20 mm" and files(pd) == good, b)
    s, b = req("POST", U + "/dims", {"params": {"Length": 900}}); ok("outside the configuration's range: said", s == 422 and "outside the allowed range" in b["error"], b)
    s, b = req("POST", U + "/dims", {"params": {"Length": 100}}); p, sent = OS["log"][-1]
    ok("a configuration value: right volume, sent where Onshape takes one", s == 200 and abs(b["volume_mm3"] - 40000) < 1 and p.endswith("/translations") and sent["formatName"] == "STEP" and vals(b)["Length"] == 100, (b, p, sent))
    s, b = req("POST", "/api/cad/new", {"cad": "onshape"}); ok("a Part Studio as a new part", s == 201 and b["part"] == "part-studio-1", b)
    cadlink.close_all(); s, b = req("POST", U + "/dims", {"params": {"thick": 10}}); ok("a restarted bridge still knows the configuration value", s == 200 and abs(b["volume_mm3"] - 20000) < 1, b)


if __name__ == "__main__":
    (TMP / "bridge.js").write_text(BRIDGE, encoding="utf-8"); cadlink.SERVERS["solidworks"] = [str(TMP / "bridge.js"), str(MODEL), str(HERE / "console" / "static" / "sample-block.step")]
    for s in (con.Server(("127.0.0.1", PORT), con.H), ThreadingHTTPServer(("127.0.0.1", ONSHAPE), Onshape)): threading.Thread(target=s.serve_forever, daemon=True).start()
    only = sys.argv[1:]
    if only == ["serve"]:  # a console with both stand-ins for test_studio_make.py, until it is stopped
        sw(running=False, path="C:\\tmp\\Bar.SLDPRT", dims={"D1@Bar": 200, "D2@Bar": 10}, calls=[]); print(json.dumps({"url": f"http://127.0.0.1:{PORT}", "parts": str(PARTS), "model": str(MODEL)}), flush=True); threading.Event().wait()
    try:
        for f in (solidworks, onshape):
            if not only or f.__name__ in only: f()
    finally: cadlink.close_all()
    print(f"\n{'FAILED' if FAIL else 'ok'}: {len(FAIL)} failure(s)"); sys.exit(bool(FAIL))
