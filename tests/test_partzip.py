"""partzip: the zip a part gives comes back as a part; a zip with a bad path name, a link, a huge file, an unknown file, a damaged or formula
setup is refused in one sentence and leaves nothing behind; a script inside runs only after the page's click; Duplicate copies a part without its
runs and talk. The routes are asked over HTTP."""
import io, json, os, stat, sys, tempfile, threading, urllib.error, urllib.request, zipfile
from pathlib import Path
from testkit import FAIL, ok as check

T = Path(tempfile.mkdtemp()); os.environ["PARTS_DIR"] = str(T / "parts")
APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import server as con
import cadscript, contract, partzip

con.log = lambda *a: None
srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"


def post(path, data=b"{}", origin=True):
    req = urllib.request.Request(BASE + path, data=data, method="POST", headers={"Origin": BASE} if origin else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())


STEP = (APP / "console" / "static" / "sample-block.step").read_bytes()
SCRIPT = "from build123d import Box\nopen('ran.txt', 'w').write('ran')\npart = Box(1, 1, 1)\n"
pd = con.PARTS / "bracket"
for d in ("inputs", "cad", "pics", "export", "fea/fine", ".console", ".mcp", "questions"): (pd / d).mkdir(parents=True, exist_ok=True)
(pd / "brief.json").write_text(json.dumps({"part": "bracket", "title": "Bracket", "objective": "hold", "format": 2}))
(pd / "setup.json").write_text('{"material": {"name": "A36"}}')
(pd / "results.json").write_text('{"pass": true}')
(pd / "cad" / "part.py").write_text(SCRIPT)  # before the shape: a zip builds a part whose shape is older than its script, and here only the import may run it
(pd / "inputs" / "part.step").write_bytes(STEP); (pd / "export" / "part.step").write_bytes(STEP); (pd / "cad" / "part.step").write_bytes(STEP)
(pd / "pics" / "fine-sf.png").write_bytes(b"png"); (pd / "fea" / "fine" / "job.frd").write_text("x"); (pd / "questions" / "q-001.json").write_text("{}")

zipped = con.deliverable(pd)
code, r = post("/api/import", zipped)
new = con.PARTS / str(r.get("part"))
check("the part's own zip comes back as a part", code == 201 and r["part"] == "bracket-2" and r["script_held"], (code, r))
check("with its files and results", all((new / f).is_file() for f in ("setup.json", "results.json", "inputs/part.step", "cad/part.step", "pics/fine-sf.png")), sorted(new.rglob("*")))
check("its brief names the new part", json.loads((new / "brief.json").read_text())["part"] == "bracket-2")
check("its script is set aside, not under its name", not (new / "cad" / "part.py").exists() and (new / partzip.HELD).read_text() == SCRIPT)
check("a script cannot be allowed without the page's Origin", post("/api/parts/bracket-2/allow-script", origin=False)[0] == 403 and (new / partzip.HELD).is_file())
with urllib.request.urlopen(BASE + "/api/parts/bracket-2", timeout=60) as resp: B = json.loads(resp.read())
check("the page is told", B["script_held"] is True and B["newer"] is None, (B.get("script_held"), B.get("newer")))
con.STEP_JOBS["bracket-2"].join(200)
check("with the Origin but without the open page's key: refused", post("/api/parts/bracket-2/allow-script")[0] == 403 and (new / partzip.HELD).is_file())
import studio
studio._OPEN[str(new)] = {"keys": {"page-key"}, "lock": None}  # the page's event stream gave it this key
check("the click allows it", post("/api/parts/bracket-2/allow-script", b'{"page": "page-key"}')[0] == 200 and (new / "cad" / "part.py").read_text() == SCRIPT and not (new / partzip.HELD).exists())
t = con.STEP_JOBS.get("bracket-2")
if t: t.join(200)
check("its 3D view and faces are built from the STEP file", (new / "viz" / "cad.json").is_file() and len(json.loads((new / "cad" / "faces.json").read_text())) == 6, con.rj(new / ".console" / "step-export.json"))
check("nothing ran it", not list(con.PARTS.rglob("ran.txt")))
check("the result is no older than the shape after the import", con.geom_newer(new) is False)
STUBBED = {**{n.filename: zipfile.ZipFile(io.BytesIO(zipped)).read(n) for n in zipfile.ZipFile(io.BytesIO(zipped)).infolist()}, "bracket/cad/part.py": contract.STEP_STUB.encode()}


def make(files, mode=None, comp=zipfile.ZIP_DEFLATED):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", comp) as z:
        for name, data in files.items():
            i = zipfile.ZipInfo(name); i.compress_type = comp
            if mode and name in mode: i.external_attr = mode[name] << 16
            z.writestr(i, data)
    return b.getvalue()


code, r = post("/api/import", make(STUBBED))
check("an uploaded part's stand-in script is not held", code == 201 and r["script_held"] is False and (con.PARTS / r["part"] / "cad" / "part.py").is_file(), (code, r))

BRIEF = {"x/brief.json": b'{"part": "x"}'}
BAD = {
    "a path that climbs out": {**BRIEF, "x/../../evil.json": b"{}"}, "an absolute path": {**BRIEF, "/etc/evil": b"x"}, "a drive": {**BRIEF, "C:/evil": b"x"},
    "a backslash": {**BRIEF, "x/pics\\..\\a.png": b"x"}, "a device name": {**BRIEF, "x/pics/CON.png": b"x"}, "a trailing dot": {**BRIEF, "x/inputs./part.step": STEP},
    "two folders": {**BRIEF, "y/setup.json": b"{}"}, "no brief": {"x/setup.json": b"{}"}, "a module beside the script": {**BRIEF, "x/cad/runpy.py": b"x"},
    "a job folder": {**BRIEF, "x/.mcp/job.json": b"{}"}, "a log that says scripts may run": {**BRIEF, "x/events.jsonl": b"{}"}, "a damaged setup": {**BRIEF, "x/setup.json": b'{"material": '},
    "a formula in the setup": {**BRIEF, "x/setup.json": b'{"mesh": {"size_mm": "=1+1"}}'}, "a STEP that is none": {**BRIEF, "x/inputs/part.step": b"MZ"},
    "a huge file": {**BRIEF, "x/export/big.bin": bytes(partzip.MAX_FILE + 1)}, "a huge STEP": {**BRIEF, "x/inputs/part.step": STEP + bytes(con.MAX_UPLOAD)},
    "a damaged brief": {"x/brief.json": b"["}, "a newer part": {"x/brief.json": b'{"format": 9}'},
    # the shop copy export/x.step is renamed export/part.step, which Windows takes for export/PART.step: one sentence (here the formula's), not a 500
    "a shop copy beside PART.step": {**BRIEF, "x/export/PART.step": STEP, "x/export/x.step": STEP, "x/setup.json": b'{"mesh": {"size_mm": "=1"}}'},
}
before = sorted(p.name for p in con.PARTS.parent.iterdir()), sorted(p.name for p in con.PARTS.iterdir())
for name, files in BAD.items():
    code, r = post("/api/import", make(files))
    check(f"refused: {name}", code == 422 and r["error"].endswith(".") and "\n" not in r["error"], (code, r))
for name, z in (("a link", make({**BRIEF, "x/pics/a.png": b"/etc/passwd"}, mode={"x/pics/a.png": stat.S_IFLNK | 0o777})), ("not a zip", b"hello"), ("a cut zip", zipped[:len(zipped) // 2])):
    code, r = post("/api/import", z)
    check(f"refused: {name}", code == 422 and r["error"].endswith("."), (code, r))
lie = bytearray(make({**BRIEF, "x/export/big.bin": bytes(4 << 20)}))  # the central directory says 10 bytes, the data holds 4 MB
at = lie.rfind(b"PK\x01\x02"); lie[at + 24:at + 28] = (10).to_bytes(4, "little")
code, r = post("/api/import", bytes(lie))
check("refused: a zip that says its file is smaller than it is", code == 422 and r["error"].endswith("."), (code, r))
check("a refused zip leaves nothing", before == (sorted(p.name for p in con.PARTS.parent.iterdir()), sorted(p.name for p in con.PARTS.iterdir())))

e = cadscript.leave(pd, SCRIPT); cadscript.leave(pd, SCRIPT, confirm=e["id"])
code, r = post("/api/parts/bracket/duplicate")
dup = con.PARTS / str(r.get("part"))
check("duplicate makes bracket-copy", code == 201 and r["part"] == "bracket-copy", (code, r))
check("with files and results", all((dup / f).read_bytes() == (pd / f).read_bytes() for f in ("setup.json", "results.json", "inputs/part.step", "cad/part.py")))
check("without runs, questions and log", not any((dup / f).exists() for f in ("fea", ".mcp", "questions")) and "Duplicated" in (dup / "log.jsonl").read_text())
check("the AI's scripts may run for the part, not for its copy", cadscript.allowed(pd) and not cadscript.allowed(dup))
check("titled as a copy", json.loads((dup / "brief.json").read_text())["title"] == "Bracket (copy)")
count = len(list(con.PARTS.iterdir()))
code, r = post("/api/parts/bracket/like?name=bracket_v2.step&title=Bracket%20v2", b"no shape")
check("a new part from a file that is none: refused, nothing left behind", code == 400 and len(list(con.PARTS.iterdir())) == count, (code, r))
code, r = post("/api/parts/bracket/like?name=bracket_v2.step&title=Bracket%20v2", STEP.replace(b"ISO-10303-21;", b"ISO-10303-21;\n", 1))
new = con.PARTS / str(r.get("part"))
check("another shape with the setup of this part", code == 201 and r["part"] == "bracket-v2" and (new / "setup.json").read_bytes() == (pd / "setup.json").read_bytes() and json.loads((new / "brief.json").read_text())["title"] == "Bracket v2", (code, r))
check("without the old result and script", not (new / "results.json").exists() and (new / "cad" / "part.py").read_text() == contract.STEP_STUB and (pd / "cad" / "part.py").read_text() == SCRIPT and (pd / "results.json").exists())
con.STEP_JOBS[new.name].join(120)
srv.shutdown()
sys.exit(1 if FAIL else 0)
