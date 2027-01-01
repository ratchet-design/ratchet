"""about: the version, the parts' licences and sources; the problem report keeps the error lines of the logs and takes out
paths, the user, part names, the names a setup gives, quoted text and numbers."""
import json, os, sys, tempfile, threading, urllib.request
from pathlib import Path
from testkit import FAIL, ok as check

T = Path(tempfile.mkdtemp()); os.environ["RATCHET_HOME"] = str(T / "home"); os.environ["PARTS_DIR"] = str(T / "parts"); os.environ["ENGINE_LOCK"] = str(T / "engine.lock")
os.environ["RATCHET_COMPANY"], os.environ["RATCHET_AUTHOR"] = "Zorblax Widgets", "Quentin Marsh"
APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import server as con
import about, contract

con.log = lambda *a: None
srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()


def get(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}{path}", timeout=60) as r: return json.loads(r.read())


r = get("/api/about")
parts = {p["name"]: p for p in r["parts"]}
check("version, licence and source", r["version"] == contract.version() and r["licence"] == "GPL-3.0-or-later" and r["source"].startswith("https://"), r)
check("every part has a licence and its source", len(parts) > 15 and all(p["licence"] and p["source"] for p in parts.values()), parts)
check("versions are read", all(parts[n]["version"] for n in ("CalculiX", "Gmsh", "build123d", "OCP (cadquery-ocp)", "Python", "NumPy", "MCP Python SDK")), parts)
check("a problem report before anything ran", "No errors or warnings" in get("/api/problem-report")["text"])

pd = T / "parts" / "secret-rotor-7"; (pd / ".mcp").mkdir(parents=True)
(pd / "brief.json").write_text(json.dumps({"title": "Turbine disc for Acme", "objective": "hold 40 kN"}))
(pd / "setup.json").write_text(json.dumps({"regions": {"BoltFace": {}, "L": {}}, "probes": {"rim_stress": {}}, "bcs": [{"name": "HubFix"}], "material": {"name": "Inconel-X"}}))
(T / "home" / "logs").mkdir(parents=True, exist_ok=True)
me = Path.home().name
(T / "home" / "logs" / "ratchet.log").write_text(f"""Ratchet is running.
GET /parts/secret-rotor-7 200
Traceback (most recent call last):
  File "{APP / 'console' / 'server.py'}", line 812, in do_GET
    title = data['Turbine disc for Acme']
  File "{pd / 'cad' / 'part.py'}", line 3, in secret_helper
    radius = 123.456
KeyError: 'BoltFace'
ValueError: cannot read C:\\Users\\{me}\\Documents\\Acme drawing 12.step at 44.5 mm
OSError: [Errno 2] No such file or directory: '/home/{me}/RatchetDesign/parts/secret-rotor-7/x'
""")
(pd / ".mcp" / "engine.out").write_text("""[fea] coarse: 3370 nodes
[check] WARNING: criteria rim_stress on region BoltFace near HubFix is 512.7 MPa in Inconel-X for Turbine disc for Acme, ask jane@acme.example
ERROR: region L holds no nodes of secret-rotor-7
WARNING: report for Zorblax Widgets by Quentin Marsh
""")
text = get("/api/problem-report")["text"]
bad = [w for w in ("secret", "rotor", "Acme", "Turbine", "BoltFace", "HubFix", "rim_stress", "Inconel", "jane", me, "Documents", "drawing", "512", "44.5", "123", "3370", "title = data", "radius", "region L ", "Zorblax", "Quentin") if w.lower() in text.lower()]
check("nothing private is in it", not bad, (bad, text))
check("the frames of Ratchet stay", 'File "server.py", line 812, in do_GET' in text and "File <other>" in text and "Traceback (most recent call last):" in text, text)
check("the errors stay, as words", "KeyError: '...'" in text and "ValueError: cannot read <path>" in text and "OSError:" in text and "[check] WARNING: criteria <name> on region <name>" in text and "ERROR: region <name> holds no nodes of <name>" in text, text)
check("version and system", text.startswith(f"Ratchet {contract.version()}") and "CalculiX" in text and "processors" in text, text)

sys.exit(bool(FAIL))
