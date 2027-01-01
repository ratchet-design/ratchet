"""Stdlib-only tests of the local single-user console. Run from the repository folder: pixi run python console/test_server.py
(or pixi run python -m pytest -q console/test_server.py)."""
import functools
import http.client
import http.server
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import contract  # noqa: E402
import oskit  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="console-test-"))
PARTS = TMP / "parts"
shutil.copytree(HERE / "fixtures", PARTS)


def reopen_cad_review(pd):
    """The shipped demo part is a finished example. These tests need a part with an open CAD review question, so they change their own
    copy of it: back at CAD review, waiting on q-002 (its answer removed, the log cut to the lines before the answer)."""
    (pd / "answers" / "q-002.json").unlink()
    (pd / "status.json").write_text(json.dumps({"gate": "cad_review", "state": "waiting", "waiting_on": ["q-002"], "msg": "CAD built, waiting for your review", "updated": "2026-11-25T19:42:10"}), encoding="utf-8")
    lines = (pd / "log.jsonl").read_text(encoding="utf-8").splitlines()[:15]
    (pd / "log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


reopen_cad_review(PARTS / "demo-part")
os.environ["PARTS_DIR"] = str(PARTS)
os.environ["RATCHET_NO_UPDATE_CHECK"] = "1"  # tests make no network calls: every console started here skips the update check


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def unlink_served(p):  # the server closes a file a moment after its answer is here, and Windows deletes no open file
    for _ in range(100):
        try: return p.unlink()
        except PermissionError: time.sleep(0.05)
    p.unlink()


def plain_gets(n, folder):  # seconds for n requests of one small file from a bare file server: what this machine needs for a request at all
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    (Path(folder) / "plain.txt").write_text("x")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        t0 = time.monotonic()
        for _ in range(n):
            assert req(srv.server_address[1], "GET", "/plain.txt")[0] == 200
        return time.monotonic() - t0
    finally:
        srv.shutdown(); srv.server_close()


def start(parts=PARTS, **extra_env):
    port = free_port()
    env = dict(os.environ, PARTS_DIR=str(parts), PORT=str(port), **extra_env)
    p = subprocess.Popen([sys.executable, str(HERE / "server.py")], env=env, cwd=HERE.parent,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return p, port
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("server did not start")


def req(port, method, path, body=None, headers=None, raw=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = dict(headers or {})
    if body is not None:
        raw = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    c.request(method, path, raw, h)
    r = c.getresponse()
    data = r.read()
    c.close()
    try:
        return r.status, json.loads(data)
    except ValueError:
        return r.status, data


def logged(pd):  # the lines of a part's log.jsonl
    return [json.loads(x) for x in (pd / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def multipart(fields, files):
    b = "XBOUNDARYX"
    out = b""
    for k, v in fields.items():
        out += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, fn, data in files:
        out += (f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
                f'Content-Type: application/octet-stream\r\n\r\n').encode() + data + b"\r\n"
    out += f"--{b}--\r\n".encode()
    return out, {"Content-Type": f"multipart/form-data; boundary={b}"}


def test_console():
    procs = []
    os.environ["PARTS_DIR"] = str(PARTS)  # another test module in the same process may have set its own
    sys.modules.pop("server", None)  # so the in-process checks read this test's parts folder
    try:
        run(procs)
    finally:
        for p in procs:
            p.terminate()
        shutil.rmtree(TMP, ignore_errors=True)


def run(procs):
    p, port = start()
    procs.append(p)
    A = "/api/parts/demo-part"

    s, parts = req(port, "GET", "/api/parts")
    assert s == 200 and parts[0]["part"] == "demo-part" and parts[0]["open_questions"] == 1, parts
    # the list row carries the detail fields, so no per-part request is needed
    assert all(isinstance(p.get("ans_ats"), list) and isinstance(p.get("no_model", False), bool) and isinstance(p.get("no_sf", False), bool) for p in parts), parts
    s, b = req(port, "GET", A)
    assert s == 200 and b["status"]["gate"] == "cad_review" and len(b["questions"]) == 2
    assert b["questions"][0]["answer"]["answer"] == "B" and b["questions"][1]["answer"] is None
    assert b["viz"] == ["fine", "coarse", "topo", "cad"] and "box.png" in [p["name"] for p in b["pics"]] and "| Probe" in b["report"]
    assert b["results"]["sf"]["value"] == 3.300213301708875
    assert [(n["id"], n["text"], n["status"], n["anchor"], n["by"]) for n in b["notes"]] == [("n-001", "Keep the top face flat for the motor.", "pending", {"face": 2}, "user")], b["notes"]
    assert b["size"]["status"] == "confirmed" and b["size"]["best"]["values"]["sf"] == 1.53
    assert b["topo"]["converged"] is True and b["topo"]["mass_kg"] == 0.012

    # make: where the part can be made, on the part only, the same as referrals.options (process, files, vendors, disclosure)
    import referrals
    got = b["make"]
    assert set(got) == {"process", "chosen", "processes", "formats", "files", "vendors", "disclosure", "order"}, got
    assert {k: v for k, v in got.items() if k != "order"} == referrals.options(PARTS / "demo-part"), got
    assert isinstance(got["vendors"], list) and all({"id", "name", "does", "url"} <= set(v) for v in got["vendors"]), got
    assert got["disclosure"] and isinstance(got["formats"], list) and isinstance(got["files"], list)
    assert all("make" not in x for x in parts), parts  # the list is polled every 4 s and reads none of it

    # no account fields anywhere on the part: nothing is owned, no runs are counted, nobody else can answer
    assert all(x["rerun_requested"] is False for x in parts)  # the one account-free note field: a pending re-run request
    for gone in ("owner", "can_answer", "runs"):
        assert gone not in b and all(gone not in x for x in parts), gone

    # answers: the user answers the AI's questions in the console
    assert req(port, "POST", A + "/answers/q-009", {"answer": "approve"})[0] == 404
    assert req(port, "POST", A + "/answers/q-002", {"answer": "bogus"})[0] == 400
    assert req(port, "POST", A + "/answers/q-002", {"answer": "change"})[0] == 400
    assert req(port, "POST", A + "/answers/q-002", {"answer": "change", "reason": "  "})[0] == 400
    assert not (PARTS / "demo-part/answers/q-002.json").exists()
    s, r = req(port, "POST", A + "/answers/q-002", {"answer": "approve"})
    assert s == 200 and r["answer"]["by"] == "user" and "at" in r["answer"], r
    assert req(port, "POST", A + "/answers/q-002", {"answer": "approve"})[0] == 409
    assert req(port, "POST", A + "/answers/q-001", {"answer": "A"})[0] == 409
    (PARTS / "demo-part/questions/q-003.json").write_text(json.dumps({"id": "q-003", "gate": "done", "text": "FYI?", "options": ["ok"], "blocking": False}))
    assert req(port, "GET", "/api/parts")[1][0]["open_questions"] == 0, "non-blocking question counted as open"

    # files
    s, d = req(port, "GET", "/parts/demo-part/files/viz/fine.json")
    assert s == 200 and len(d["triangles"]) >= 36 and len(d["triangles"]) % 3 == 0  # the stored fine mesh surface
    assert req(port, "GET", "/parts/demo-part/files/viz/topo.json")[0] == 200
    assert req(port, "GET", "/parts/demo-part/files/../../x")[0] == 403
    assert req(port, "GET", "/parts/demo-part/files/brief.json")[0] == 403
    assert req(port, "GET", "/parts/demo-part/files/cad/part.step")[0] == 200  # allowed, and there (the fixture has a 3D model)

    # deliverable zip and extra analyses
    (PARTS / "demo-part/analyses/buckle").mkdir(parents=True)
    (PARTS / "demo-part/analyses/buckle/results.json").write_text(json.dumps({"analysis": "buckle", "pass": True}))
    assert req(port, "GET", A)[1]["analyses"] == {"buckle": {"analysis": "buckle", "pass": True}}
    assert req(port, "GET", A)[1]["extra_viz"] == [] and req(port, "GET", A)[1]["props"]["volume_mm3"] == 1000.0
    # a console-run modal (marked) whose checkbox is unticked is hidden; the AI-made buckle above (no marker) stays shown
    (PARTS / "demo-part/analyses/modal").mkdir(parents=True)
    (PARTS / "demo-part/analyses/modal/results.json").write_text(json.dumps({"analysis": "modal", "pass": True}))
    (PARTS / "demo-part/analyses/modal" / contract.EXTRA_MARK).write_text("console\n")
    assert set(req(port, "GET", A)[1]["analyses"]) == {"buckle"}, "unticked console-run modal shown"
    brief0 = (PARTS / "demo-part/brief.json").read_text(encoding="utf-8") if (PARTS / "demo-part/brief.json").is_file() else None
    (PARTS / "demo-part/brief.json").write_text(json.dumps({"part": "demo-part", "analyses": ["modal"]}), encoding="utf-8")
    assert set(req(port, "GET", A)[1]["analyses"]) == {"buckle", "modal"}, "ticked console-run modal hidden"
    if brief0 is None: (PARTS / "demo-part/brief.json").unlink()
    else: (PARTS / "demo-part/brief.json").write_text(brief0, encoding="utf-8")
    shutil.rmtree(PARTS / "demo-part/analyses/modal")
    # P4: "progress" (the job's progress.json plus elapsed_s while it queues or runs) and "agent" (the AI's last tool call with age_s and working)
    assert req(port, "GET", A)[1]["progress"] is None and req(port, "GET", A)[1]["agent"] is None
    (PARTS / "demo-part/.mcp").mkdir(exist_ok=True)
    (PARTS / "demo-part/.mcp/agent.json").write_text(json.dumps({"tool": "inspect_part", "msg": "Reading the part geometry", "at": time.time() - 10}))
    ag = req(port, "GET", A)[1]["agent"]
    assert ag["tool"] == "inspect_part" and ag["working"] is True and 9 <= ag["age_s"] <= 60, ag
    (PARTS / "demo-part/.mcp/agent.json").write_text(json.dumps({"tool": "job_status", "msg": "Waiting", "at": time.time() - 300}))
    ag = req(port, "GET", A)[1]["agent"]
    assert ag["working"] is False and ag["age_s"] >= 299, ag
    (PARTS / "demo-part/.mcp/job.json").write_text(json.dumps({**oskit.process(), "started": time.time() - 42}))
    (PARTS / "demo-part/.mcp/engine.out").write_text("[mesh] starting\n")  # running, the engine has not written progress yet: 0 percent
    pr = req(port, "GET", A)[1]["progress"]
    assert pr["pct"] == 0 and pr["phase"] == "mesh" and 40 <= pr["elapsed_s"] <= 120, pr
    (PARTS / "demo-part/.mcp/progress.json").write_text(json.dumps({"pct": 40, "label": "Fine mesh (2 of 3): solving 41,000 equations", "phase": "solve", "step": 2, "steps": 3, "started": time.time() - 42, "updated": time.time()}))
    pr = req(port, "GET", A)[1]["progress"]
    assert pr["pct"] == 40 and pr["phase"] == "solve" and pr["step"] == 2 and pr["steps"] == 3 and 40 <= pr["elapsed_s"] <= 120, pr
    (PARTS / "demo-part/.mcp/engine.out").write_text("[queue] waiting for another part's run to finish\n")
    pr = req(port, "GET", A)[1]["progress"]
    assert pr["phase"] == "queued" and pr["pct"] == 0 and pr["label"].startswith("Queued: waiting for the engine"), pr  # no other part visibly ahead: still Queued, never "Starting"
    (PARTS / "demo-part/.mcp/rc").write_text("0\n")  # finished: no job, so no progress
    assert req(port, "GET", A)[1]["progress"] is None, "finished job still reports progress"
    shutil.rmtree(PARTS / "demo-part/.mcp")
    (PARTS / "demo-part/viz/cad.json").write_text(json.dumps({"tag": "cad", "fields": {}, "vertices": [], "triangles": []}))
    (PARTS / "demo-part/analyses/buckle/viz").mkdir()
    (PARTS / "demo-part/analyses/buckle/viz/fine.json").write_text(json.dumps({"tag": "fine", "mode": 1}))
    (PARTS / "demo-part/analyses/buckle/viz/cad.json").write_text(json.dumps({"tag": "cad"}))
    (PARTS / "demo-part/analyses/buckle/viz/fine--mode-2.json").write_text(json.dumps({"tag": "fine--mode-2"}))
    (PARTS / "demo-part/analyses/buckle/notes.txt").write_text("x")
    (PARTS / "demo-part/cad").mkdir(exist_ok=True)
    (PARTS / "demo-part/cad/props.json").write_text(json.dumps({"solids": 1, "volume_mm3": 1000.0, "mass_kg": 0.0078}))
    (PARTS / "demo-part/cad/topo.stl").write_text("solid topo" + chr(10) + "endsolid topo" + chr(10))
    (PARTS / "demo-part/export/fusion").mkdir(parents=True)
    (PARTS / "demo-part/export/part.step").write_text("ISO-10303-21;")
    (PARTS / "demo-part/export/base.step").write_text("ISO-10303-21;BASE;")
    (PARTS / "demo-part/export/fusion/build_part.py").write_text("import adsk")
    (PARTS / "demo-part/export/check.json").write_text(json.dumps({"ir_rebuild": {"match": True, "d_volume_pct": 0, "d_bbox_mm": 0},
                                                                   "step": {"file": "part.step", "match": True}, "native": {"fusion": "written"}}))
    (PARTS / "demo-part/dfm.json").write_text(json.dumps({"process": "cnc_3axis", "pass": False, "violations": [{"rule": "min_web_mm", "value": 2, "limit": 3, "where": {"face": 4}, "fix": "widen"}], "advisories": []}))
    (PARTS / "demo-part/recon.json").write_text(json.dumps({"mode": "profile_2d", "loops": 5}))
    b = req(port, "GET", A)[1]
    assert b["dfm"]["pass"] is False and b["recon"]["mode"] == "profile_2d" and b["export_check"]["native"] == {"fusion": "written"}, b["dfm"]
    assert [f["path"] for f in b["exports"]] == ["base.step", "check.json", "fusion/build_part.py", "part.step"] and b["exports"][3]["bytes"] == 13, b["exports"]
    assert req(port, "GET", "/parts/demo-part/files/export/fusion/build_part.py") == (200, b"import adsk")
    assert req(port, "GET", "/parts/demo-part/files/export/part.step")[0] == 200
    assert req(port, "GET", "/parts/demo-part/files/export/base.step")[0] == 200
    assert req(port, "GET", "/parts/demo-part/files/viz/cad.json")[0] == 200
    for bad in ("export/../brief.json", "export/fusion/../../brief.json", "export/a/b/c.py", "export/.hidden", "export/"):
        assert req(port, "GET", "/parts/demo-part/files/" + bad)[0] == 403, bad
    assert req(port, "GET", "/parts/demo-part/files/export/nope.stl")[0] == 404
    for name in ("x.js", "x.html", "x.css", "x.svg", "fusion/build_part.py", "part.step"):  # an export is a download, never a page or a script at the console's address
        (PARTS / "demo-part/export" / name).touch()
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/parts/demo-part/files/export/" + name)
        h = c.getresponse().headers
        c.close()
        assert (h["Content-Type"], h["Content-Disposition"], h["X-Content-Type-Options"]) == ("application/octet-stream", 'attachment; filename="demo-part.step"' if name == "part.step" else "attachment", "nosniff"), (name, h["Content-Type"], h["Content-Disposition"])
        if name.startswith("x."):
            unlink_served(PARTS / "demo-part/export" / name)
    assert req(port, "GET", "/parts/demo-part/files/dfm.json")[0] == 403
    assert req(port, "GET", "/parts/demo-part/files/notes/n-001.json")[0] == 403
    b = req(port, "GET", A)[1]
    assert b["coarse"] is None  # no quick solve yet
    (PARTS / "demo-part/fea/coarse").mkdir(parents=True, exist_ok=True)
    (PARTS / "demo-part/fea/coarse/level.json").write_text(json.dumps({"sf": 1.5, "probes": {}}))
    assert req(port, "GET", A)[1]["coarse"] == {"sf": 1.5, "probes": {}}
    assert abs(b["props"]["mass_kg"] - 0.0027) < 1e-9 and b["props"]["volume_mm3"] == 1000.0 and b["viz"] == ["fine", "coarse", "topo", "cad"], (b["props"], b["viz"])  # the mass of the material the brief names now (6061), not the one the last run wrote
    assert b["extra_viz"] == [
        {"id": "analyses/buckle/viz/fine", "dir": "analyses/buckle/viz/", "tag": "fine", "label": "Buckle (fine)"},
        {"id": "analyses/buckle/viz/cad", "dir": "analyses/buckle/viz/", "tag": "cad", "label": "Buckle (cad)"},
    ], b["extra_viz"]
    s, d = req(port, "GET", "/parts/demo-part/files/analyses/buckle/viz/fine.json")
    assert s == 200 and d["mode"] == 1, (s, d)
    assert req(port, "GET", "/parts/demo-part/files/analyses/buckle/viz/fine--mode-2.json")[0] == 200
    assert req(port, "GET", "/parts/demo-part/files/analyses/buckle/results.json")[0] == 403
    assert req(port, "GET", "/parts/demo-part/files/analyses/buckle/notes.txt")[0] == 403
    assert req(port, "GET", "/parts/demo-part/files/analyses/../viz/fine.json")[0] == 403
    assert req(port, "GET", "/parts/demo-part/files/analyses/buckle/viz/../../../brief.json")[0] == 403
    assert req(port, "GET", "/parts/demo-part/files/analyses/nope/viz/fine.json")[0] == 404
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.request("GET", A + "/deliverable.zip")
    r = c.getresponse()
    assert r.status == 200 and r.getheader("Content-Type") == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(r.read())).namelist()
    assert len(names) == len(set(names)), f"duplicate entries in zip: {names}"
    assert "demo-part/notes/n-001.json" in names, names  # the user's own Notes ship in the deliverable
    assert req(port, "GET", "/parts/demo-part/files/viz/cad.json")[0] == 200 and "cad" in req(port, "GET", A)[1]["viz"]
    (PARTS / "demo-part/export/dup.step").write_text("ISO-10303-21;")  # same bytes as export/part.step
    c.request("GET", A + "/deliverable.zip")
    n2 = zipfile.ZipFile(io.BytesIO(c.getresponse().read())).namelist()
    assert sum(x in n2 for x in ("demo-part/export/dup.step", "demo-part/export/demo-part.step")) == 1, n2
    (PARTS / "demo-part/export/dup.step").unlink()
    (PARTS / "demo-part/cad").mkdir(exist_ok=True)
    (PARTS / "demo-part/cad/part.step").write_text("ISO-10303-21;")  # identical to export/part.step: the export/ copy is the one kept
    c.request("GET", A + "/deliverable.zip")
    n3 = zipfile.ZipFile(io.BytesIO(c.getresponse().read())).namelist()
    assert "demo-part/export/demo-part.step" in n3 and "demo-part/cad/part.step" not in n3, n3
    (PARTS / "demo-part/cad/part.step").unlink()
    # the uploaded STEPs (the part and each mating part) are in the zip under inputs/, even when identical to an export
    (PARTS / "demo-part/inputs").mkdir(exist_ok=True)
    (PARTS / "demo-part/inputs/part.step").write_text("ISO-10303-21;"); (PARTS / "demo-part/inputs/upper.step").write_text("ISO-10303-21; upper")
    os.utime(PARTS / "demo-part/inputs/part.step", (time.time() - 60,) * 2)  # uploaded before its export was made, as in a real part: a newer upload would make the export an old shape
    c.request("GET", A + "/deliverable.zip")
    z4 = zipfile.ZipFile(io.BytesIO(c.getresponse().read()))
    assert {"demo-part/inputs/part.step", "demo-part/inputs/upper.step", "demo-part/export/demo-part.step"} <= set(z4.namelist()), z4.namelist()
    # this part has a topology rebuild (recon.json above): inputs/part.step is the design domain, the export is the part analysed
    assert "inputs/: the STEP files uploaded: inputs/part.step is the original design domain" in z4.read("demo-part/START_HERE.txt").decode()
    # after a topology job inputs/part.step is the design domain (the analysed part is the export), and its extra files are listed
    import server as srv0
    zc = dict(srv0.zip_contents(["inputs/part.step", "export/part.step", "cad/topo.stl", "fea/topo/topo.json", "recon.json", "dfm.json", "setup-static.json"]))
    assert "original design domain" in zc["inputs/"] and "export/part.step" in zc["inputs/"], zc
    assert {"recon.json", "dfm.json", "setup-static.json", "fea/topo/"} <= set(zc), zc
    assert "analysed" in dict(srv0.zip_contents(["inputs/part.step", "cad/part.step"]))["inputs/"]
    assert dict(srv0.zip_contents(["notes/n-001.json"])).get("notes/") == "your notes"
    (PARTS / "demo-part/inputs/part.step").unlink(); (PARTS / "demo-part/inputs/upper.step").unlink()
    for want in ("brief.json", "report.md", "results.json", "pics/box.png", "answers/q-001.json", "questions/q-002.json",
                 "analyses/buckle/results.json", "cad/props.json", "cad/topo.stl", "fea/topo/topo.json",
                 "recon.json", "dfm.json", "export/demo-part.step", "export/base.step", "export/fusion/build_part.py", "export/check.json"):
        assert f"demo-part/{want}" in names, (want, names)
    assert not [n for n in names if "/.console/" in n or "/viz/" in n], names
    c.request("GET", A + "/deliverable.zip")
    readme = zipfile.ZipFile(io.BytesIO(c.getresponse().read())).read("demo-part/START_HERE.txt").decode()
    assert "Open first:\n  1. report.md" in readme and "results.json: " in readme, readme
    # a failed DFM check fails the cover file's Result line, as the console header and job_results say
    dj, rjf = PARTS / "demo-part/dfm.json", PARTS / "demo-part/results.json"; dfm0, res0 = dj.read_bytes(), rjf.read_bytes()
    dj.write_text(json.dumps({"process": "cnc_3axis", "pass": False, "violations": [{"rule": "inside_corner_r"}]}))
    (PARTS / "demo-part/results.json").write_text(json.dumps({**json.loads((PARTS / "demo-part/results.json").read_text()), "pass": True, "sf": {"value": 19.3, "required": 1.5}}))
    c.request("GET", A + "/deliverable.zip")
    readme = zipfile.ZipFile(io.BytesIO(c.getresponse().read())).read("demo-part/START_HERE.txt").decode()
    assert "Result: FAIL (SF 19.30 of 1.5, breaks 1 make rule for 3-axis milling)" in readme, readme
    # an unconverged run with passing SF and fatigue names the failing item and every margin, in START_HERE and list_parts alike
    dj.write_text(json.dumps({"process": "cnc_3axis", "pass": True, "violations": []}))
    rjf.write_text(json.dumps({**json.loads(res0), "pass": False, "converged": False, "sf": {"value": 5.7525, "required": 1.3, "pass": True},
                               "fatigue": {"n_min": 2.501, "required": 1.2, "pass": True}}))
    c.request("GET", A + "/deliverable.zip")
    readme = zipfile.ZipFile(io.BytesIO(c.getresponse().read())).read("demo-part/START_HERE.txt").decode()
    assert "Result: NOT PROVEN (SF 5.75 of 1.3, mesh not converged, fatigue n 2.50 of 1.2)" in readme, readme
    rjf.write_bytes(res0); dj.write_text(json.dumps({"process": "cnc_3axis", "pass": False, "violations": [{"rule": "inside_corner_r"}]}))
    # the parts list carries the DFM fail, so the row reads Fail (DFM), not Done
    assert [(p.get("dfm_pass"), p.get("dfm_n")) for p in req(port, "GET", "/api/parts")[1] if p["part"] == "demo-part"] == [(False, 1)]
    dj.write_bytes(dfm0); rjf.write_bytes(res0)
    # an engine FAIL with no SF behind it (a buckle run, mesh not converged, a flagged level) is a failed verdict, not Done
    rjf.write_text(json.dumps({**json.loads(res0), "pass": False, "converged": False, "sf": None,
                               "levels": {"fine": {"plausibility": [{"code": "buckle_rigid", "msg": "x"}, {"code": "buckle_reversed", "msg": "y"}]}}}))
    row = [p for p in req(port, "GET", "/api/parts")[1] if p["part"] == "demo-part"][0]
    assert row.get("res_pass") is False and row.get("res_why") == "flagged: buckle_rigid" and "unproven" not in row and "sf_pass" not in row, row
    rjf.write_bytes(res0)
    # sample bar results: the warning is in the zip's file name and in START_HERE.txt
    assert r.getheader("Content-Disposition") == 'attachment; filename="demo-part.zip"' and "WARNING" not in readme
    step = PARTS / "demo-part/inputs/part.step"
    assert not step.exists() and not (PARTS / "demo-part/cad/part.py").exists()
    step.parent.mkdir(exist_ok=True)
    step.write_bytes((HERE / "static/sample-block.step").read_bytes())
    c.request("GET", A + "/deliverable.zip")
    r2 = c.getresponse()
    assert r2.getheader("Content-Disposition") == 'attachment; filename="demo-part-SAMPLE-BAR-not-your-part.zip"'
    assert "WARNING: made with the sample bar" in zipfile.ZipFile(io.BytesIO(r2.read())).read("demo-part/START_HERE.txt").decode()
    step.unlink()

    # pages: static serving stays
    s, fav = req(port, "GET", "/favicon.ico")
    assert s == 200 and fav.startswith(b"<svg"), s
    for path in ("/", "/parts.html", "/studio.html", "/report.html", "/report.js", "/style.css"):
        assert req(port, "GET", path)[0] == 200, path
    assert req(port, "GET", "/healthz") == (200, {"ok": True})
    assert req(port, "GET", "/no-such-page")[0] == 404 and req(port, "GET", "/api/nope")[0] == 404

    # intake: no account, so no owner on the brief and no cap on parts
    body, h = multipart({"part": "new-bracket", "title": "New", "objective": "min mass", "sf_required": "2"}, [])
    s, r = req(port, "POST", "/api/parts", headers=h, raw=body)
    assert s == 201, (s, r)
    brief = json.loads((PARTS / "new-bracket/brief.json").read_text())
    assert brief["sf_required"] == 2 and "owner" not in brief and brief.get("by") == "user", brief
    for i in range(12):  # no part cap: a twelfth new part is made like the first
        bd, hd = multipart({"part": f"many-{i:02d}", "title": "M", "objective": "o"}, [])
        assert req(port, "POST", "/api/parts", headers=hd, raw=bd)[0] == 201, i
    assert [json.loads((PARTS / f"many-{i:02d}/brief.json").read_text())["title"] for i in (0, 1, 11)] == ["M", "M (2)", "M (12)"]  # two parts of the same name get a number, or the list shows them alike
    s, nb = req(port, "GET", "/api/parts/new-bracket")
    assert s == 200 and nb["viz"] == [] and nb["size"] is None and nb["topo"] is None, nb
    # "Make a block by size" needs no CAD library: faces, props and 3D view are the sample bar's, scaled
    blk = (HERE / "static/sample-block.step").read_bytes() + b"\n"
    assert req(port, "POST", "/api/parts/new-bracket/step?block=100,0,5", raw=blk)[0] == 400
    s, r = req(port, "POST", "/api/parts/new-bracket/step?block=100,40,5", raw=blk)
    assert s == 200 and r["state"] == "done", (s, r)
    nb = req(port, "GET", "/api/parts/new-bracket")[1]
    assert nb["props"]["volume_mm3"] == 20000 and not nb["sample_geometry"] and nb["cad_step"], nb["props"]
    faces = json.loads((PARTS / "new-bracket/cad/faces.json").read_text())
    assert [f["area_mm2"] for f in faces] == [200, 200, 500, 500, 4000, 4000] and faces[1]["centroid"] == [100, 20, 2.5], faces
    xyz = json.loads((PARTS / "new-bracket/viz/cad.json").read_text())["vertices"]
    assert [max(xyz[i::3]) for i in range(3)] == [100, 40, 5]
    # a taken id is refused, and a free id is suggested
    s, r = req(port, "POST", "/api/parts", headers=h, raw=body)
    assert (s, r) == (409, {"errors": {"part": "That id is already in use. Try new-bracket-2 instead."}}), (s, r)
    assert not (PARTS / "new-bracket-2").exists()
    for fields, files, key in [
        ({"part": "Bad Id", "title": "t", "objective": "o"}, [], "part"),
        ({"part": "ok-part", "title": "", "objective": "o"}, [], "title"),
        ({"part": "ok-part", "title": "t", "objective": "o", "sf_required": "0.5"}, [], "sf_required"),
        ({"part": "ok-part", "title": "t", "objective": "o"}, [("part_model", "evil.exe", b"x")], "part_model"),
    ]:
        bd, hd = multipart(fields, files)
        s, r = req(port, "POST", "/api/parts", headers=hd, raw=bd)
        assert s == 400 and key in r["errors"], (key, s, r)
    assert not (PARTS / "ok-part").exists()

    # Notes: the user's own notes and requests to their AI. Storage is what the MCP tools get_notes and reply_to_note read:
    # notes/n-NNN.json {id,text,anchor,stop,by,at[,setup]} and the AI's verdict in notes/status.json {id: {status, reply, at}}
    N = "/api/parts/many-00"
    assert not (PARTS / "many-00/notes").exists()
    for bad in ({}, {"text": "  "}, {"text": "x", "anchor": {"face": "a"}}, {"text": "x", "anchor": {"point": [1, 2]}}, {"text": "x", "setup": []}, {"text": "x", "setup": {"k": "v" * 60000}}):
        assert req(port, "POST", N + "/notes", bad)[0] == 400, bad
    assert req(port, "POST", "/api/parts/no-such/notes", {"text": "x"})[0] == 404
    assert not (PARTS / "many-00/notes").exists(), "a refused note writes nothing"
    s, r = req(port, "POST", N + "/notes", {"text": "  Keep this face flat  ", "anchor": {"face": 3}})
    assert s == 200 and (r["id"], r["text"], r["anchor"], r["stop"], r["by"]) == ("n-001", "Keep this face flat", {"face": 3}, False, "user") and r["at"], r
    assert json.loads((PARTS / "many-00/notes/n-001.json").read_text()) == r
    s, r2 = req(port, "POST", N + "/notes", {"text": "Stop please", "anchor": {"point": [1, 2, 3]}, "stop": True, "setup": {"loads": []}})
    assert s == 200 and r2["id"] == "n-002" and r2["stop"] is True and r2["setup"] == {"loads": []} and r2["anchor"] == {"point": [1, 2, 3]}, r2
    b = req(port, "GET", N)[1]
    assert [(n["id"], n["status"]) for n in b["notes"]] == [("n-001", "pending"), ("n-002", "pending")] and "reply" not in b["notes"][0], b["notes"]
    assert any(l.get("ev") == "note-added" and l["note"]["id"] == "n-001" for l in logged(PARTS / "many-00"))
    # the AI's verdict (reply_to_note) shows as status, reply and time; only a pending Note can be withdrawn
    (PARTS / "many-00/notes/status.json").write_text(json.dumps({"n-001": {"status": "applied", "reply": "Done: flat", "at": "2026-12-01T10:00:00"}}))
    n1 = req(port, "GET", N)[1]["notes"][0]
    assert (n1["status"], n1["reply"], n1["replied_at"]) == ("applied", "Done: flat", "2026-12-01T10:00:00"), n1
    s, r = req(port, "POST", N + "/notes/n-001/withdraw", {})
    assert s == 409 and "applied" in r["error"], (s, r)
    assert req(port, "POST", N + "/notes/n-009/withdraw", {})[0] == 404 and req(port, "POST", N + "/notes/zzz/withdraw", {})[0] == 404
    assert req(port, "POST", N + "/notes/n-002/withdraw", {}) == (200, {"id": "n-002", "status": "withdrawn"})
    st = json.loads((PARTS / "many-00/notes/status.json").read_text())
    assert st["n-001"]["status"] == "applied" and st["n-002"] == {"status": "withdrawn"}, st  # the AI's other verdicts are kept
    assert req(port, "POST", N + "/notes/n-002/withdraw", {})[0] == 409
    # a re-run request is a pending Note: the list row says rerun_requested until the AI answers or it is withdrawn
    row = lambda: next(x for x in req(port, "GET", "/api/parts")[1] if x["part"] == "many-00")
    assert row()["rerun_requested"] is False
    rq = req(port, "POST", N + "/notes", {"text": "Re-run request from the console: stale result"})[1]
    assert row()["rerun_requested"] is True and rq["at"] in row()["ans_ats"]
    assert req(port, "POST", N + "/notes/" + rq["id"] + "/withdraw", {})[0] == 200 and row()["rerun_requested"] is False
    shutil.rmtree(PARTS / "many-00/notes")
    # /api/ai: the local MCP address and when the user's AI last called (null until it has)
    mport = free_port()
    pm, portm = start(MCP_URL=f"http://127.0.0.1:{mport}")
    procs.append(pm)
    st_, ai_ = req(portm, "GET", "/api/ai")
    assert st_ == 200 and ai_.pop("stdio_cmd").endswith('pixi.toml" mcp-stdio') and ai_.pop("stdio")["args"][-1] == "mcp-stdio" and ai_.pop("connect_cmd").endswith('connect_ai.py" add') and ai_ == {"url": f"http://127.0.0.1:{mport}/mcp", "last_request": None, "installed": False, "windows": os.name == "nt"}, ai_
    (PARTS.parent / "mcp_seen.json").write_text(json.dumps({"last_request": "2026-12-13T09:00:00+00:00"}))
    assert req(portm, "GET", "/api/ai")[1]["last_request"] == "2026-12-13T09:00:00+00:00"
    (PARTS.parent / "mcp_seen.json").write_text("not json")
    assert req(portm, "GET", "/api/ai")[1]["last_request"] is None
    (PARTS.parent / "mcp_seen.json").unlink()
    assert req(port, "GET", "/api/ai")[1]["url"] == "http://127.0.0.1:8081/mcp"  # default: the MCP server's own port

    # archive
    assert req(port, "POST", "/api/parts/many-00/archive", {"archived": True})[0] == 200 and (PARTS / "many-00/.console/archived").exists()
    assert req(port, "GET", "/api/parts/many-00")[1]["archived"] is True
    assert req(port, "POST", "/api/parts/many-00/archive", {"archived": False})[0] == 200 and not (PARTS / "many-00/.console/archived").exists()

    # fast localhost responses (no reverse DNS stall in log_message), measured against a bare file server on this machine just before
    plain = plain_gets(10, PARTS.parent)
    t0 = time.monotonic()
    for _ in range(10):
        assert req(port, "GET", "/api/parts")[0] == 200
    elapsed = time.monotonic() - t0
    print(f"10 GETs: /api/parts {elapsed:.3f} s, a plain file {plain:.3f} s")
    assert elapsed < 2.0 + 20 * plain, f"10 localhost GETs took {elapsed:.2f}s (10 plain file requests: {plain:.2f}s)"

    # local only: a request must name this PC (Host) and, if a page sent it, come from a localhost page (Origin)
    assert req(port, "GET", "/api/parts", headers={"Host": f"localhost:{port}"})[0] == 200
    assert req(port, "GET", "/api/parts", headers={"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"})[0] == 200
    assert req(port, "GET", "/api/parts", headers={"Origin": f"http://localhost:{port}"})[0] == 200
    refused = {"error": "this server answers only requests addressed to localhost"}
    for hdrs in ({"Host": "evil.example"}, {"Host": f"evil.example:{port}"}, {"Host": "192.168.1.5:%d" % port},
                 {"Host": f"127.0.0.1:{port + 1}"},  # a DNS-rebound or wrong port
                 {"Origin": "http://evil.example"}, {"Origin": f"http://evil.example:{port}"}, {"Origin": "null"}):
        assert req(port, "GET", "/api/parts", headers=hdrs) == (403, refused), hdrs
        assert req(port, "GET", "/", headers=hdrs)[0] == 403, hdrs
        assert req(port, "GET", "/favicon.ico", headers=hdrs)[0] == 403, hdrs
        assert req(port, "GET", "/healthz", headers=hdrs)[0] == 403, hdrs
        assert req(port, "GET", "/parts/demo-part/files/viz/fine.json", headers=hdrs)[0] == 403, hdrs
        assert req(port, "HEAD", "/api/parts", headers=hdrs)[0] == 403, hdrs
        assert req(port, "POST", A + "/answers/q-001", {"answer": "A"}, headers=hdrs)[0] == 403, hdrs
        assert req(port, "POST", A + "/archive", {"archived": True}, headers=hdrs)[0] == 403, hdrs
        assert req(port, "OPTIONS", "/api/parts", headers=hdrs)[0] == 403, hdrs
    bd, hd = multipart({"part": "evil-part", "title": "t", "objective": "o"}, [])
    assert req(port, "POST", "/api/parts", headers={**hd, "Origin": "http://evil.example"}, raw=bd)[0] == 403 and not (PARTS / "evil-part").exists()
    assert not (PARTS / "demo-part/.console/archived").exists()
    assert req(port, "OPTIONS", "/api/parts")[0] == 405  # nothing is cross-origin: no CORS answer
    # a hostile Host on a raw socket is refused the same way
    s_ = socket.create_connection(("127.0.0.1", port), 5); s_.settimeout(5)
    s_.sendall(b"GET /api/parts HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n")
    assert s_.recv(100).split()[1] == b"403"; s_.close()
    # no Host header at all (HTTP/1.0) is not "localhost": refused
    s_ = socket.create_connection(("127.0.0.1", port), 5); s_.settimeout(5)
    s_.sendall(b"GET /api/parts HTTP/1.0\r\n\r\n")
    assert s_.recv(100).split()[1] == b"403"; s_.close()

    # bound to this PC only: HOST in the environment cannot widen it
    pw, portw = start(HOST="0.0.0.0")
    procs.append(pw)
    lan = socket.gethostbyname(socket.gethostname())
    if not lan.startswith("127."):
        try:
            socket.create_connection((lan, portw), 1).close()
            raise AssertionError(f"reachable on {lan}")
        except OSError:
            pass
    assert req(portw, "GET", "/healthz") == (200, {"ok": True})
    assert srv0.HOST == "127.0.0.1"

    # a bearer token or a login cookie means nothing: every request is the one local user
    assert req(port, "GET", "/api/parts", headers={"Authorization": "Bearer nope", "Cookie": "console_token=nope"})[0] == 200

    # the parts folder: PARTS_DIR for tests, else contract.parts_dir()
    assert srv0.PARTS == PARTS.resolve()
    env = {k: v for k, v in os.environ.items() if k != "PARTS_DIR"}
    code = "import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); import contract, server; print(server.PARTS == contract.parts_dir().resolve(), server.PARTS)" % (str(HERE), str(HERE.parent))
    x = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    assert x.returncode == 0 and x.stdout.startswith("True"), x

    # version: this build, and the newest published one (null offline)
    s, v = req(port, "GET", "/api/version")
    assert s == 200 and set(v) == {"version", "latest", "installed"} and v["version"] == contract.version(), v
    assert v["latest"] is None or (isinstance(v["latest"], str) and v["latest"]), v

    # latest_version(): fetched here, 3 s timeout, generic client name, one fetch an hour, None on any failure
    class FakeResp:
        def __init__(self, data): self.data = data
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return self.data

    calls = []
    real_urlopen = srv0.urllib.request.urlopen

    def fake(answer):
        def urlopen(request, timeout=None):
            calls.append((request.full_url, request.get_header("User-agent"), timeout))
            if isinstance(answer, Exception):
                raise answer
            return FakeResp(answer)
        return urlopen
    srv0.urllib.request.urlopen = fake(b'{"version": "9.9.9"}')
    try:
        reset = lambda: srv0._VERSION_CACHE.update(at=0.0, latest=None)
        reset()
        assert srv0.latest_version() is None and calls == [], "RATCHET_NO_UPDATE_CHECK=1: no request"
        os.environ.pop("RATCHET_NO_UPDATE_CHECK")  # urlopen is faked from here on: still no network
        assert srv0.latest_version() == "9.9.9"
        assert calls == [("https://ratchetdesign.com/version.json", "ratchet-console", 3)], calls
        assert srv0.latest_version() == "9.9.9" and len(calls) == 1, "cached for an hour"
        srv0._VERSION_CACHE["at"] = time.time() - 3599
        assert srv0.latest_version() == "9.9.9" and len(calls) == 1, "still cached at 59 min"
        srv0._VERSION_CACHE["at"] = time.time() - 3601
        srv0.urllib.request.urlopen = fake(b'{"version": "10.0.0"}')
        assert srv0.latest_version() == "10.0.0" and len(calls) == 2, "refetched after an hour"
        for bad in (OSError("offline"), TimeoutError("slow"), b"not json", b'{"version": 3}', b'{"version": ""}', b'[]', b'{}', b'{"version": "' + b"x" * 41 + b'"}'):
            reset(); calls.clear()
            srv0.urllib.request.urlopen = fake(bad)
            assert srv0.latest_version() is None, bad
            assert srv0.latest_version() is None and len(calls) == 1, ("a failed try is cached too", bad)
    finally:
        os.environ["RATCHET_NO_UPDATE_CHECK"] = "1"
        srv0.urllib.request.urlopen = real_urlopen
        srv0._VERSION_CACHE.update(at=0.0, latest=None)

    # console setup edit + user solve (no agent): real `engine.py check`, fake solver
    fake_eng = TMP / "fake_engine.py"
    fake_eng.write_text("import sys, time, pathlib\nf = pathlib.Path(sys.argv[1], 'fake_rc')\nif f.exists():\n    print('line a'); print('bad thing'); sys.exit(int(f.read_text()))\ntime.sleep(60)\n")
    os.environ["SOLVE_ENGINE"] = str(fake_eng)
    p5, port5 = start()
    procs.append(p5)
    r5 = lambda *a, **k: req(port5, *a, **k)
    sp = PARTS / "solve-part"
    sp.mkdir()
    (sp / "brief.json").write_text(json.dumps({"title": "Solve"}))
    GOOD = {"analysis": "static", "material": {"E_MPa": 200000, "nu": 0.3, "yield_MPa": 250}, "mesh": {"size_mm": 5}, "bcs": [{"region": {"faces": [1]}, "dofs": [1, 2, 3]}],
            "loads": [{"type": "pressure", "region": {"faces": [2]}, "p_MPa": 1}], "probes": {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
            "criteria": {"stress_probe": "vm_max", "sf_required": 1.5}}
    SU = "/api/parts/solve-part/setup"
    r0 = r5("POST", SU, {"setup": GOOD, "check_only": True}); assert r0 == (200, {"ok": True, "saved": False}), r0
    assert not (sp / "setup.json").exists()
    s_, r_ = r5("POST", SU, {"setup": {}})
    assert s_ == 422 and any(e.startswith("mesh.size_mm is missing") for e in r_["errors"]) and not any(e.startswith(("ERROR", "no material chosen")) for e in r_["errors"]), (s_, r_)  # only what is wrong: a missing material alone is kept
    assert not (sp / "setup.json").exists() and not (sp / "log.jsonl").exists()
    assert r5("POST", SU, {"setup": [1]})[0] == 400 and r5("POST", SU, {})[0] == 400
    # an '=expr' string anywhere in the setup is 422 before the engine check runs (nothing saved)
    s_, r_ = r5("POST", SU, {"setup": {**GOOD, "loads": [{"type": "pressure", "region": {"faces": [2]}, "p_MPa": "=__import__('os').getpid()"}]}})
    assert s_ == 422 and "'='" in r_["errors"][0], (s_, r_)
    assert r5("POST", SU, {"setup": {"mesh": {"size_mm": "=1"}}, "check_only": True})[0] == 422
    assert not (sp / "setup.json").exists()
    s_, r_ = r5("POST", SU, {"setup": GOOD}); assert s_ == 200 and r_.pop("event") and r_.pop("setup_key") == r5("GET", "/api/parts/solve-part")[1]["setup_key"] and r_ == {"ok": True, "saved": True}, (s_, r_)
    assert json.loads((sp / "setup.json").read_text()) == GOOD and not (sp / ".console/setup.prev.json").exists()
    assert r5("POST", SU, {"setup": {**GOOD, "mesh": {"size_mm": 4}}})[0] == 200
    assert json.loads((sp / ".console/setup.prev.json").read_text()) == GOOD
    assert any(l["step"] == "console" and "saved" in l["msg"] for l in logged(PARTS / "solve-part"))
    assert r5("POST", "/api/parts/solve-part/solve", {"mode": "x"})[0] == 400
    assert r5("POST", "/api/parts/solve-part/solve/stop", {})[0] == 409
    # start, second start refused, no setup edit, bundle shows it, stop kills it (through oskit, whole tree)
    assert r5("POST", "/api/parts/solve-part/solve", {"mode": "coarse"})[1]["state"] == "running"
    assert r5("POST", "/api/parts/solve-part/solve", {})[0] == 409
    assert r5("POST", SU, {"setup": GOOD})[0] == 409
    (sp / "status.json").write_text(json.dumps({"gate": "setup", "state": "failed"}))
    b_ = r5("GET", "/api/parts/solve-part")[1]
    assert b_["solve"]["state"] == "running" and b_["solve"]["mode"] == "coarse", b_
    row_ = next(p for p in r5("GET", "/api/parts")[1] if p["part"] == "solve-part")
    assert row_["state"] == "running" and "estimate_s" not in row_ and "estimate_s" not in b_["solve"], row_  # no finished run of this kind: no figure
    (sp / ".console/solve.out").write_text("[jobs] stage engine\n[mesh] [coarse/part] 10 nodes\n[fea] [fine] ccx\n")
    assert [r5("GET", "/api/parts/solve-part")[1]["solve"][k] for k in ("step", "level")] == ["fea", "fine"]
    assert r5("POST", "/api/parts/solve-part/solve/stop", {})[1]["stopped"] is True
    time.sleep(0.5)
    assert json.loads((sp / ".console/solve.json").read_text())["state"] == "stopped"
    assert any(l["step"] == "console" and l["msg"].startswith("solve stopped by user") for l in logged(PARTS / "solve-part"))
    assert r5("POST", "/api/parts/solve-part/solve/stop", {})[0] == 409  # nothing left to cancel
    # Stop job on a job the agent submitted over MCP (queued in the engine): stopped now through .mcp/cancel, state stopped, previous result kept
    mq = PARTS / "mcp-stop"; (mq / ".mcp").mkdir(parents=True)
    (mq / "brief.json").write_text(json.dumps({"title": "MCP stop"}))
    run_ = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], **oskit.new_group())  # the job's own process: Stop ends it
    (mq / ".mcp/job.json").write_text(json.dumps({**oskit.process(run_.pid), "started": 1}))
    (mq / ".mcp/engine.out").write_text("[setup] read setup.json\n")  # running (the queue was free, so no "our turn" line) and the engine set the pictures aside
    (mq / ".mcp/prev/pics").mkdir(parents=True); (mq / ".mcp/prev/pics/fine-sf.png").write_bytes(b"png")
    (mq / ".mcp/prev/results.json").write_text(json.dumps({"analysis": "static", "pass": True})); (mq / ".mcp/prev/run.json").write_text(json.dumps(oskit.process(run_.pid)))
    assert next(p for p in r5("GET", "/api/parts")[1] if p["part"] == "mcp-stop")["state"] == "running"
    # while the rerun runs, the result it set aside and its pictures stay the part's (bundle, pictures, list_parts line)
    b_ = r5("GET", "/api/parts/mcp-stop")[1]
    assert b_["results"] == {"analysis": "static", "pass": True} and b_["prev_kept"] and [p["name"] for p in b_["pics"]] == ["fine-sf.png"], b_
    assert r5("GET", "/parts/mcp-stop/files/pics/fine-sf.png") == (200, b"png")
    assert r5("GET", "/parts/mcp-stop/files/pics/none.png")[0] == 404
    assert srv0.verdict_line(mq) == "CHECKED (the run finished, but nothing checks the result against a limit: no safety factor, fatigue or checks)", srv0.verdict_line(mq)  # the kept result has no SF, so it is never a bare PASS
    s_, r_ = r5("POST", "/api/parts/mcp-stop/solve/stop", {"reason": "wrong load"})
    assert (s_, r_) == (200, {"stopped": True, "kept_previous": True, "started_by": "mcp"}) and run_.wait(10) is not None, (s_, r_)  # no refund field: nothing was charged
    assert (mq / ".mcp/cancel").exists() and json.loads((mq / ".mcp/job.json").read_text())["stopped_by"] == "console"
    assert json.loads((mq / "results.json").read_text())["pass"] is True and not (mq / ".mcp/prev").exists()
    assert (mq / "pics/fine-sf.png").read_bytes() == b"png"  # the kept result keeps its pictures
    assert next(p for p in r5("GET", "/api/parts")[1] if p["part"] == "mcp-stop")["state"] == "stopped"
    assert r5("POST", "/api/parts/mcp-stop/solve/stop", {})[0] == 409  # already stopped
    # an SF that leaves regions out (criteria.exclude) sits below the whole-part vm_max: consistent, not "Re-run needed"
    ce = PARTS / "excl-part"; ce.mkdir(); (ce / "brief.json").write_text(json.dumps({"title": "Excl"}))
    RX = {"analysis": "static", "pass": True, "sf": {"value": 8.11, "stress_MPa": 45.62, "yield_MPa": 370, "probe": "vm_max", "required": 1.3, "pass": True, "exclude": ["BACK"]}, "levels": {"fine": {"probes": {"vm_max": 61.55}}}}
    (ce / "results.json").write_text(json.dumps(RX))
    assert r5("GET", "/api/parts/excl-part")[1]["consistency"] is None
    (ce / "results.json").write_text(json.dumps({**RX, "sf": {**RX["sf"], "exclude": []}}))
    assert r5("GET", "/api/parts/excl-part")[1]["consistency"] is not None  # the same gap with nothing excluded is still flagged

    def wait_done(part_dir):
        for _ in range(100):
            try: sv = json.loads((part_dir / ".console/solve.json").read_text())
            except PermissionError: time.sleep(0.05); continue  # Windows: the server replaces the file at this moment
            if sv["state"] != "running":
                return sv
            time.sleep(0.1)
        return sv
    # finished runs: rc 0 done, rc 1 done + message, rc 2 failed
    for rc, state in ((0, "done"), (1, "done"), (2, "failed")):
        (sp / "fake_rc").write_text(str(rc))
        assert r5("POST", "/api/parts/solve-part/solve", {})[0] == 200
        sv = wait_done(sp)
        assert sv["state"] == state and sv["rc"] == rc and (rc == 0) == (sv["msg"] == ""), sv
        assert rc == 0 or "line a | bad thing" in sv["msg"], sv
    assert sv["msg"].startswith("Solver or mesher failed: ")
    # exit 5 (setup refused) is a failed solve marked rejected, so the tree can show the setup as invalid
    (sp / "fake_rc").write_text("5")
    assert r5("POST", "/api/parts/solve-part/solve", {})[0] == 200
    sv = wait_done(sp)
    assert sv["state"] == "failed" and sv["rc"] == 5 and sv["rejected"] is True, sv
    assert "No run was used" not in sv["msg"] and "refund" not in sv["msg"].lower(), sv  # nothing is counted any more
    # results.json from another setup (load 2 vs 1): the run fails as not used, never Done, and its result is not shown
    (sp / "setup.json").write_text(json.dumps({**GOOD, "steps": [{"name": "s1", "loads": [{"region": "P", "vector": [0, 0, -1]}]}]}))
    (sp / "results.json").write_text(json.dumps({"loads": [{"step": "s1", "region": "P", "vector": [0, 0, -2]}]}))
    (sp / "fake_rc").write_text("0")
    assert r5("POST", "/api/parts/solve-part/solve", {})[0] == 200
    sv = wait_done(sp)
    assert sv["state"] == "failed" and sv["rc"] == 6 and "not used" not in sv["msg"], sv
    assert sv["msg"] == "The run finished, but the stored results are not this setup's: the load on P at step s1 differs from setup.json. Run the solve again.", sv
    (sp / "results.json").write_text(json.dumps({"loads": [{"step": "s1", "region": "P", "vector": [0, 0, -1]}]}))
    (sp / "setup.json").write_text(json.dumps(GOOD))
    (sp / ".console/solve.json").write_text(json.dumps({"state": "running", "mode": "full", "at": "x"}))  # as if the server restarted mid-solve
    assert "restarted" in r5("GET", "/api/parts/solve-part")[1]["solve"]["msg"]
    # R18i: a mesh-only build has its own record (.console/meshrun.json): built, failed and stopped never change solve.json or what the page says about the last solve
    LAST = {"state": "done", "mode": "full", "at": "2026-12-16T10:00:00+00:00", "end": "2026-12-16T10:00:30+00:00", "rc": 0, "msg": "", "took": {"full": 30}}
    sjp, mrp = sp / ".console/solve.json", sp / ".console/meshrun.json"
    def mesh_wait():
        for _ in range(100):
            m = json.loads(mrp.read_text()) if mrp.is_file() else {}
            if m.get("state") not in (None, "running"): return m
            time.sleep(0.1)
        return m
    def last_solve_untouched(b):
        assert json.loads(sjp.read_text()) == LAST, sjp.read_text()  # the file is byte-for-byte the solve's record
        assert b["solve"]["state"] == "done" and b["solve"].get("mode") == "full" and b["solve"]["at"] == LAST["at"] and b["solve"]["end"] == LAST["end"], b["solve"]
    sjp.write_text(json.dumps(LAST)); mrp.unlink(missing_ok=True)
    (sp / "fake_rc").unlink(missing_ok=True)
    assert r5("GET", "/api/parts/solve-part")[1]["mesh_run"] is None
    for rc, state in ((0, "done"), (2, "failed")):  # built (canned mesh counts) and failed
        (sp / "fake_rc").write_text(str(rc))
        (sp / "fea/mesh").mkdir(parents=True, exist_ok=True); (sp / "fea/mesh/mesh.json").write_text(json.dumps({"elements": 1467, "nodes": 2951}))
        assert r5("POST", "/api/parts/solve-part/solve", {"mode": "mesh"})[0] == 200
        m = mesh_wait()
        assert m["state"] == state and m["mode"] == "mesh" and m["rc"] == rc, m
        b = r5("GET", "/api/parts/solve-part")[1]
        last_solve_untouched(b)
        assert b["mesh_run"] == (None if rc == 0 else m), b["mesh_run"]  # a failure is said by mesh_run; a built mesh by bundle.mesh
        assert (b["mesh"] or {}).get("elements") == 1467, b["mesh"]
    assert b["mesh_run"]["state"] == "failed" and "bad thing" in b["mesh_run"]["msg"]
    (sp / "fake_rc").unlink()  # the fake engine now waits: a mesh build that Stop ends
    assert r5("POST", "/api/parts/solve-part/solve", {"mode": "mesh"})[0] == 200
    live = r5("GET", "/api/parts/solve-part")[1]
    assert live["solve"]["state"] == "running" and live["solve"]["mode"] == "mesh" and live["mesh_run"] is None, live["solve"]  # running, it is the active run
    assert json.loads(sjp.read_text()) == LAST  # even while it runs
    assert [j["part"] for j in r5("GET", "/api/jobs")[1]["jobs"]] == ["solve-part"]  # the live page's list of runs
    assert r5("POST", "/api/parts/solve-part/solve/stop", {})[0] == 200
    m = mesh_wait()
    assert r5("GET", "/api/jobs")[1]["jobs"] == []
    assert m["state"] == "stopped" and m["msg"] == "Stopped by you.", m
    b = r5("GET", "/api/parts/solve-part")[1]
    last_solve_untouched(b)
    assert b["mesh_run"]["state"] == "stopped" and b["solve"]["state"] == "done", b["mesh_run"]
    # a later solve starts: the mesh build's line goes (never a stale "Mesh build stopped" under a new solve)
    assert r5("POST", "/api/parts/solve-part/solve", {})[0] == 200
    assert not mrp.exists() and r5("GET", "/api/parts/solve-part")[1]["mesh_run"] is None
    assert r5("POST", "/api/parts/solve-part/solve/stop", {})[0] == 200
    wait_done(sp); shutil.rmtree(sp / "fea/mesh", ignore_errors=True); mrp.unlink(missing_ok=True)
    # a mesher failure on bad geometry: a mesh-setting change does not unlock Solve, a new STEP does; a non-geometric failure unlocks on a mesh change
    gp = PARTS / "geo-part"
    gp.mkdir()
    (gp / "brief.json").write_text(json.dumps({"title": "Geo"}))
    (gp / "setup.json").write_text(json.dumps(GOOD))
    (gp / ".console").mkdir()
    FAIL = "Solver or mesher failed: [mesh] gmsh could not mesh the model (surface 5 self-intersects)"
    (gp / ".console/solve.json").write_text(json.dumps({"state": "failed", "mode": "full", "at": "2026-01-01T00:00:00+00:00", "end": "2026-01-01T00:00:01+00:00", "rc": 2, "msg": FAIL}))

    def geo_log(*msgs):
        (gp / "log.jsonl").write_text("".join(json.dumps({"t": "2026-01-01T00:00:0%d+00:00" % i, "step": "console", "msg": m}) + "\n" for i, m in enumerate(msgs)))
    geo_log(FAIL)
    blocked = lambda: r5("GET", "/api/parts/geo-part")[1]["solve"].get("blocked")
    assert blocked() == ("Face 5 crosses itself. Mesh settings can't fix that. Ask your AI to fix face 5 in CAD "
                         "and upload the new STEP (Copy for your AI)."), blocked()
    assert r5("POST", "/api/parts/geo-part/setup", {"setup": {**GOOD, "mesh": {"size_mm": 4}}})[0] == 200
    assert blocked() and "Face 5" in blocked() and "setup.json" not in blocked()
    assert r5("POST", "/api/parts/geo-part/solve", {})[0] == 409
    geo_log(FAIL, "mesh settings changed from the console", "STEP uploaded over MCP (9 bytes)")
    assert blocked() is None
    geo_log(FAIL, "mesh settings changed from the console")
    assert blocked() and "Face 5" in blocked()  # a mesh change after the failure does not clear it
    NONGEO = "Solver or mesher failed: [mesh] gmsh could not mesh the model (element size too large)"
    (gp / ".console/solve.json").write_text(json.dumps({"state": "failed", "mode": "full", "at": "2026-01-01T00:00:00+00:00", "end": "2026-01-01T00:00:01+00:00", "rc": 2, "msg": NONGEO}))
    geo_log(NONGEO)
    assert blocked() == "The mesher failed: gmsh could not mesh the model (element size too large). Change the shape or the mesh settings."
    geo_log(NONGEO, "mesh settings changed from the console")
    assert blocked() is None
    # regression: a bundle read (solve_state, no LOCK) during start_solve must never see "running" without an engine or watcher
    srv = srv0
    rp = PARTS / "race-part"
    rp.mkdir()
    (rp / "brief.json").write_text(json.dumps({"title": "Race"}))
    (rp / "setup.json").write_text(json.dumps(GOOD))
    real_popen, seen, spawned = srv.subprocess.Popen, [], []

    def slow_popen(*a, **k):
        spawned.append(k)
        time.sleep(0.3)  # the window between Popen and the watcher
        return real_popen([sys.executable, "-c", "import time; time.sleep(0.5)"], stdout=k["stdout"], stderr=subprocess.STDOUT)
    srv.subprocess.Popen = slow_popen
    stop_poll = threading.Event()

    def poll():
        while not stop_poll.is_set():
            seen.append((srv.solve_state(rp) or {}).get("state"))
            time.sleep(0.01)
    th = threading.Thread(target=poll)
    th.start()
    try:
        s_race, r_race = srv.start_solve("race-part", {"mode": "coarse"})
        assert s_race == 200, r_race
        srv.SOLVE_WATCH["race-part"].join(10)
    finally:
        stop_poll.set(); th.join()
        srv.subprocess.Popen = real_popen
    assert "failed" not in seen and "running" in seen, seen[:5]
    assert json.loads((rp / ".console/solve.json").read_text())["state"] == "done"
    assert all(set(oskit.new_group()) <= set(k) for k in spawned) and spawned, spawned  # the solve is spawned in its own process group, through oskit

    # Brake 8 / Bolt 3 / Rocker 17: a finished console job overrides the agent's stale "running" status
    jp = PARTS / "job-part"
    (jp / ".console").mkdir(parents=True)
    (jp / "brief.json").write_text(json.dumps({"title": "Job"}))
    (jp / "status.json").write_text(json.dumps({"gate": "analysis", "state": "running", "updated": "2026-01-01T00:00:00+00:00"}))
    (jp / ".console/solve.json").write_text(json.dumps({"state": "done", "mode": "full", "at": "2026-01-01T00:01:00+00:00", "end": "2026-01-01T00:02:00+00:00", "rc": 0}))
    jst = req(port, "GET", "/api/parts/job-part")[1]["status"]
    assert (jst["state"], jst["gate"], jst["updated"]) == ("done", "analysis", "2026-01-01T00:02:00+00:00"), jst
    assert [(p["state"], p["gate"]) for p in req(port, "GET", "/api/parts")[1] if p["part"] == "job-part"] == [("done", "analysis")]
    (jp / ".console/solve.json").write_text(json.dumps({"state": "failed", "mode": "full", "at": "2026-01-01T00:01:00+00:00", "end": "2026-01-01T00:02:00+00:00", "rc": 2, "msg": "x"}))
    assert req(port, "GET", "/api/parts/job-part")[1]["status"]["state"] == "failed"
    # the agent set running after the job ended: its own status wins
    (jp / "status.json").write_text(json.dumps({"gate": "analysis", "state": "running", "updated": "2026-01-01T00:03:00+00:00"}))
    assert req(port, "GET", "/api/parts/job-part")[1]["status"]["state"] == "running"
    # a job submitted over MCP decides the header state, not the agent's stale "running" status
    mp = PARTS / "mcp-part"
    (mp / ".mcp").mkdir(parents=True)
    (mp / "brief.json").write_text(json.dumps({"title": "MCP"}))
    (mp / "status.json").write_text(json.dumps({"gate": "analysis", "state": "running", "updated": "2026-01-01T00:00:00+00:00"}))
    (mp / ".mcp/job.json").write_text(json.dumps({**oskit.process(), "started": 1767225601, "mode": "topology"}))
    (mp / ".mcp/engine.out").write_text("[queue] our turn\n[queue] waiting\n")
    mst = req(port, "GET", "/api/parts/mcp-part")[1]["status"]
    assert (mst["state"], mst["gate"]) == ("queued", "analysis"), mst
    (mp / ".mcp/engine.out").write_text("[queue] waiting\n[queue] our turn\n")
    assert req(port, "GET", "/api/parts/mcp-part")[1]["status"]["state"] == "running"
    (mp / ".mcp/rc").write_text("0\n")
    mst = req(port, "GET", "/api/parts/mcp-part")[1]["status"]
    assert (mst["state"], mst["gate"]) == ("done", "analysis") and mst["updated"] > "2026-01-01T00:00:00+00:00", mst
    assert mst.get("agent") is True, mst  # the agent was at work before the run ended: Agent working, not "Done at Analysis"
    assert [(p["state"], p["gate"]) for p in req(port, "GET", "/api/parts")[1] if p["part"] == "mcp-part"] == [("done", "analysis")]
    (mp / ".mcp/rc").write_text("2\n")
    assert req(port, "GET", "/api/parts/mcp-part")[1]["status"]["state"] == "failed"
    # set_status(report) after the job ended is the agent working at Report, not "Done at Report"
    (mp / "status.json").write_text(json.dumps({"gate": "report", "state": "running", "updated": "2099-01-01T00:00:00+00:00"}))
    mst = req(port, "GET", "/api/parts/mcp-part")[1]["status"]
    assert (mst["state"], mst["gate"], mst.get("agent")) == ("running", "report", True), mst
    assert [(p["state"], p["agent"]) for p in req(port, "GET", "/api/parts")[1] if p["part"] == "mcp-part"] == [("running", True)]
    # a part waiting on the user keeps its gate state even when a job file is present
    (mp / "status.json").write_text(json.dumps({"gate": "setup", "state": "waiting", "updated": "2026-01-01T00:00:00+00:00"}))
    (mp / ".mcp/rc").unlink()
    assert req(port, "GET", "/api/parts/mcp-part")[1]["status"]["state"] == "waiting"
    # a job the MCP server marked lost (its process vanished, no exit code) reads failed, not Running/Queued
    (mp / "status.json").write_text(json.dumps({"gate": "analysis", "state": "running", "updated": "2026-01-01T00:00:00+00:00"}))
    (mp / ".mcp/job.json").write_text(json.dumps({"pid": 1, "started": 1767225601, "lost": True, "lost_at": "2026-01-01T00:05:00+00:00"}))
    mst = req(port, "GET", "/api/parts/mcp-part")[1]["status"]
    assert mst["state"] == "failed" and not mst.get("agent"), mst
    # "running" from set_status with no job queued or running is the agent at work: flagged, so the console says Agent working
    (mp / ".mcp/job.json").unlink()
    mst = req(port, "GET", "/api/parts/mcp-part")[1]["status"]
    assert mst["state"] == "running" and mst.get("agent") is True, mst
    assert [p.get("agent") for p in req(port, "GET", "/api/parts")[1] if p["part"] == "mcp-part"] == [True]
    (mp / ".mcp/job.json").write_text(json.dumps({**oskit.process(), "started": 1767225601}))
    (mp / ".mcp/engine.out").write_text("[queue] waiting\n[queue] our turn\n")
    mst = req(port, "GET", "/api/parts/mcp-part")[1]["status"]
    assert mst["state"] == "running" and not mst.get("agent"), mst
    # a run refused before solving (exit 5) flags the setup as refused, not solved; a run that gave no result with the earlier one kept
    # reads failed in the part and the parts list, even when the agent's status says done at the gate
    (mp / ".mcp/job.json").write_text(json.dumps({**oskit.process(), "started": 1767225601}))
    (mp / ".mcp/engine.out").unlink()
    (mp / "status.json").write_text(json.dumps({"gate": "analysis", "state": "done", "updated": "2026-01-01T00:00:00+00:00"}))
    (mp / ".mcp/rc").write_text("5\n"); (mp / ".mcp/kept-prev").write_text("")
    mb = req(port, "GET", "/api/parts/mcp-part")[1]
    assert mb["setup_refused"] is True and mb["status"]["state"] == "failed", mb["status"]
    assert [p["state"] for p in req(port, "GET", "/api/parts")[1] if p["part"] == "mcp-part"] == ["failed"]
    (mp / ".mcp/rc").write_text("2\n")
    mb = req(port, "GET", "/api/parts/mcp-part")[1]
    assert mb["setup_refused"] is False and mb["status"]["state"] == "failed", mb["status"]
    (mp / ".mcp/rc").write_text("0\n"); (mp / ".mcp/kept-prev").unlink()
    mb = req(port, "GET", "/api/parts/mcp-part")[1]
    assert mb["setup_refused"] is False and mb["status"]["state"] == "done", mb["status"]
    # the static verdict kept through an optimise run is part of the bundle
    (mp / ".mcp/results-static.json").write_text('{"pass": true}')
    assert req(port, "GET", "/api/parts/mcp-part")[1]["static_results"] == {"pass": True}
    (mp / ".mcp/results-static.json").unlink()

    # a passing modal run (no SF) still has a result for list_parts and home: its first mode
    _md = Path(tempfile.mkdtemp(dir=TMP))
    (_md / "results.json").write_text(json.dumps({"analysis": "modal", "pass": True, "converged": True, "levels": {"fine": {"probes": {"f1": 834.512}}}}))
    vs_ = srv0.verdict_summary(_md); assert vs_.pop("unjudged")[0] == "CHECKED" and vs_ == {"res_pass": True, "res_why": "f1 834.51 Hz, converged"}, vs_  # no limit: "Checked", never a Pass
    # the failed FDM layer check is in the verdict line; a DFM check for another build direction says so
    _ld = Path(tempfile.mkdtemp(dir=TMP))
    (_ld / "results.json").write_text(json.dumps({"analysis": "static", "pass": False, "converged": False, "sf": {"value": 2.8457, "required": 2, "pass": True},
                                                  "fdm": {"n_min": 1.3966, "required": 1.5, "pass": False, "build_dir": [1, 0, 0]}}))
    (_ld / "dfm.json").write_text(json.dumps({"pass": False, "violations": [{}] * 106, "limits": {"build_dir": [0, 0, 1]}}))
    vl_ = srv0.verdict_line(_ld)
    assert vl_.startswith("FAIL (SF 2.85 of 2, mesh not converged, layer n 1.40 of 1.5, breaks 106 make rules (current DFM check for build direction [0, 0, 1]; the result was solved for [1, 0, 0]))"), vl_
    (_ld / "results.json").write_text(json.dumps({"analysis": "static", "pass": False, "converged": True, "sf": {"value": 3, "required": 2, "pass": True}, "fdm": {"n_min": 1.4, "required": 1.5, "pass": False, "build_dir": [0, 0, 1]}}))
    assert srv0.verdict_line(_ld) == "FAIL (SF 3.00 of 2 pass, layer n 1.40 of 1.5 FAIL, breaks 106 make rules)", srv0.verdict_line(_ld)
    # START_HERE opens the mode 1 picture (fine-umag.png), not fine--mode-2-umag.png, which sorts first
    assert "2. pics/fine-umag.png" in srv0.start_here(_md, ["report.md", "pics/fine--mode-2-umag.png", "pics/fine-mode-2-umag.png", "pics/fine-umag.png"])
    # the parts list and detail read each part file once per request (read_memo), with the same answer as unmemoed reads
    f8 = TMP / "f8-part"; (f8 / "log").mkdir(parents=True)
    (f8 / "brief.json").write_text(json.dumps({"title": "F8 part"})); (f8 / "status.json").write_text(json.dumps({"gate": "report", "state": "done"}))
    (f8 / "setup.json").write_text(json.dumps({"loads": [], "material": {"yield_MPa": 250}}))
    (f8 / "results.json").write_text(json.dumps({"analysis": "static", "pass": True, "converged": True, "loads": [], "sf": {"value": 3, "required": 2, "pass": True, "yield_MPa": 250}}))
    (f8 / "log.jsonl").write_text('{"t": "2026-12-10T10:00:00+00:00", "step": "results", "msg": "results written"}\n')

    def reads(fn):
        counts = {}; real_read = Path.read_text

        def counting(self, *a, **k): counts[self.name] = counts.get(self.name, 0) + 1; return real_read(self, *a, **k)
        Path.read_text = counting
        try: out = fn()
        finally: Path.read_text = real_read
        return out, counts
    plain, n_plain = reads(lambda: srv0.summary(f8))

    def memoed():
        with srv0.read_memo(): return srv0.summary(f8)
    memo, n_memo = reads(memoed)
    assert plain == memo, (plain, memo)
    assert n_plain.get("results.json", 0) > 1 and n_memo.get("results.json") == 1 and n_memo.get("setup.json") == 1 and sum(n_memo.values()) < sum(n_plain.values()), (n_plain, n_memo)
    assert memo["needs_rerun"] is False and memo["title"] == "F8 part", memo
    # the list's detail fields come with each row, so home reads no per-part detail. Failed run: its solve message,
    # its run start (the newest "solve started" or setup "read" line) and answer times. Done run: no model, no SF.
    f9 = TMP / "f9-part"; (f9 / "log").mkdir(parents=True); (f9 / ".console").mkdir(); (f9 / "questions").mkdir(); (f9 / "answers").mkdir()
    (f9 / "brief.json").write_text(json.dumps({"title": "F9 failed"})); (f9 / "status.json").write_text(json.dumps({"gate": "analysis", "state": "failed"}))
    (f9 / ".console" / "solve.json").write_text(json.dumps({"state": "failed", "msg": "[mesh] surface 3 self-intersects", "at": "2026-12-10T10:50:00+00:00", "end": "2026-12-10T11:00:00+00:00"}))
    (f9 / "log.jsonl").write_text('{"t": "2026-12-10T10:50:00+00:00", "step": "setup", "msg": "read setup"}\n{"t": "2026-12-10T10:51:00+00:00", "step": "solve", "msg": "solve started from the console"}\n')
    (f9 / "questions" / "q-001.json").write_text(json.dumps({"id": "q-001", "gate": "analysis", "text": "Approve?", "options": ["approve"]}))
    (f9 / "answers" / "q-001.json").write_text(json.dumps({"answer": "approve", "at": "2026-12-10T10:30:00+00:00"}))
    row9 = srv0.summary(f9)
    assert row9["state"] == "failed" and row9["solve_msg"] == "[mesh] surface 3 self-intersects" and row9["run_at"] == "2026-12-10T10:51:00+00:00", row9
    assert row9["ans_ats"] == ["2026-12-10T10:30:00+00:00"] and "no_model" not in row9, row9
    f10 = TMP / "f10-part"; (f10 / "cad").mkdir(parents=True); (f10 / "log").mkdir()
    (f10 / "brief.json").write_text(json.dumps({"title": "F10 no SF"})); (f10 / "status.json").write_text(json.dumps({"gate": "report", "state": "done"}))
    (f10 / "results.json").write_text(json.dumps({"analysis": "static", "pass": True, "converged": True, "loads": []}))
    row10 = srv0.summary(f10)
    assert row10["state"] == "done" and row10["no_model"] is True and row10["no_sf"] is True and row10["ans_ats"] == [], row10
    (f10 / "cad" / "props.json").write_text(json.dumps({"volume_mm3": 1000}))
    row10 = srv0.summary(f10)
    assert row10["no_model"] is False and row10["no_sf"] is True, row10
    # a buckle run shows its lowest positive factor with its mode, never the reversed-load bf1, and no "of None"
    bk10 = TMP / "r10-buckle"; bk10.mkdir(parents=True)
    (bk10 / "brief.json").write_text(json.dumps({"title": "R10 buckle"})); (bk10 / "status.json").write_text(json.dumps({"gate": "report", "state": "done"}))
    (bk10 / "results.json").write_text(json.dumps({"analysis": "buckle", "pass": True, "converged": True, "loads": [],
        "levels": {"fine": {"buckle": {"mode": 2, "factor": 25.322}, "probes": {"bf1": -720.02, "bf2": 25.322}}}}))
    assert srv0.verdict_summary(bk10).get("buckle") == 25.322 and srv0.verdict_summary(bk10).get("buckle_mode") == 2, srv0.verdict_summary(bk10)
    vl10 = srv0.verdict_line(bk10)
    assert "buckling factor 25.32 (mode 2)" in vl10 and "-720" not in vl10 and "None" not in vl10, vl10
    # a failed console solve that a later finished run (the agent's submit_job) replaced is no longer the part's solve state
    f3 = TMP / "r14-f3"; (f3 / ".console").mkdir(parents=True)
    (f3 / "status.json").write_text(json.dumps({"gate": "analysis", "state": "done"}))
    (f3 / ".console" / "solve.json").write_text(json.dumps({"state": "failed", "rc": 2, "at": "2026-12-11T07:12:00+00:00", "end": "2026-12-11T07:13:00+00:00", "msg": srv0.ENGINE_BUG + "[engine] unexpected failure: TypeError"}))
    (f3 / "results.json").write_text(json.dumps({"analysis": "static", "pass": True, "converged": True, "loads": [], "sf": {"value": 5.28, "required": 1.5, "pass": True}}))
    assert srv0.solve_state(f3) is None, srv0.solve_state(f3)
    os.utime(f3 / "results.json", (1765000000, 1765000000))  # results older than the failed solve: the failure still shows
    assert (srv0.solve_state(f3) or {}).get("state") == "failed", srv0.solve_state(f3)
    _end = srv0.datetime.fromisoformat("2026-12-11T07:13:00+00:00").timestamp() + 0.8; os.utime(f3 / "results.json", (_end, _end))  # put back by the failed run itself, in the second it ended in ("end" has whole seconds)
    assert (srv0.solve_state(f3) or {}).get("state") == "failed", srv0.solve_state(f3)
    # a run that ends between a request's first look at its record and its second: the ending it wrote, with its reason, stays (the request remembers its reads)
    f3b = TMP / "r14-f3b"; [(f3b / d).mkdir(parents=True) for d in (".console", ".mcp", "optimize")]; _rec = f3b / ".console" / "solve.json"
    _run = {"state": "running", "mode": "size", "at": "2026-12-11T07:12:00+00:00"}; _end = {**_run, "state": "failed", "rc": 2, "end": "2026-12-11T07:13:00+00:00", "msg": "None of the 12 shapes it tried keeps every limit."}
    _rec.write_text(json.dumps(_run)); (f3b / ".mcp" / "rc").write_text("1"); (f3b / "optimize" / "size.json").write_text(json.dumps({"status": "no feasible run", "runs": [{}] * 12}))
    with srv0.read_memo():
        assert srv0.rj(_rec)["state"] == "running"; _rec.write_text(json.dumps(_end))
        assert (srv0.solve_state(f3b) or {}).get("msg") == _end["msg"], srv0.solve_state(f3b)
    assert json.loads(_rec.read_text()) == _end, _rec.read_text()
    _rec.write_text(json.dumps(_run)); _s = srv0.solve_state(f3b)  # a search that went on without the app and found nothing says so too
    assert _s["state"] == "failed" and "None of the 12 shapes" in _s["msg"], _s
    # an engine crash is worded as our bug, never as a mesher or geometry failure
    assert "mesh" not in srv0.ENGINE_BUG.lower() and "bug" in srv0.ENGINE_BUG, srv0.ENGINE_BUG
    # an SF under the needed one on a mesh that has not settled is no fail yet: the parts-list line says so
    f13 = TMP / "r14-f13"; f13.mkdir(parents=True)
    (f13 / "status.json").write_text(json.dumps({"gate": "report", "state": "done"}))
    (f13 / "results.json").write_text(json.dumps({"analysis": "static", "pass": False, "converged": False, "loads": [], "sf": {"value": 1.2751, "required": 2, "pass": False}}))
    assert srv0.verdict_line(f13) == "NOT PROVEN (SF 1.28 of 2, mesh not converged)", srv0.verdict_line(f13)
    # Reopen goes to the newest answer by answer time ('at'), not question order
    f2 = PARTS / "f2-reopen"; (f2 / "questions").mkdir(parents=True); (f2 / "answers").mkdir()
    (f2 / "status.json").write_text(json.dumps({"gate": "setup", "state": "waiting"}))
    for i in range(1, 5):
        (f2 / "questions" / f"q-00{i}.json").write_text(json.dumps({"id": f"q-00{i}", "step": "setup", "text": "t", "options": ["a"]}))
    for i, at in ((1, "2026-12-11T15:21:05"), (3, "2026-12-11T15:21:07"), (4, "2026-12-11T15:21:09"), (2, "2026-12-11T15:21:10")):
        (f2 / "answers" / f"q-00{i}.json").write_text(json.dumps({"answer": "a", "at": at}))
    # the console has no reopen route (the user's AI reopens through its record_answer tool, which calls reopen_answer)
    assert req(port, "POST", "/api/parts/f2-reopen/answers/q-004/reopen", {})[0] in (404, 405)
    assert srv0.reopen_answer("f2-reopen", "q-004")[0] == 409
    assert srv0.reopen_answer("f2-reopen", "q-002") == (200, {"reopened": "q-002"}), "newest answer by 'at' (q-002) reopens"
    assert not (f2 / "answers/q-002.json").exists() and (f2 / "answers/q-004.json").exists()
    # the engine's "see fea/<level>/ccx.log" is served (no other engine files)
    assert srv0.FILE_RE.match("fea/coarse/ccx.log") and srv0.FILE_RE.match("fea/fine/ccx.log")
    assert not srv0.FILE_RE.match("fea/coarse/job.inp") and not srv0.FILE_RE.match("fea/../ccx.log") and not srv0.FILE_RE.match("fea/coarse/../../x/ccx.log")

    # a negative or non-numeric Content-Length is refused (it used to make rfile.read read to EOF, past every size cap)
    def raw_post(path, cl, extra=""):
        s = socket.create_connection(("127.0.0.1", port), 5)
        s.settimeout(5)
        s.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {cl}\r\n{extra}\r\n".encode() + b"code=x")
        try:
            return int(s.recv(200).split()[1])
        finally:
            s.close()
    mp_h = "Content-Type: multipart/form-data; boundary=B\r\n"
    assert raw_post("/api/parts", "-1", mp_h) == 400
    assert raw_post("/api/parts", "abc", mp_h) == 400
    # brief route: edits process and sf_required only; other brief keys stay as they were
    before = json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8"))
    s, r = req(port, "POST", A + "/brief", {"process": " CNC mill ", "sf_required": "2.5"})
    assert s == 200 and r["process"] == "CNC mill" and r["sf_required"] == 2.5, (s, r)
    after = json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8"))
    assert after["process"] == "CNC mill" and after["sf_required"] == 2.5
    assert {k: v for k, v in after.items() if k not in ("process", "sf_required")} == {k: v for k, v in before.items() if k not in ("process", "sf_required")}
    s, r = req(port, "POST", A + "/brief", {"sf_required": ""})
    assert s == 200 and r["sf_required"] is None and "sf_required" not in json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8"))
    s, r = req(port, "POST", A + "/brief", {"process": "  "})
    assert s == 200 and "process" not in json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8"))
    assert req(port, "POST", A + "/brief", {"sf_required": 0.5})[0] == 422
    assert req(port, "POST", A + "/brief", {"sf_required": "nan"})[0] == 422
    assert req(port, "POST", A + "/brief", {"process": 5})[0] == 422
    # a shop's own limits: only finite numbers above 0, stored as numbers; empty text goes back to the usual ones
    saved = json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8"))
    for bad in ("inf", "1e999", "nan", "-1", "0"):
        s, r = req(port, "POST", A + "/brief", {"dfm_min_wall_mm": bad})
        assert s == 422 and "dfm_min_wall_mm" in r["errors"], (bad, s, r)
    s, r = req(port, "POST", A + "/brief", {"dfm_setup_dirs": "+z, up"})
    assert s == 422 and "dfm_setup_dirs" in r["errors"], (s, r)
    assert json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8")) == saved
    s, r = req(port, "POST", A + "/brief", {"dfm_min_wall_mm": "", "dfm_inside_corner_r_mm": "3", "dfm_setup_dirs": "+z, -z, x"})
    assert s == 200 and json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8"))["dfm"] == {"inside_corner_r_mm": 3.0, "setup_dirs": [[0, 0, 1], [0, 0, -1], [1, 0, 0]]}, (s, r)
    s, r = req(port, "POST", A + "/brief", {"dfm_inside_corner_r_mm": "", "dfm_setup_dirs": ""})
    assert s == 200 and "dfm" not in json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8")), (s, r)
    s, r = req(port, "POST", A + "/brief", {"process": "Banana splitting"})   # a process no rule knows is refused by its name, and nothing is saved
    assert s == 422 and "Banana splitting" in r["error"] and "Sheet metal" in r["error"] and "process" not in json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8")), (s, r)
    (PARTS / "demo-part/dfm.json").write_text(json.dumps({"process": "cnc_3axis", "pass": False, "violations": [{"rule": "inside_corner_r"}]}))
    s, r = req(port, "POST", A + "/brief", {"process": "sheet_metal"}); b = req(port, "GET", A)[1]   # the chosen one counts from then on, not the one looked at before
    assert s == 200 and (b["make"]["process"], b["make"]["chosen"], b["dfm"], b["dfm_old"]) == ("sheet_metal", True, None, True), (s, r, b["make"], b["dfm"])
    assert req(port, "POST", A + "/brief", {"process": ""})[0] == 200; b = req(port, "GET", A)[1]; assert not b["make"]["chosen"] and b["dfm"]["process"] == "cnc_3axis", b["make"]
    # a limit changed while a look at how it is made still runs is looked at too, once
    began, go, looks, real = threading.Event(), threading.Event(), [], srv0.look_dfm
    srv0.look_dfm = lambda pd: (looks.append(pd.name), began.set(), go.wait(20))
    twice = srv0.PARTS / "look-twice"; (twice / "cad").mkdir(parents=True); (twice / "cad/part.step").write_text("ISO-10303-21;")
    try:
        assert srv0.start_dfm("look-twice")[0] == 200 and began.wait(20)
        assert [srv0.start_dfm("look-twice")[0] for _ in range(2)] == [200, 200], looks
        go.set(); end = time.time() + 20
        while srv0.DFM_JOBS and time.time() < end: time.sleep(0.02)
        assert looks == ["look-twice"] * 2 and not srv0.DFM_JOBS, (looks, srv0.DFM_JOBS)
    finally: srv0.look_dfm = real; shutil.rmtree(twice)
    s, r = req(port, "POST", A + "/brief", {"analyses": ["modal", "buckle", "modal"]})
    assert s == 200 and r["analyses"] == ["modal", "buckle"], (s, r)
    s, r = req(port, "POST", A + "/brief", {"analyses": ["fatigue"]})
    assert s == 200 and json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8"))["analyses"] == ["fatigue"]
    assert req(port, "POST", A + "/brief", {"analyses": ["topology"]})[0] == 422
    assert req(port, "POST", A + "/brief", {"analyses": []})[0] == 200 and "analyses" not in json.loads((PARTS / "demo-part" / "brief.json").read_text(encoding="utf-8"))
    assert req(port, "POST", "/api/parts/no-such-part/brief", {"process": "x"})[0] == 404
    # mating STEP upload: one raw STEP per mating part, never overwriting a STEP the setup uses
    blk = (Path(__file__).resolve().parent / "static" / "sample-block.step").read_bytes()
    oct_h = {"Content-Type": "application/octet-stream"}
    assert req(port, "POST", A + "/mating/Shaft_1", headers=oct_h, raw=b"not a step")[0] >= 400
    assert not (PARTS / "demo-part" / "inputs" / "Shaft_1.step").exists()
    assert req(port, "POST", A + "/mating/part", headers=oct_h, raw=blk)[0] == 400
    assert req(port, "POST", A + "/mating/bad%20name", headers=oct_h, raw=blk)[0] == 400
    assert req(port, "POST", "/api/parts/no-such-part/mating/Shaft_1", headers=oct_h, raw=blk)[0] == 404
    s, r = req(port, "POST", A + "/mating/Shaft_1", headers=oct_h, raw=blk)
    assert s == 200 and r.get("name") == "Shaft_1" and (PARTS / "demo-part" / "inputs" / "Shaft_1.step").read_bytes() == blk
    setup_p = PARTS / "demo-part" / "setup.json"
    setup_bytes = setup_p.read_bytes() if setup_p.exists() else None
    setup = json.loads(setup_bytes or b"{}")
    setup["mating_parts"] = [{"name": "Shaft_1", "step": "inputs/Shaft_1.step"}]
    setup_p.write_text(json.dumps(setup), encoding="utf-8")
    assert req(port, "POST", A + "/mating/Shaft_1", headers=oct_h, raw=b"other")[0] == 409
    assert (PARTS / "demo-part" / "inputs" / "Shaft_1.step").read_bytes() == blk
    if setup_bytes is None: setup_p.unlink()
    else: setup_p.write_bytes(setup_bytes)
    print("all console tests passed")


if __name__ == "__main__":
    test_console()
