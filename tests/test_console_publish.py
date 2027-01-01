"""Pre-publication console checks: static path traversal on Windows, no review-build replay path, consistency() on single-step
probes, vendored three.js and fonts (no third-party requests), no billing or sign-in leftovers, finite JSON only, no team fixture,
and the update check (x.y.z only, RATCHET_NO_UPDATE_CHECK=1 opt-out, no network in tests).
Run from the repository folder: pixi run python -m pytest -q tests/test_console_publish.py"""
import http.client
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from testkit import free_port

import pytest

APP = Path(__file__).resolve().parent.parent
CONSOLE = APP / "console"
STATIC = CONSOLE / "static"
os.environ["RATCHET_NO_UPDATE_CHECK"] = "1"  # no network calls from this file: every console started here skips the update check
TMP = Path(tempfile.mkdtemp(prefix="console-publish-"))
PARTS = TMP / "parts"
PARTS.mkdir()
os.environ["PARTS_DIR"] = str(PARTS)
sys.path.insert(0, str(APP))
_spec = importlib.util.spec_from_file_location("srv_publish", CONSOLE / "server.py")
srv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srv)

GOOD = {"analysis": "static", "material": {"E_MPa": 200000, "nu": 0.3, "yield_MPa": 250}, "mesh": {"size_mm": 5},
        "bcs": [{"region": {"faces": [1]}, "dofs": [1, 2, 3]}], "loads": [{"type": "pressure", "region": {"faces": [2]}, "p_MPa": 1}],
        "probes": {"vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}}, "criteria": {"stress_probe": "vm_max", "sf_required": 1.5}}


@pytest.fixture(scope="module")
def port():
    p_ = free_port()
    env = dict(os.environ, PARTS_DIR=str(PARTS), PORT=str(p_), SOLVE_ENGINE=str(TMP / "fake_engine.py"))
    proc = subprocess.Popen([sys.executable, str(CONSOLE / "server.py")], env=env, cwd=APP, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", p_), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        yield p_
    finally:
        proc.kill()
        proc.wait()
        shutil.rmtree(TMP, ignore_errors=True)


def get(port, path, method="GET", body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(method, path, body, {"Host": f"localhost:{port}", **(headers or {})})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, r.getheader("Content-Type"), data


def strict_json(data):
    """json.loads that refuses NaN and Infinity, as browsers do."""
    def bad(c):
        raise ValueError(f"non-finite number {c} in a JSON response")
    return json.loads(data, parse_constant=bad)


# ---------- static route: plain names inside static/ only ----------
@pytest.mark.parametrize("path", [
    "/..\\..\\.git\\config",            # backslash dot-dot
    "/..\\server.py",
    "/C:\\Windows\\win.ini",            # drive path
    "/C:/Windows/win.ini",
    "/\\\\127.0.0.1\\nothing\\x",       # UNC (local host only, should the guard ever regress)
    "//127.0.0.1/nothing/x",
    "/../server.py",
    "/..",
    "/.git",
    "/sub/index.html",
    "/index.html:stream",               # NTFS alternate data stream
    "/NUL",                             # Windows device name
    "/con.js",
])
def test_static_refuses_paths_outside_plain_names(port, path):
    s, ct, data = get(port, path)
    assert s == 404, (path, s, data[:80])
    assert b"[core]" not in data and b"[fonts]" not in data and b"import " not in data


def test_static_serves_plain_names(port):
    for path, ctype in (("/", "text/html"), ("/parts.html", "text/html"), ("/studio.html", "text/html"), ("/fonts.css", "text/css"),
                        ("/three.module.js", "text/javascript"), ("/OrbitControls.js", "text/javascript"), ("/barlow-400.woff2", "font/woff2"),
                        ("/roboto-mono.woff2", "font/woff2"), ("/barlow-semi-condensed-700.woff2", "font/woff2")):
        s, ct, _ = get(port, path)
        assert s == 200 and ct.startswith(ctype), (path, s, ct)
    assert srv.STATIC_NAME_RE.fullmatch("three.module.js") and not srv.STATIC_NAME_RE.fullmatch("a\\b") and not srv.STATIC_NAME_RE.fullmatch("C:x")
    assert not srv.STATIC_NAME_RE.fullmatch(".env") and not srv.STATIC_NAME_RE.fullmatch("..")


# ---------- vendored three.js and fonts: no third-party requests ----------
def test_pages_make_no_third_party_requests():
    for f in list(STATIC.glob("*.html")) + list(STATIC.glob("*.css")) + [p for p in STATIC.glob("*.js") if p.name not in ("three.module.js", "OrbitControls.js")]:
        t = f.read_text(encoding="utf-8")
        for host in ("googleapis", "gstatic", "jsdelivr", "unpkg", "cdnjs"):
            assert host not in t, (f.name, host)
        loads = re.sub(r"<a\s[^>]*>", "", t)  # a link the user clicks loads nothing by itself
        assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", loads), f.name
        assert not re.search(r"""@import\s+url\(\s*["']?https?://""", t), f.name


def test_vendored_files_and_licences():
    html = (STATIC / "studio.html").read_text(encoding="utf-8")
    imap = json.loads(re.search(r'<script type="importmap">(.*?)</script>', html, re.S).group(1))["imports"]
    assert imap == {"three": "/three.module.js", "three/addons/controls/OrbitControls.js": "/OrbitControls.js"}, imap
    for target in imap.values():
        assert (STATIC / target[1:]).is_file(), target
    assert "REVISION = '160'" in (STATIC / "three.module.js").read_text(encoding="utf-8")
    assert "from 'three'" in (STATIC / "OrbitControls.js").read_text(encoding="utf-8")
    assert (STATIC / "three-LICENSE.txt").read_text(encoding="utf-8").startswith("The MIT License")
    for lic in ("OFL-barlow.txt", "OFL-roboto-mono.txt"):
        assert "SIL Open Font License, Version 1.1" in (STATIC / lic).read_text(encoding="utf-8"), lic
    css = (STATIC / "fonts.css").read_text(encoding="utf-8")
    for fam in ("Barlow", "Barlow Semi Condensed", "Roboto Mono"):
        assert f"font-family: '{fam}'" in css, fam
    for woff in re.findall(r"url\(([^)]+)\)", css):
        assert (STATIC / woff).is_file() and (STATIC / woff).read_bytes()[:4] == b"wOF2", woff
    for page in STATIC.glob("*.html"):
        assert re.search(r'<link rel="stylesheet" href="/?fonts\.css">', page.read_text(encoding="utf-8")), page.name
    assert not (STATIC / "inter-var.woff2").exists() and not (STATIC / "jetbrains-mono-var.woff2").exists()


def test_security_headers_and_csp(port):
    import base64
    import hashlib
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request("GET", "/studio.html", headers={"Host": f"localhost:{port}"})
    r = c.getresponse(); r.read(); c.close()
    csp = r.getheader("Content-Security-Policy")
    assert r.getheader("Referrer-Policy") == "no-referrer" and r.getheader("X-Content-Type-Options") == "nosniff"
    assert csp.startswith("default-src 'self'; script-src 'self' ") and "unsafe-inline" not in csp.split("style-src")[0], csp
    for d in ("font-src 'self'", "connect-src 'self'", "object-src 'none'", "frame-ancestors 'none'"):
        assert d in csp, d
    assert "https:" not in csp and "http:" not in csp
    # every inline script of every page is allowed by its hash (Studio's importmap, the 404 page's script)
    for f in STATIC.glob("*.html"):
        for body in re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", f.read_text(encoding="utf-8"), re.S):
            if body.strip():
                h = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode()
                assert f"'sha256-{h}'" in csp, f.name


def test_inconsistent_solve_is_reported_without_replay_text(port):
    (TMP / "fake_engine.py").write_text(
        "import json, sys, pathlib\np = pathlib.Path(sys.argv[1])\n"
        "(p / 'results.json').write_text(json.dumps({'analysis': 'static', 'pass': True, 'sf': {'value': 2.5, 'stress_MPa': 100.0, 'yield_MPa': 250,"
        " 'probe': 'vm_max', 'required': 1.5, 'pass': True}, 'levels': {'fine': {'probes': {'vm_max': 180.0}}}}))\n")
    pd = PARTS / "incons-part"
    pd.mkdir()
    (pd / "brief.json").write_text(json.dumps({"title": "Incons"}))
    (pd / "setup.json").write_text(json.dumps(GOOD))
    s, _, d = get(port, "/api/parts/incons-part")
    assert s == 200 and "replay_none" not in strict_json(d) and "replay_stored" not in strict_json(d)
    s, _, d = get(port, "/api/parts/incons-part/solve", "POST", json.dumps({"mode": "coarse"}), {"Content-Type": "application/json"})
    assert s == 200, d
    for _ in range(200):
        sv = json.loads((pd / ".console/solve.json").read_text())
        if sv["state"] != "running":
            break
        time.sleep(0.1)
    assert sv["state"] == "done" and sv["msg"] == ("Solved, but the result is inconsistent: verdict stress 100 MPa vs results 180 MPa. "
                                                   "Do not trust this verdict; check the setup and re-run."), sv
    feed = [json.loads(l)["msg"] for l in (pd / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert feed[-1] == sv["msg"], feed
    assert not any("replay" in m.lower() or "review build" in m.lower() or "real solver" in m for m in feed), feed


# ---------- consistency(): a single-step region probe is consistent ----------
def rec(stress, probes, probe="region_p", step="static", exclude=None, steps=None):
    sf = {"value": 250 / stress, "stress_MPa": stress, "yield_MPa": 250, "probe": probe, "at": {"step": step}}
    if exclude is not None:
        sf["exclude"] = exclude
    fine = {"probes": probes, **({"steps": steps} if steps is not None else {})}
    return {"sf": sf, "levels": {"fine": fine}}


def test_consistency_single_step_probe():
    # the audit case: region probe 100 MPa, whole-part vm_max 180 MPa, single step (no levels.fine.steps), no exclude
    assert srv.consistency(rec(100.0, {"vm_max": 180.0, "region_p": 100.0})) is None
    assert srv.consistency(rec(100.0, {"vm_max": 180.0, "region_p": 100.0}, exclude=[])) is None
    assert srv.consistency(rec(100.0, {"vm_max": 180.0, "region_p": 100.0}, exclude=["BACK"])) is None
    assert srv.consistency(rec(100.9, {"vm_max": 180.0, "region_p": 100.0})) is None  # 0.9 % apart: within the 1 % tolerance
    assert srv.consistency(rec(100.0, {"vm_max": 180.0, "region_p": 100.0}, step=None)) is None  # no at.step at all
    # multi-step: the probe at its own step explains the gap
    assert srv.consistency(rec(120.0, {"vm_max": 180.0, "region_p": 90.0}, step="s2", steps={"s1": {"region_p": 90.0}, "s2": {"region_p": 120.0}})) is None


def test_consistency_still_flags_real_mismatch():
    c = srv.consistency(rec(120.0, {"vm_max": 180.0, "region_p": 100.0}))  # 20 % off its own probe
    assert c == {"ok": False, "verdict_mpa": 120.0, "results_mpa": 180.0, "sf_from_results": 1.39}, c
    assert srv.consistency(rec(102.0, {"vm_max": 180.0, "region_p": 100.0})) is not None  # 2 % off
    c = srv.consistency(rec(45.62, {"vm_max": 61.55}, probe="vm_max", exclude=[]))  # vm_max probe, nothing excluded
    assert c is not None and c["results_mpa"] == 61.55
    assert srv.consistency(rec(150.0, {"vm_max": 180.0, "region_p": 90.0}, step="s2", steps={"s2": {"region_p": 120.0}})) is not None
    assert srv.consistency(rec(180.0, {"vm_max": 180.0, "region_p": 100.0})) is None  # equal to vm_max: nothing to check
    assert srv.consistency(None) is None and srv.consistency({"sf": {}}) is None


def node_stress_note(r):
    if not shutil.which("node"):
        pytest.skip("node is not on PATH")
    url = (STATIC / "report-text.js").as_uri()
    code = f"import {{ stressNote }} from {json.dumps(url)}; process.stdout.write(stressNote(JSON.parse(process.argv[1])));"
    out = subprocess.run(["node", "--input-type=module", "-e", code, json.dumps(r)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_report_text_stress_note_matches_server():
    note = node_stress_note(rec(100.0, {"vm_max": 180.0, "region_p": 100.0}))
    assert "Untrusted" not in note and note.startswith("The safety factor uses region_p (100"), note
    note = node_stress_note(rec(120.0, {"vm_max": 180.0, "region_p": 90.0}, step="s2", steps={"s2": {"region_p": 120.0}}))
    assert note.startswith("The safety factor uses region_p at step s2"), note
    assert node_stress_note(rec(120.0, {"vm_max": 180.0, "region_p": 100.0})).startswith("**Untrusted.**"), "a real mismatch is still flagged"
    assert node_stress_note(rec(180.0, {"vm_max": 180.0, "region_p": 100.0})) == ""


# ---------- requests that do not come from this PC ----------
def test_page_says_a_request_was_not_from_this_pc():
    assert "Refused: the request did not come from localhost." in (STATIC / "studio" / "api.js").read_text(encoding="utf-8")


# ---------- the team fixture is gone ----------
def test_no_team_fixture():
    assert not (CONSOLE / "fixtures" / "driven-sprocket").exists()
    for f in (CONSOLE / "fixtures").rglob("*"):
        if f.is_file() and f.suffix in (".md", ".json", ".jsonl"):
            t = f.read_text(encoding="utf-8", errors="replace")
            for word in ("AME26", "AME27", "EMRAX", "Torsen", "PT-022", "STUDENT"):
                assert word not in t, (f, word)


# ---------- NaN and Infinity never reach a JSON response ----------
def test_json_safe():
    nan, inf = float("nan"), float("inf")
    assert srv.json_safe({"a": nan, "b": [1.5, inf, -inf, {"c": nan}], "d": (2, "x"), "e": True, "f": None}) == {"a": None, "b": [1.5, None, None, {"c": None}], "d": [2, "x"], "e": True, "f": None}


def test_nan_probe_keeps_responses_valid_json(port):
    pd = PARTS / "nan-part"
    pd.mkdir()
    (pd / "brief.json").write_text(json.dumps({"title": "NaN"}))
    (pd / "status.json").write_text(json.dumps({"gate": "report", "state": "done"}))
    (pd / "results.json").write_text('{"analysis": "static", "pass": true, "sf": {"value": NaN, "stress_MPa": Infinity, "yield_MPa": 250},'
                                     ' "levels": {"fine": {"probes": {"vm_max": NaN}}}}')
    s, _, d = get(port, "/api/parts")
    assert s == 200 and any(p["part"] == "nan-part" for p in strict_json(d))
    s, _, d = get(port, "/api/parts/nan-part")
    assert s == 200 and strict_json(d)["results"]["sf"]["value"] is None


@pytest.mark.parametrize("field,value", [("sf_required", "inf"), ("sf_required", "1e999"), ("sf_required", "nan"), ("sf_required", "-inf")])
def test_create_part_refuses_non_finite(port, field, value):
    b = "XBOUNDARYX"
    fields = {"part": "inf-part", "title": "Inf", "objective": "min mass", field: value}
    body = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items()) + f"--{b}--\r\n"
    s, _, d = get(port, "/api/parts", "POST", body.encode(), {"Content-Type": f"multipart/form-data; boundary={b}"})
    assert s == 400 and field in strict_json(d)["errors"], (s, d)
    assert not (PARTS / "inf-part").exists()


def test_create_part_still_accepts_finite(port):
    b = "XBOUNDARYX"
    fields = {"part": "fin-part", "title": "Fin", "objective": "min mass", "sf_required": "1.5"}
    body = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items()) + f"--{b}--\r\n"
    s, _, d = get(port, "/api/parts", "POST", body.encode(), {"Content-Type": f"multipart/form-data; boundary={b}"})
    assert s == 201, d
    brief = json.loads((PARTS / "fin-part" / "brief.json").read_text())
    assert brief["sf_required"] == 1.5


# ---------- update check ----------
class FakeResp:
    def __init__(self, data): self.data = data
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self, n=-1): return self.data


def latest_with(monkeypatch, answer):
    calls = []

    def urlopen(request, timeout=None):
        calls.append(request.full_url)
        return FakeResp(answer)
    monkeypatch.setattr(srv.urllib.request, "urlopen", urlopen)
    srv._VERSION_CACHE.update(at=0.0, latest=None)
    return srv.latest_version(), calls


def test_update_check_opt_out_makes_no_request(monkeypatch):
    monkeypatch.setenv("RATCHET_NO_UPDATE_CHECK", "1")
    got, calls = latest_with(monkeypatch, b'{"version": "9.9.9"}')
    assert got is None and calls == []


@pytest.mark.parametrize("v", ["1.2.3", "0.1.0", "10.20.30", "2026.12.13"])
def test_update_check_accepts_plain_version(monkeypatch, v):
    monkeypatch.delenv("RATCHET_NO_UPDATE_CHECK", raising=False)
    got, calls = latest_with(monkeypatch, json.dumps({"version": v}).encode())
    assert got == v and calls == ["https://ratchetdesign.com/version.json"]


@pytest.mark.parametrize("v", ["99-get-it-at-evil.example", "1.2", "1.2.3.4", "v1.2.3", "1.2.3\n", " 1.2.3", "1.2.3-beta", "\u0661.\u0662.\u0663",
                               "12345.1.1", "", 3, None, ["1.2.3"], "1.2.3<script>"])
def test_update_check_refuses_anything_else(monkeypatch, v):
    monkeypatch.delenv("RATCHET_NO_UPDATE_CHECK", raising=False)
    got, calls = latest_with(monkeypatch, json.dumps({"version": v}).encode())
    assert got is None and len(calls) == 1, (v, got)


def test_api_version_makes_no_network_call_in_tests(port):
    s, _, d = get(port, "/api/version")
    assert s == 200 and strict_json(d)["latest"] is None
