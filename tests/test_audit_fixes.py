"""Regressions of the audit of 2026-12-26: locks of the CAD links, a replaced event log, temporary files, process trees, warmed workers, push.py's address, large uploads.
Run from the app folder: pixi run python -m pytest tests/test_audit_fixes.py"""
import io, json, os, subprocess, sys, tempfile, threading, time, tracemalloc
from pathlib import Path

import pytest

TMP = Path(tempfile.mkdtemp(prefix="audit-fixes-"))
for k, v in {"PARTS_DIR": str(TMP / "parts"), "DATA_HOME": str(TMP), "ENGINE_LOCK": str(TMP / "engine.lock"), "RATCHET_NO_UPDATE_CHECK": "1"}.items(): os.environ.setdefault(k, v)
Path(os.environ["PARTS_DIR"]).mkdir(parents=True, exist_ok=True)
import oskit  # before numpy
import cadlink, cadscript, check, events, export
from console import server


# ---------------------------------------------------------------- 1. cadlink
class FakeBridge:
    made = []
    def __init__(self, cad): time.sleep(0.02); self.up = True; self.closed = 0; FakeBridge.made.append(self)
    def alive(self): return self.up
    def close(self): cadlink.lock("a", "lock"); self.closed += 1; self.up = False  # needs _L: a close under it would hang


@pytest.fixture
def bridges(monkeypatch):
    FakeBridge.made = []; monkeypatch.setattr(cadlink, "Bridge", FakeBridge); monkeypatch.setattr(cadlink, "_BRIDGES", {}); monkeypatch.setattr(cadlink, "_LOCKS", {})


def together(n, fn):
    out, gate = [], threading.Barrier(n)
    def go(i): gate.wait(); out.append(fn(i))
    T = [threading.Thread(target=go, args=(i,), daemon=True) for i in range(n)]
    for t in T: t.start()
    for t in T: t.join(10); assert not t.is_alive(), "deadlock"
    return out


def test_one_bridge_for_many_threads_and_a_dead_one_is_replaced(bridges):
    got = together(12, lambda i: cadlink.bridge("onshape", "p"))
    assert len(FakeBridge.made) == 1 and sum(fresh for _, fresh in got) == 1
    dead = FakeBridge.made[0]; dead.up = False
    b, fresh = cadlink.bridge("onshape", "p"); assert fresh and b is not dead
    end = time.time() + 5
    while not dead.closed and time.time() < end: time.sleep(0.01)
    assert dead.closed == 1


def test_close_all_from_two_threads_closes_each_once(bridges):
    for p in "abcdef": cadlink.bridge("onshape", p)
    together(2, lambda i: cadlink.close_all())
    assert not cadlink._BRIDGES and [b.closed for b in FakeBridge.made] == [1] * 6


def waits(first, second):
    """Whether `second` has to wait while `first` is held."""
    inside = threading.Event()
    def go():
        with cadlink.held(*second): inside.set()
    with cadlink.held(*first): t = threading.Thread(target=go, daemon=True); t.start(); out = not inside.wait(0.3)
    t.join(5); assert inside.is_set(); return out


def test_onshape_waits_for_its_part_and_document_only(bridges):
    a, b = (f"https://cad.onshape.com/documents/{c * 24}/w/{'1' * 24}/e/{'2' * 24}" for c in "ab")
    assert not waits(("onshape", "p", a), ("onshape", "q", b))
    assert waits(("onshape", "p", a), ("onshape", "q", a))  # the other part's change would be in this one's STEP
    assert waits(("onshape", "p", a), ("onshape", "p", b))
    assert waits(("solidworks", "p"), ("solidworks", "q"))
    assert not waits(("solidworks", "p"), ("onshape", "p", a))


# ---------------------------------------------------------------- 2. events
def log(pd, *names): return b"".join(json.dumps({"id": i, "what": n}).encode() + b"\n" for i, n in enumerate(names, 1))
def whats(pd): return [l["what"] for l in events.lines(pd)]


@pytest.mark.parametrize("how", ["replaced", "written in place"])
@pytest.mark.parametrize("old", [True, False])
def test_replaced_log_is_read_again(tmp_path, how, old):
    f = tmp_path / events.LOG; at = time.time_ns() - 10 ** 12
    def put(b, k):
        if how == "replaced": g = tmp_path / "new"; g.write_bytes(b); os.replace(g, f)
        else: f.write_bytes(b)
        if old: os.utime(f, ns=(at + k * 10 ** 9,) * 2)
    put(log(tmp_path, "aa", "bb"), 0); assert whats(tmp_path) == ["aa", "bb"]
    put(log(tmp_path, "xx", "yy"), 1); assert whats(tmp_path) == ["xx", "yy"]  # the same size
    put(log(tmp_path, "zz", "yy", "ww"), 2); assert whats(tmp_path) == ["zz", "yy", "ww"]  # larger, only the first line differs
    put(log(tmp_path, "k"), 3); assert whats(tmp_path) == ["k"]
    f.unlink(); assert whats(tmp_path) == []


def test_added_lines_only_are_parsed(tmp_path, monkeypatch):
    f = tmp_path / events.LOG; f.write_bytes(log(tmp_path, "a", "b") + b'{"id": 3, "wh'); assert whats(tmp_path) == ["a", "b"]
    n = []; real = json.loads; monkeypatch.setattr(events.json, "loads", lambda s, *a, **k: (n.append(s), real(s, *a, **k))[1])
    with open(f, "ab") as h: h.write(b'at": "c"}\n')
    assert whats(tmp_path) == ["a", "b", "c"] and len(n) == 1


# ---------------------------------------------------------------- 3. the picture of a setup
def test_setup_picture_leaves_no_folder(tmp_path, monkeypatch):
    import PIL.Image, mcp_server as ms
    monkeypatch.setattr(ms.tempfile, "mkdtemp", lambda prefix="": (d := tmp_path / prefix, d.mkdir())[0])
    monkeypatch.setattr(ms.setuppic, "draw", lambda S, vz, f: PIL.Image.new("RGB", (40, 30), "red").save(f))
    text, pic = ms.with_setup_picture("ok", {}, {}); assert not [*tmp_path.iterdir()]
    assert PIL.Image.open(io.BytesIO(pic.data)).size == (40, 30)  # the bytes are in the reply, the file is gone
    monkeypatch.setattr(ms.setuppic, "draw", lambda *a: 1 / 0)
    assert ms.with_setup_picture("ok", {}, {}) == ["ok"] and not [*tmp_path.iterdir()]


# ---------------------------------------------------------------- 4. oskit
def test_kill_tree_goes_on_past_a_refused_process(monkeypatch):
    import psutil
    killed, waited = [], []
    class P:
        def __init__(self, pid): self.pid = pid
        def children(self, recursive): return [P(2), P(3), P(4)]
        def kill(self):
            if self.pid == 2: raise psutil.AccessDenied(2)
            if self.pid == 3: raise psutil.NoSuchProcess(3)
            killed.append(self.pid)
    monkeypatch.setattr(psutil, "Process", P); monkeypatch.setattr(psutil, "wait_procs", lambda L, timeout: waited.extend(p.pid for p in L))
    assert oskit.kill_tree(1) and killed == waited == [1, 4]
    def no(self, recursive): raise psutil.AccessDenied(1)
    killed.clear(); monkeypatch.setattr(P, "children", no); assert oskit.kill_tree(1) and killed == [1]


@pytest.mark.parametrize("where", ["fsync", "replace"])
def test_save_leaves_no_half_file(tmp_path, monkeypatch, where):
    f = tmp_path / "a.json"; f.write_text("old")
    def bad(*a): raise OSError(28, "No space left on device") if where == "fsync" else ValueError("odd")
    monkeypatch.setattr(oskit.os, where, bad)
    with pytest.raises((OSError, ValueError)): oskit.save(f, "new")
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"] and f.read_text() == "old"


def test_faces_timeout_takes_the_whole_tree(tmp_path, monkeypatch):
    """Item 5: the engine's own children end too, and the AI gets a sentence."""
    pd = tmp_path / "p"; (pd / "cad").mkdir(parents=True); pid = tmp_path / "pid"
    child = f"import subprocess,sys,time; c=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); open({str(pid)!r},'w').write(str(c.pid)); time.sleep(60)"
    real = subprocess.Popen; monkeypatch.setattr(cadscript.subprocess, "Popen", lambda cmd, **k: real([sys.executable, "-c", child], **k) if "faces" in cmd else real(cmd, **k))
    monkeypatch.setattr(cadscript, "tried", lambda side: {"handles": {}, "diag": 1, "notes": []}); monkeypatch.setattr(cadscript, "leave", lambda *a: None)
    monkeypatch.setattr(cadscript, "trouble", lambda s: ""); monkeypatch.setattr(cadscript, "FACES_S", 3)
    with pytest.raises(events.Refused, match="longer than 3 s"): cadscript.submit(pd, "x", [{"name": "L", "label": "Length", "value": 10, "min": 5, "max": 20, "step": 1}])
    import psutil; assert not psutil.pid_exists(int(pid.read_text())) and not (pd / "cad" / "part.py").exists()


# ---------------------------------------------------------------- 6. check
def test_solver_folder_counts_as_code(tmp_path, monkeypatch):
    assert (check.APP / "solver" / "ccx_speed.py").name in [n for n, _ in check.code_time()]
    monkeypatch.setattr(check, "APP", tmp_path); (tmp_path / "console").mkdir(); check.code_time()  # no solver folder: no error
    (tmp_path / "solver").mkdir(); f = tmp_path / "solver" / "a.py"; f.write_text("1"); was = check.code_time()
    os.utime(f, ns=(1, 1)); assert check.code_time() != was


# ---------------------------------------------------------------- 7. push.py
@pytest.mark.parametrize("url, fine", [("https://cad.onshape.com", True), ("https://x.onshape.com/", True), ("http://127.0.0.1:9", True), ("http://localhost:9", True), ("http://[::1]:9", True),
                                       ("http://cad.onshape.com", False), ("http://localhost.evil.com", False), ("http://localhost@evil.com", False), ("ftp://127.0.0.1", False), ("cad.onshape.com", False), ("http://[bad", False)])
def test_push_sends_keys_over_https_only(tmp_path, url, fine):
    f = tmp_path / "push.py"; f.write_text(export.PUSH_PY, encoding="utf-8")  # no keys and no features.json: a good address stops at the keys, before any request
    r = subprocess.run([sys.executable, str(f)], env={**{k: v for k, v in os.environ.items() if not k.startswith("ONSHAPE_")}, "ONSHAPE_BASE_URL": url}, capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and ("set ONSHAPE_ACCESS_KEY" if fine else "ONSHAPE_BASE_URL") in r.stderr, r.stderr


# ---------------------------------------------------------------- 8. uploads
CT = 'multipart/form-data; boundary="Bnd"'
BODY = (b'--Bnd\r\nContent-Disposition: form-data; name="title"\r\n\r\n H\xc3\xa9 \r\n'
        b'--Bnd\r\nContent-Disposition: form-data; name="f"; filename="a.step"\r\nContent-Type: application/octet-stream\r\n\r\nx\r\n--Bndless\r\n y--Bnd\r\n\x00\xff\n\r\n'
        b'--Bnd\r\nContent-Disposition: form-data; name="none"; filename=""\r\n\r\n\r\n'
        b'--Bnd\r\nContent-Disposition: form-data; name="b"; filename="b.step"\r\nContent-Transfer-Encoding: base64\r\n\r\naGk=\r\n--Bnd--\r\n')
WANT = ({"title": "Hé"}, [("f", "a.step", b"x\r\n--Bndless\r\n y--Bnd\r\n\x00\xff\n"), ("b", "b.step", b"hi")])


def test_multipart_from_bytes_and_from_a_file():
    assert server.parse_multipart(CT, BODY) == WANT
    with tempfile.TemporaryFile() as f:
        f.write(BODY); f.flush(); assert server.parse_multipart(CT, f) == WANT
        assert server.parse_multipart(CT, f, 3)[1][0][2] == WANT[1][0][2][:4]
    with tempfile.TemporaryFile() as f: assert server.parse_multipart(CT, f) == ({}, [])
    assert server.parse_multipart("multipart/form-data", BODY) == ({}, [])


class Post:
    """What the route needs of a request."""
    def __init__(self, body, n=None): self.headers = {"Content-Length": str(len(body) if n is None else n), "Content-Type": CT}; self.rfile = io.BytesIO(body); self.reads = []; read = self.rfile.read; self.rfile = type("R", (), {"read": lambda _, k: (self.reads.append(k), read(k))[1]})()


def post(monkeypatch, body, n=None):
    got = []; h = object.__new__(server.H); p = Post(body, n); h.headers, h.rfile, h.path, h.command = p.headers, p.rfile, "/api/parts", "POST"; h.server = type("S", (), {"server_address": ("127.0.0.1", server.PORT)})
    h.send = lambda code, obj, *a, **k: got.append((code, obj)); h.headers.update({"Host": f"127.0.0.1:{server.PORT}"})
    h.route("POST"); return got[0], p.reads


def test_upload_goes_through_a_file(monkeypatch):
    open_, files = tempfile.TemporaryFile, []; monkeypatch.setattr(server.tempfile, "TemporaryFile", lambda *a, **k: (files.append(open_(*a, **k)), files[-1])[1])
    seen = []; monkeypatch.setattr(server, "create_part", lambda fields, F: (seen.append((fields, [(n, fn, len(d)) for n, fn, d in F])), (201, {}))[1])
    big = 40 << 20; body = b'--Bnd\r\nContent-Disposition: form-data; name="part_model"; filename="a.step"\r\n\r\n' + bytes(big) + b"\r\n--Bnd--\r\n"
    monkeypatch.setattr(server, "MAX_UPLOAD", 1 << 20); tracemalloc.start()
    try: (code, _), reads = post(monkeypatch, body); peak = tracemalloc.get_traced_memory()[1]
    finally: tracemalloc.stop()
    assert code == 201 and seen == [({}, [("part_model", "a.step", (1 << 20) + 1)])]  # one byte over the limit: create_part refuses it
    assert max(reads) <= 1 << 20 and peak < 8 << 20, peak
    assert len(files) == 1 and files[0].closed
    (code, obj), _ = post(monkeypatch, body[:1000], len(body)); assert code == 400 and "cut off" in obj["errors"]["_"] and files[1].closed and len(seen) == 1
