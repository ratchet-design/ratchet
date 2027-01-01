"""Checks for the pre-release module fixes. Run from the repository folder: pixi run python -m pytest -q tests/test_modules_publish.py
contract.splice_report (one report-block writer, UTF-8), contract's .env reader (the stdio MCP server sees the same .env as pixi run start),
jobs.run_stage (a stage timeout kills the whole process tree), get_setup's console-save wording, the /u/<ticket> Host/Origin check,
import_step refusing UNC paths, export_part / export.py defaulting to neutral, and frame.py writing non-cp1252 names with PYTHONUTF8=0."""
import asyncio, json, os, subprocess, sys, textwrap, time
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import contract  # noqa: E402

NAME = "梁→AB ≥1"  # CJK, an arrow and >=: none of them is in cp1252


def env_no_utf8(**kw):
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    e["PYTHONUTF8"] = "0"
    e.update(kw)
    return e


# ---------------------------------------------------------------- contract.splice_report
def test_splice_report_appends_to_a_missing_file(tmp_path):
    p = tmp_path / "report.md"
    contract.splice_report(p, "engine", "body")
    assert p.read_text(encoding="utf-8") == "<!-- engine:begin -->\nbody\n<!-- engine:end -->\n"


def test_splice_report_appends_after_a_blank_line(tmp_path):
    p = tmp_path / "report.md"; p.write_text("# Title\n\n\n", encoding="utf-8")
    contract.splice_report(p, "dfm", "x")
    assert p.read_text(encoding="utf-8") == "# Title\n\n<!-- dfm:begin -->\nx\n<!-- dfm:end -->\n"


def test_splice_report_replaces_only_its_own_block(tmp_path):
    p = tmp_path / "report.md"
    contract.splice_report(p, "engine", "old engine")
    contract.splice_report(p, "dfm", "dfm text")
    contract.splice_report(p, "engine", "new engine")
    t = p.read_text(encoding="utf-8")
    assert t == "<!-- engine:begin -->\nnew engine\n<!-- engine:end -->\n<!-- dfm:begin -->\ndfm text\n<!-- dfm:end -->\n"  # the newlines after a replaced block are dropped (as before)
    assert t.count("engine:begin") == 1 and "old engine" not in t


def test_splice_report_reversed_markers_append_once(tmp_path):
    p = tmp_path / "report.md"; p.write_text("<!-- dfm:end -->\nmid\n<!-- dfm:begin -->\n", encoding="utf-8")
    contract.splice_report(p, "dfm", "BODY")
    t = p.read_text(encoding="utf-8")
    assert t.count("mid") == 1 and "<!-- dfm:begin -->\nBODY\n<!-- dfm:end -->" in t


def test_splice_report_fix_edits_the_rest_first(tmp_path):
    p = tmp_path / "report.md"; p.write_text("layout line\n", encoding="utf-8")
    contract.splice_report(p, "recon", "r", fix=lambda old: old.replace("layout line", "rebuilt"))
    assert p.read_text(encoding="utf-8") == "rebuilt\n\n<!-- recon:begin -->\nr\n<!-- recon:end -->\n"


def test_splice_report_writes_utf8_and_leaves_no_temp_file(tmp_path):
    p = tmp_path / "report.md"
    contract.splice_report(p, "frame", NAME)
    assert NAME.encode("utf-8") in p.read_bytes()
    assert [f.name for f in tmp_path.iterdir()] == ["report.md"]


# ---------------------------------------------------------------- .env
def test_load_env_file_rules(tmp_path, monkeypatch):
    for k in contract.ENV_KEYS + ("PARTS_DIR",): monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MCP_PORT", "9999")
    f = tmp_path / ".env"
    f.write_text("# comment\nRATCHET_HOME=\"C:/x y\"\nPARTS_DIR=/data/parts\nMCP_PORT=1234\nPORT=\nnot a line\nRUN_TIME_LIMIT_MIN='90'\n", encoding="utf-8")
    contract.load_env_file(f)
    assert os.environ["RATCHET_HOME"] == "C:/x y"  # quotes stripped
    assert "PARTS_DIR" not in os.environ  # not an ENV_KEY
    assert os.environ["MCP_PORT"] == "9999"  # the environment wins
    assert "PORT" not in os.environ  # an empty value sets nothing
    assert os.environ["RUN_TIME_LIMIT_MIN"] == "90"
    contract.load_env_file(tmp_path / "missing.env")  # no file: nothing happens


def test_contract_applies_its_env_file_at_import(tmp_path):
    """Every program imports contract before it reads a setting, so a .env next to it reaches the stdio MCP server and the console too."""
    (tmp_path / "contract.py").write_bytes((APP / "contract.py").read_bytes())
    (tmp_path / ".env").write_text(f"RATCHET_HOME={tmp_path / 'home'}\nRUN_TIME_LIMIT_MIN=2\n", encoding="utf-8")
    e = env_no_utf8(); [e.pop(k, None) for k in ("RATCHET_HOME", "PARTS_DIR", "RUN_TIME_LIMIT_MIN")]
    r = subprocess.run([sys.executable, "-c", "import contract; print(contract.parts_dir()); print(contract.RUN_LIMIT_S)"], cwd=tmp_path, env=e,
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [str(tmp_path / "home" / "parts"), "120.0"]


def test_mcp_server_and_console_read_contract_before_settings():
    m = (APP / "mcp_server.py").read_text(encoding="utf-8")
    assert m.index(" contract, ") < m.index("import server as console") < m.index('os.environ.get("MCP_PORT"')
    c = (APP / "console" / "server.py").read_text(encoding="utf-8")
    assert c.index("import contract") < c.index("PARTS = ")


# ---------------------------------------------------------------- jobs.run_stage
def test_run_stage_returns_the_exit_code():
    import jobs
    assert jobs.run_stage([sys.executable, "-c", "raise SystemExit(5)"]) == 5


def test_run_stage_timeout_kills_the_process_tree(tmp_path):
    import jobs, psutil
    pidf = tmp_path / "child.pid"
    script = textwrap.dedent(f"""
        import subprocess, sys, time
        c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        open({str(pidf)!r}, "w").write(str(c.pid)); time.sleep(120)""")
    t0 = time.time()
    with pytest.raises(subprocess.TimeoutExpired):
        jobs.run_stage([sys.executable, "-c", script], timeout=8)
    assert time.time() - t0 < 60
    gc = int(pidf.read_text())
    for _ in range(50):
        if not psutil.pid_exists(gc) or psutil.Process(gc).status() == psutil.STATUS_ZOMBIE: break
        time.sleep(0.1)
    assert not psutil.pid_exists(gc) or psutil.Process(gc).status() == psutil.STATUS_ZOMBIE, "the stage's child (ccx, gmsh) outlived the timeout"


# ---------------------------------------------------------------- MCP server
@pytest.fixture
def M(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import mcp_server
    monkeypatch.setattr(mcp_server.console, "PARTS", tmp_path)
    return mcp_server


def test_get_setup_names_a_console_save(M, tmp_path):
    pd = tmp_path / "p-01"; pd.mkdir()
    (pd / "setup.json").write_text(json.dumps({"analysis": "static"}), encoding="utf-8")
    assert "the last submit_job or the Ratchet page" in M.get_setup("p-01")
    M.console.append_log(pd, "Setup saved from the console", "console")
    out = M.get_setup("p-01")
    assert "last saved from the Ratchet page (the user's Setup tab)" in out, out


def _upload(M, host, origin=None):
    from starlette.requests import Request
    h = [(b"host", host.encode())] + ([(b"origin", origin.encode())] if origin else [])
    scope = {"type": "http", "method": "PUT", "path": "/u/p-01.x", "headers": h, "query_string": b"", "path_params": {"ticket": "p-01.x"}}
    async def body(): return {"type": "http.request", "body": b"", "more_body": False}
    return asyncio.run(M.upload(Request(scope, body)))


def test_upload_route_refuses_a_foreign_host_or_origin(M):
    ok = f"127.0.0.1:{M.PORT}"
    assert _upload(M, "evil.example").status_code == 403
    assert _upload(M, f"evil.example:{M.PORT}").status_code == 403
    assert _upload(M, ok, "http://evil.example").status_code == 403
    assert _upload(M, ok, "null").status_code == 403
    assert _upload(M, ok).status_code == 404  # passes the check, then the unknown ticket is refused
    assert _upload(M, f"localhost:{M.PORT}", f"http://localhost:{M.PORT}").status_code == 404


@pytest.mark.parametrize("p", [r"\\evil.example\s\x.step", "//evil.example/s/x.step", r"\\evil.example@SSL\DavWWWRoot\x.step", r"\\?\UNC\host\s\x.step"])
def test_import_step_refuses_unc_paths(M, p):
    with pytest.raises(M.ToolError, match="UNC"):
        asyncio.run(M.import_step(p))


def test_import_step_still_checks_local_paths(M, tmp_path):
    with pytest.raises(M.ToolError, match="absolute"):
        asyncio.run(M.import_step("relative.step"))
    with pytest.raises(M.ToolError, match="not an existing"):
        asyncio.run(M.import_step(str(tmp_path / "missing.step")))


def test_import_step_reads_variables_in_a_path(M, tmp_path, monkeypatch):
    v = "%RATCHET_T%" if os.name == "nt" else "$RATCHET_T"
    (tmp_path / "a.step").write_bytes(b"ISO-10303-21;\nEND-ISO-10303-21;\n"); monkeypatch.setenv("RATCHET_T", str(tmp_path))
    assert M.local_step(v + "/a.step")[0] == tmp_path / "a.step"
    with pytest.raises(M.ToolError, match="not an existing") as e: M.local_step(v + "/missing.step")
    assert str(tmp_path) not in str(e.value)
    monkeypatch.setenv("RATCHET_T", r"\\evil.example\s")
    with pytest.raises(M.ToolError, match="UNC"): M.local_step(v + "/x.step")


def test_export_defaults_to_neutral(M):
    m = (APP / "mcp_server.py").read_text(encoding="utf-8")
    assert 't = list(dict.fromkeys(targets or ("neutral",)))' in m
    e = (APP / "export.py").read_text(encoding="utf-8")
    assert 'targets = sys.argv[2:] or ["neutral"]' in e and "experimental" in M.export_part.__doc__


# ---------------------------------------------------------------- UTF-8 with PYTHONUTF8=0
def test_frame_writes_non_cp1252_names_with_utf8_mode_off(tmp_path):
    S = json.loads((APP / "parts" / "frame-cantilever" / "setup.json").read_text(encoding="utf-8"))
    f = S["frame"]; f["nodes"] = {"A": [0, 0, 0], NAME: [500, 0, 0]}
    f["members"][0].update(name=NAME, b=NAME); f["loads"][0]["node"] = NAME
    (tmp_path / "setup.json").write_text(json.dumps(S, ensure_ascii=False), encoding="utf-8")
    r = subprocess.run([sys.executable, str(APP / "frame.py"), str(tmp_path)], capture_output=True, env=env_no_utf8(), cwd=APP)
    out = r.stdout.decode("utf-8") + r.stderr.decode("utf-8")  # the console and job_status read the output as UTF-8
    assert r.returncode in (0, 1), out
    assert NAME in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert NAME in json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))["members"][0]["name"]


def test_owned_modules_open_text_as_utf8():
    """Every builtin open() in text mode and every read_text/write_text in the app modules names encoding="utf-8"."""
    import ast
    bad = []
    for f in sorted(APP.glob("*.py")) + [APP / "solver" / "ccx_speed.py", APP / "solver" / "mkl" / "build.py"]:
        for c in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if not isinstance(c, ast.Call): continue
            kws = {k.arg for k in c.keywords}
            if isinstance(c.func, ast.Name) and c.func.id == "open":
                mode = c.args[1] if len(c.args) > 1 else next((k.value for k in c.keywords if k.arg == "mode"), None)
                if not (isinstance(mode, ast.Constant) and "b" in str(mode.value)) and "encoding" not in kws: bad.append(f"{f.name}:{c.lineno}")
            elif isinstance(c.func, ast.Attribute) and c.func.attr in ("read_text", "write_text") and "encoding" not in kws: bad.append(f"{f.name}:{c.lineno}")
    assert not bad, bad
