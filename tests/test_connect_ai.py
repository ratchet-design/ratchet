"""connect_ai.py: the `ratchet` entry goes into and out of each client's config, everything else stays, a copy is made
first. Runs in a made-up home folder: never the real one."""
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import connect_ai as c  # noqa: E402

CODEX = '''# my settings
model = "x"   # keep

[mcp_servers.other]
command = "a"

[mcp_servers.ratchet]
url = "http://127.0.0.1:8081/mcp"
[mcp_servers.ratchet.env]
A = "1"

# about projects
[projects.'C:\\work']
trust_level = "trusted"
'''


@pytest.fixture
def home(tmp_path, monkeypatch):
    for k in ("HOME", "USERPROFILE"): monkeypatch.setenv(k, str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    for k in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "COPILOT_HOME"): monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(c.shutil, "which", lambda name: None)
    return tmp_path


def test_nothing_installed(home):
    assert [c.state(n) for n in c.CLIENTS] == ["missing"] * 6
    assert c.main(["add", "--all"]) == 0 and not list(home.iterdir())


def test_json_clients_keep_every_other_entry(home):
    old = {"numStartups": 3, "note": "é \ud83d", "mcpServers": {"mine": {"command": "x"}}, "projects": {"p": {}}}
    f = home / ".claude.json"
    f.write_text(json.dumps(old), encoding="utf-8")
    saved = c.add("claude-code")
    new = json.loads(f.read_text(encoding="utf-8"))
    assert c.state("claude-code") == "connected" and new["mcpServers"]["ratchet"]["type"] == "stdio"
    assert new["mcpServers"].pop("ratchet") and new == old
    assert len(saved) == 1 and json.loads(saved[0].read_text(encoding="utf-8")) == old
    c.remove("claude-code")
    assert json.loads(f.read_text(encoding="utf-8")) == old and c.state("claude-code") == "off"


def test_codex_toml_keeps_comments_and_tables(home):
    f = home / ".codex" / "config.toml"
    f.parent.mkdir(); f.write_bytes(CODEX.encode())
    assert c.state("codex") == "other"
    c.remove("codex", only_ours=True)
    assert f.read_bytes().decode() == CODEX  # not ours: the uninstaller leaves it
    c.add("codex")
    text = f.read_bytes().decode(); d = tomllib.loads(text)
    assert d["mcp_servers"] == {"other": {"command": "a"}, "ratchet": c.entry("codex")} and c.state("codex") == "connected"
    assert d["mcp_servers"]["ratchet"]["startup_timeout_sec"] == 60 and "\nstartup_timeout_sec = 60\n" in text  # its own 10 s are too short for a first start
    assert all("startup_timeout_sec" not in c.entry(n) for n in [None, *c.CLIENTS] if n != "codex")
    assert "# keep" in text and "# about projects\n[projects." in text and d["projects"] == {"C:\\work": {"trust_level": "trusted"}}
    c.remove("codex", only_ours=True)
    assert tomllib.loads(f.read_text(encoding="utf-8"))["mcp_servers"] == {"other": {"command": "a"}}


def test_a_file_that_cannot_be_changed_safely_is_left_alone(home):
    f = home / ".codex" / "config.toml"
    f.parent.mkdir()
    for bad in ('mcp_servers = { ratchet = { command = "y" } }\n', "not toml [\n"):
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(c.Refused): c.add("codex")
        assert f.read_text(encoding="utf-8") == bad and list(f.parent.iterdir()) == [f]


@pytest.mark.skipif(sys.platform != "win32", reason="the packaged Claude Desktop is a Windows thing")
def test_claude_desktop_packaged_and_classic(home):
    packaged = home / "Local/Packages/Claude_abc/LocalCache/Roaming/Claude"
    packaged.mkdir(parents=True)
    classic = home / "Roaming/Claude/claude_desktop_config.json"
    classic.parent.mkdir(parents=True); classic.write_text('{"mcpServers": {"k": {"command": "k"}}}', encoding="utf-8")
    c.add("claude-desktop")  # the packaged app reads the classic file while it has none of its own: making one would hide `k`
    assert set(json.loads(classic.read_text(encoding="utf-8"))["mcpServers"]) == {"k", "ratchet"}
    assert not (packaged / "claude_desktop_config.json").exists()


def test_antigravity_new_file(home):
    (home / ".gemini/config").mkdir(parents=True)
    assert c.add("antigravity") == []  # no file before: nothing to copy
    assert json.loads((home / ".gemini/config/mcp_config.json").read_text(encoding="utf-8")) == {"mcpServers": {"ratchet": c.entry("antigravity")}}


def test_cursor_keeps_its_other_servers(home):
    f = home / ".cursor/mcp.json"
    f.parent.mkdir(); f.write_text('{"mcpServers": {"mine": {"url": "http://x"}}}', encoding="utf-8")
    assert c.state("cursor") == "off" and len(c.add("cursor")) == 1 and c.state("cursor") == "connected"
    new = json.loads(f.read_text(encoding="utf-8"))["mcpServers"]
    assert new["mine"] == {"url": "http://x"} and new["ratchet"]["type"] == "stdio" and new["ratchet"]["args"][-1] == "--stdio"
    c.remove("cursor")
    assert json.loads(f.read_text(encoding="utf-8")) == {"mcpServers": {"mine": {"url": "http://x"}}}


def test_vscode_writes_the_copilot_file(home, monkeypatch):
    monkeypatch.setattr(c.shutil, "which", lambda name: "code" if name == "code" else None)
    assert c.state("vscode") == "off" and c.add("vscode") == []
    e = json.loads((home / ".copilot/mcp-config.json").read_text(encoding="utf-8"))["mcpServers"]["ratchet"]
    assert e["type"] == "stdio" and e["tools"] == ["*"] and c.state("vscode") == "connected"
    monkeypatch.setenv("COPILOT_HOME", str(home / "elsewhere"))
    c.add("vscode")
    assert (home / "elsewhere/mcp-config.json").is_file()


def test_show_prints_settings_for_any_other_app(home, capsys):
    assert c.main(["show"]) == 0
    e = json.loads(capsys.readouterr().out)["mcpServers"]["ratchet"]
    assert Path(e["args"][0]).name == "mcp_server.py" and e["args"][1:] == ["--stdio"] and not list(home.iterdir())
