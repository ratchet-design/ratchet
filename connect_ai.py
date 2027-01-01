"""Connect your AI client to this copy of Ratchet: adds or removes the `ratchet` MCP entry in the config files of
Claude Desktop, Claude Code, Codex, Cursor, VS Code (GitHub Copilot) and Antigravity. Every other entry stays, and a copy
of a file is saved beside it before the file is changed. The installers ship this; in a clone it works the same.

    python connect_ai.py                          a small window with one button per client
    python connect_ai.py list
    python connect_ai.py add|remove <client>|--all [--only-ours]
    python connect_ai.py show                     the settings to paste into any other MCP app
"""
import copy, json, os, re, shutil, sys, time, tomllib
from pathlib import Path

NAME = "ratchet"
APP = Path(os.path.abspath(__file__)).parent  # not resolved: an installer's "current" link stays in the entry and outlives an update


class Refused(Exception):
    """The file is left as it is; the message says why."""


# ---------------------------------------------------------------- what we write
def python_exe():
    p = Path(sys.executable)  # the window runs under pythonw.exe; a client talks to python.exe over stdin and stdout
    return str(p.with_name("python.exe") if p.name.lower() == "pythonw.exe" else p)


def entry(client):
    """stdio: the client starts the server itself, so nothing has to be running first."""
    e = {"command": python_exe(), "args": [str(APP / "mcp_server.py"), "--stdio"]}
    more = {"claude-code": {"env": {}}, "cursor": {}, "vscode": {"tools": ["*"]}}  # these name the type; Copilot also which tools it may use
    if client == "codex": e["startup_timeout_sec"] = 60  # Codex waits 10 s by default; a first start takes about 12 s
    return {"type": "stdio", **e, **more[client]} if client in more else e


def generic():
    """The settings text for an MCP app that is not in CLIENTS. Nearly all of them read this shape."""
    return json.dumps({"mcpServers": {NAME: entry(None)}}, indent=2, ensure_ascii=False)


def ours(e):
    """True when the entry starts this copy of Ratchet."""
    n = lambda p: os.path.normcase(os.path.realpath(str(p)))
    a = e.get("args") if isinstance(e, dict) else None
    return isinstance(a, list) and any(n(x) == n(APP / "mcp_server.py") for x in a)


# ---------------------------------------------------------------- where the clients keep it
def home(): return Path.home()


def env_dir(name, default):
    return Path(os.environ.get(name) or default)


def claude_desktop():
    """(found, config files). Windows has two installs: the classic one reads %APPDATA%, the packaged (MSIX) one sees
    its own copy of it first and %APPDATA% only for files it has no copy of."""
    if os.name != "nt":
        d = home() / "Library/Application Support/Claude" if sys.platform == "darwin" else env_dir("XDG_CONFIG_HOME", home() / ".config") / "Claude"
        return d.is_dir(), [d / "claude_desktop_config.json"]
    classic = env_dir("APPDATA", home() / "AppData/Roaming") / "Claude"
    packaged = [p / "LocalCache/Roaming/Claude" for p in sorted(env_dir("LOCALAPPDATA", home() / "AppData/Local").glob("Packages/Claude_*"))]
    files = [d / "claude_desktop_config.json" for d in [*packaged, classic]]
    there = [f for f in files if f.is_file()]
    return bool(packaged) or classic.is_dir(), there or files[:1]


def claude_code():
    d = os.environ.get("CLAUDE_CONFIG_DIR")
    f = Path(d) / ".claude.json" if d else home() / ".claude.json"
    return f.is_file() or (home() / ".claude").is_dir() or bool(shutil.which("claude")), [f]


def codex():
    d = env_dir("CODEX_HOME", home() / ".codex")
    return d.is_dir() or bool(shutil.which("codex")), [d / "config.toml"]


def cursor():
    d = home() / ".cursor"
    return d.is_dir() or bool(shutil.which("cursor")), [d / "mcp.json"]


def vscode():
    """GitHub Copilot in VS Code reads the file of the Copilot command line, so one entry serves both."""
    d = env_dir("COPILOT_HOME", home() / ".copilot")
    user = (env_dir("APPDATA", home() / "AppData/Roaming") if os.name == "nt" else home() / "Library/Application Support" if sys.platform == "darwin"
            else env_dir("XDG_CONFIG_HOME", home() / ".config")) / "Code/User"
    return d.is_dir() or user.is_dir() or bool(shutil.which("code")), [d / "mcp-config.json"]


def antigravity():
    new, old = home() / ".gemini/config", home() / ".gemini/antigravity"
    f = new / "mcp_config.json"
    if not f.is_file() and (old / "mcp_config.json").is_file(): f = old / "mcp_config.json"
    return new.is_dir() or old.is_dir(), [f]


CLIENTS = {"claude-desktop": ("Claude Desktop", claude_desktop), "claude-code": ("Claude Code", claude_code),
           "codex": ("Codex", codex), "cursor": ("Cursor", cursor), "vscode": ("VS Code (GitHub Copilot)", vscode),
           "antigravity": ("Antigravity", antigravity)}


# ---------------------------------------------------------------- the two file formats
def read(path):
    try: return path.read_bytes().decode("utf-8-sig")
    except FileNotFoundError: return ""
    except (OSError, UnicodeDecodeError) as ex: raise Refused(f"{path} cannot be read: {ex}")


def parse(path, text):
    """The whole file as data."""
    try:
        d = tomllib.loads(text) if path.suffix == ".toml" else json.loads(text) if text.strip() else {}
    except ValueError as ex: raise Refused(f"{path} is not valid {path.suffix[1:].upper()}, so it was left alone: {ex}")
    key = "mcp_servers" if path.suffix == ".toml" else "mcpServers"
    if not isinstance(d, dict) or not isinstance(d.get(key, {}), dict): raise Refused(f"{path} has an unexpected shape, so it was left alone")
    return d


def servers(path, data):
    return data.get("mcp_servers" if path.suffix == ".toml" else "mcpServers") or {}


def header_keys(line):
    """The key path of a TOML table header line, else None."""
    m = re.match(r"\s*(\[\[?.*?\]\]?)\s*(#.*)?$", line.rstrip("\r\n"))
    if not m: return None
    try: d = tomllib.loads(m[1])
    except ValueError: return None
    keys = []
    while isinstance(d, (dict, list)) and d:
        if isinstance(d, list): d = d[0]; continue
        k = next(iter(d)); keys.append(k); d = d[k]
    return keys


def after(block):
    """The comments and blank lines at the end of a table's lines: they belong to what follows it."""
    i = len(block)
    while i and (not block[i - 1].strip() or block[i - 1].lstrip().startswith("#")): i -= 1
    return block[i:]


def new_toml(path, text, data, value):
    """The file's text with [mcp_servers.ratchet] taken out, and put back with `value` when there is one. Comments and
    order stay. The result is read again and compared, so a layout this does not understand is refused, not damaged."""
    nl = "\r\n" if "\r\n" in text else "\n"
    out, block, skip = [], [], False
    for line in text.splitlines(keepends=True):
        keys = header_keys(line)
        if keys is not None:
            if skip: out += after(block)
            skip, block = keys[:2] == ["mcp_servers", NAME], []
        (block if skip else out).append(line)
    if skip: out += after(block)
    new = "".join(out)
    if value:
        if new and not new.endswith("\n"): new += nl
        if new.strip(): new = new.rstrip("\r\n") + nl * 2
        new += nl.join([f"[mcp_servers.{NAME}]", *(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in value.items())]) + nl
    want = copy.deepcopy(data)
    s = want.get("mcp_servers", {}); s.pop(NAME, None)
    if value: s[NAME] = value
    if s: want["mcp_servers"] = s
    else: want.pop("mcp_servers", None)
    try: got = tomllib.loads(new)
    except ValueError: got = None
    if got is not None and got.get("mcp_servers") == {}: del got["mcp_servers"]
    if got != want: raise Refused(f"{path} writes its MCP servers in a way this cannot change safely. Edit the `{NAME}` entry by hand.")
    return new


def new_json(text, data, value):
    d = copy.deepcopy(data)
    if value: d.setdefault("mcpServers", {})[NAME] = value
    else: d.get("mcpServers", {}).pop(NAME, None)
    new = json.dumps(d, indent=2, ensure_ascii=False)
    try: new.encode("utf-8")
    except UnicodeEncodeError: new = json.dumps(d, indent=2)  # a lone surrogate from a chat history: keep it escaped
    if text.endswith("\n"): new += "\n"
    return new.replace("\n", "\r\n") if "\r\n" in text else new


def backup(path):
    stamp, n = time.strftime("%Y%m%d-%H%M%S"), 1
    b = path.with_name(f"{path.name}.ratchet-backup-{stamp}")
    while b.exists(): n += 1; b = path.with_name(f"{path.name}.ratchet-backup-{stamp}-{n}")
    shutil.copy2(path, b)
    return b


def change(path, value):
    """Writes (value) or removes (None) the entry in one file. Returns the backup's path, None when there was no file."""
    path = Path(os.path.realpath(path))  # a linked config stays a link
    text = read(path)
    data = parse(path, text)
    if not value and NAME not in servers(path, data): return None
    new = new_toml(path, text, data, value) if path.suffix == ".toml" else new_json(text, data, value)
    saved = None
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file(): saved = backup(path)
    tmp = path.with_name(path.name + ".ratchet-tmp")
    tmp.write_bytes(new.encode("utf-8"))
    if saved: shutil.copymode(path, tmp)
    os.replace(tmp, path)
    return saved


# ---------------------------------------------------------------- what the window and the command line do
def state(client):
    """'connected' (to this copy), 'other' (a `ratchet` entry that starts something else), 'off', 'missing' (the client
    is not on this PC), or an error sentence."""
    found, files = CLIENTS[client][1]()
    try: have = [e for f in files if (e := servers(f, parse(f, read(f))).get(NAME)) is not None]
    except Refused as ex: return str(ex)
    if have: return "connected" if all(ours(e) for e in have) else "other"
    return "off" if found else "missing"


def add(client):
    found, files = CLIENTS[client][1]()
    if not found: raise Refused(f"{CLIENTS[client][0]} was not found on this PC")
    return [b for f in files if (b := change(f, entry(client)))]


def remove(client, only_ours=False):
    saved = []
    for f in CLIENTS[client][1]()[1]:
        if only_ours and not ours(servers(f, parse(f, read(f))).get(NAME)): continue
        if b := change(f, None): saved.append(b)
    return saved


# ---------------------------------------------------------------- the window
WORDS = {"connected": ("Connected", "Remove"), "off": ("Not connected", "Connect"), "missing": ("Not found on this PC", None),
         "other": ("Connected to another Ratchet", "Use this one")}


def window():
    import tkinter as tk
    from tkinter import ttk, messagebox
    if os.name == "nt":
        import ctypes
        try: ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (OSError, AttributeError): pass
    sys.path.insert(0, str(APP))
    import desktop
    desktop.set_app_id()  # before the first window: the taskbar shows Ratchet, not Python
    root = tk.Tk(); root.title("Connect your AI to Ratchet"); root.resizable(False, False); desktop.brand_tk(root)
    box = ttk.Frame(root, padding=18); box.grid()
    ttk.Label(box, text="Optional: your AI app can do the steps in Ratchet for you. Connect the ones you use.").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
    rows, fresh = {}, set()  # fresh: connected in this window, so the app has not read it yet

    def click(client):
        try:
            s = state(client)
            if s not in WORDS: raise Refused(s)
            if s == "connected": remove(client); fresh.discard(client)
            else: add(client); fresh.add(client)
        except (Refused, OSError) as ex: messagebox.showerror("Ratchet", str(ex), parent=root)
        show()

    def show():
        for client, (label, button) in rows.items():
            s = state(client); words, action = WORDS.get(s, ("Cannot read its settings file", "Show why"))
            if s == "connected" and client in fresh: words = "Connected. Restart the app now."
            label.config(text=words)
            if action: button.config(text=action); button.state(["!disabled"])
            else: button.config(text="Connect"); button.state(["disabled"])

    for i, (client, (title, _)) in enumerate(CLIENTS.items(), 1):
        ttk.Label(box, text=title).grid(row=i, column=0, sticky="w", pady=4)
        label = ttk.Label(box, width=32); label.grid(row=i, column=1, sticky="w", padx=12)
        button = ttk.Button(box, command=lambda c=client: click(c), width=14); button.grid(row=i, column=2)
        rows[client] = (label, button)
    n = len(rows) + 1
    ttk.Label(box, text="Another MCP app").grid(row=n, column=0, sticky="w", pady=4)
    other = ttk.Label(box, text="Paste into its MCP settings", width=32); other.grid(row=n, column=1, sticky="w", padx=12)

    def copy_generic():
        root.clipboard_clear(); root.clipboard_append(generic())
        other.config(text="Copied. Paste, then restart the app.")
    ttk.Button(box, text="Copy settings", command=copy_generic, width=14).grid(row=n, column=2)
    ttk.Label(box, text="A copy of each settings file is saved beside it before a change.\n"
              "Codex, Cursor, VS Code and Antigravity are not tried with the real programs yet.",
              foreground="#555").grid(row=n + 1, column=0, columnspan=3, sticky="w", pady=(12, 8))
    ttk.Button(box, text="Close", command=root.destroy, width=14).grid(row=n + 2, column=2)
    show()
    root.lift(); root.attributes("-topmost", True); root.after(500, lambda: root.attributes("-topmost", False))
    root.mainloop()


def main(argv):
    if not argv: window(); return 0
    if argv[0] == "list":
        for c, (title, _) in CLIENTS.items(): print(f"{c}: {state(c)}")
        return 0
    if argv == ["show"]: print(generic()); return 0
    flags = {a for a in argv[1:] if a.startswith("--")}
    names = list(CLIENTS) if "--all" in flags else [a for a in argv[1:] if not a.startswith("--")]
    if argv[0] not in ("add", "remove") or not names or any(n not in CLIENTS for n in names): print(__doc__); return 2
    rc = 0
    for n in names:
        try:
            if argv[0] == "add":
                if "--all" in flags and not CLIENTS[n][1]()[0]: continue
                saved = add(n)
            else: saved = remove(n, "--only-ours" in flags)
            print(f"{n}: {state(n)}" + "".join(f"\n  copy of the old file: {b}" for b in saved))
        except (Refused, OSError) as ex: print(f"{n}: {ex}"); rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
