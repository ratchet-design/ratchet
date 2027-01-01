"""What a run of a part's own script (cad/part.py) read, so the same script on the same files is not run a second time (engine.cad_current).

`with Reading(cad folder) as r: run the script`, then r.files() is {file: sha1 of its content as the script found it (None: it was not there)}, or None when the
script's shape can depend on something this cannot see: it writes a file, starts a program, asks for the time, for chance, for a folder's contents, or loads a
library not named here. None only costs the next run its build, so every doubt is a None.
The one question about a file it may ask is os.path.exists("params.json") (CONTRACT.md): what that file held, or that it was missing, is noted before the script runs."""
import ast, functools, hashlib, json, os, re, string, sys, threading
import contract
HERE = os.path.dirname(os.path.abspath(__file__))
KNOWN = {"build123d", "math", "json", "numpy", "os", "sys", "pathlib", "typing", "dataclasses", "itertools", "functools", "collections", "copy", "csv", "re", "operator", "enum", "__future__"}  # libraries that read nothing a script does not name
UNSURE = set("""random time datetime date environ getenv getenvb uuid secrets listdir scandir iterdir glob rglob walk exists lexists isfile isdir is_file is_dir stat lstat getmtime getsize
    eval exec compile __import__ importlib import_module ctypes ctypeslib input argv stdin modules path_hooks platform getcwd cwd home expanduser expandvars Mesher importers OCP Text import_svg import_svg_as_buildline_code
    system popen startfile fork urandom getpid cpu_count get_ipython memmap DataSource chdir fchdir""".split())
READERS = ("import_step", "import_brep", "import_stl")  # these read their file outside Python, where the hook below does not see it
_LIB = tuple(os.path.normcase(os.path.abspath(p)) + os.sep for p in {sys.prefix, sys.base_prefix, sys.exec_prefix})
_run = None  # the Reading that is on, one at a time and only on its own thread
_ready = False


def sha(f):  # None: there is no such file. One that cannot be read (locked) is an OSError, not a missing one
    try:
        with open(f, "rb") as h: return hashlib.sha1(h.read()).hexdigest()
    except FileNotFoundError: return None


def _library(f): f = os.path.normcase(f); return f.startswith(_LIB) or os.path.dirname(f) == os.path.normcase(HERE)


def _hook(event, args):
    r = _run
    if r is None or r.busy or r.thread != threading.get_ident(): return
    if event == "open":
        f, _, flags = args
        if not isinstance(f, (str, bytes, os.PathLike)): return
        r.busy = True
        try: r.saw(f, bool((flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC)))
        finally: r.busy = False
    elif event in ("os.mkdir", "os.rename") and "__pycache__" in str(args[0]): pass  # Python keeps the compiled copy of a module beside the script
    elif event.startswith(("subprocess.", "socket.", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.system", "os.remove", "os.rename", "os.mkdir", "os.chdir", "ctypes.dlopen", "winreg.")): r.sure = False


def _prepare():
    global _ready
    if _ready: return
    import build123d
    def seen(fn):
        @functools.wraps(fn)
        def read(*a, **k):
            r = _run; f = a[0] if a else next(iter(k.values()), None)
            if r is not None and r.thread == threading.get_ident():
                if isinstance(f, (str, bytes, os.PathLike)): r.saw(f, False)
                else: r.sure = False
            return fn(*a, **k)
        return read
    for n in READERS: setattr(build123d, n, seen(getattr(build123d, n)))
    sys.addaudithook(_hook); _ready = True


class Reading:
    def __init__(self, cadd): self.cadd = os.path.abspath(cadd); self.got = {}; self.sure = True; self.busy = False; self.thread = None

    def __enter__(self):
        global _run
        _prepare(); self.thread = threading.get_ident(); self.params = os.path.abspath("params.json")  # in the folder the script runs in
        try: self.before = sha(self.params)
        except OSError: self.before = "?"  # fits no file
        _run = self; return self

    def __exit__(self, *_):
        global _run
        _run = None

    def saw(self, f, writes):
        f = os.path.abspath(os.fsdecode(f)); d = os.path.dirname(f)
        if os.path.basename(d) == "__pycache__":  # a module's compiled copy stands for its source
            if writes: return
            f = os.path.join(os.path.dirname(d), os.path.basename(f).split(".")[0] + ".py")
        if _library(f): return
        if writes: self.sure = False
        elif f not in self.got:
            try: self.got[f] = sha(f)
            except OSError: self.sure = False

    def files(self):
        if not self.sure or not self.got: return None
        own = {os.path.splitext(os.path.basename(f))[0] for f in self.got if f.endswith(".py")}
        try:
            trees = [_tree(f) for f in self.got if f.endswith(".py")]; asks = {id(n.func) for t in trees for n in ast.walk(t) if _asks(n)}
            if not all(_plain(t, own, asks) for t in trees): return None
            if asks:
                if not all(_true_os(t, own) for t in trees) or {self.got.setdefault(self.params, self.before), sha(self.params)} != {self.before}: return None
        except (OSError, ValueError, SyntaxError): return None
        top = os.path.normcase(os.path.dirname(self.cadd)) + os.sep
        if any(os.path.normcase(os.path.abspath(m)) not in {os.path.normcase(f) for f in self.got} for m in [vars(x).get("__file__") if hasattr(x, "__dict__") else None for x in list(sys.modules.values())] if isinstance(m, str) and os.path.normcase(os.path.abspath(m)).startswith(top) and not _library(os.path.abspath(m))): return None  # a module of the part that an earlier run in this process loaded: not read now
        return {(os.path.relpath(f, self.cadd).replace(os.sep, "/") if os.path.normcase(f).startswith(top) else f): h for f, h in self.got.items()}


def _tree(f):
    with open(f, encoding="utf-8") as h: return ast.parse(h.read())


def _asks(n):
    """True for exactly the call os.path.exists("params.json")."""
    match n:
        case ast.Call(func=ast.Attribute(value=ast.Attribute(value=ast.Name(id="os"), attr="path"), attr="exists"), args=[ast.Constant(value="params.json")], keywords=[]): return True
    return False


def _true_os(tree, own):
    """True when `os` and `os.path` can only be Python's own in this script: a plain `import os`, and neither name given to anything else, in any way or as a text."""
    nodes = list(ast.walk(tree)); plain = {id(a) for n in nodes if isinstance(n, ast.Import) for a in n.names if a.name == "os" and not a.asname}
    for n in nodes:
        if isinstance(n, ast.ImportFrom) and n.names[0].name == "*" and (n.level or n.module not in KNOWN - {"sys"} or n.module in own): return False
        if id(n) in plain or isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Load): continue
        if any(v in ("os", "path") for _, x in ast.iter_fields(n) for v in (x if isinstance(x, list) else [x]) if isinstance(v, str)): return False
    return bool(plain) or not any(isinstance(n, ast.Name) and n.id == "os" for n in nodes)


def _plain(tree, own, asks):
    """True when the script names nothing whose answer can change while its files stay the same. own: the modules that lie beside it and were read. asks: its questions for params.json, which are fine."""
    for n in ast.walk(tree):
        if id(n) in asks: continue
        names = [n.id] if isinstance(n, ast.Name) else [n.attr] if isinstance(n, ast.Attribute) else [p for a in n.names for p in a.name.split(".")] if isinstance(n, (ast.Import, ast.ImportFrom)) else []
        if UNSURE.intersection(names): return False
        roots = [a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import) else [n.module.split(".")[0]] if isinstance(n, ast.ImportFrom) and n.module and not n.level else []
        if any(r not in KNOWN and r not in own for r in roots): return False
        if isinstance(n, ast.ImportFrom) and UNSURE.intersection((n.module or "").split(".")): return False
    return True


def same(files, cadd):
    """True when every file the script read is what it was then."""
    try: return bool(files) and all(sha(os.path.join(cadd, f)) == h for f, h in files.items())
    except OSError: return False  # one that cannot be read now


# --- a part that recon.py rebuilt from a topology layout. Its script writes files and loads the app, so the rule above never knows it; but it is always the same script
RECON_APP = ("recon", "export", "contract", "oskit", "cadload")  # the app's modules that build such a part
RECON_READS = ("part.py", "params.json", "recon.npz", "domain.step")  # what it reads in cad/ (domain.step: only a part whose base is imported)
_FIELDS = {"date": r"[-+:.\dT]+", "process": r"[\w .-]+", "knobs": r"(?:#.*\n?)+?"}  # the other values stand on one line


def _app(): return {n: sha(os.path.join(HERE, n + ".py")) for n in RECON_APP}
_APP = _app()  # as this process found them: a module that is loaded stays as it was when its file changes


def _recon_script(text):
    """The app folder written into a cad/part.py that is contract.PART_PY to the letter apart from its values, else None."""
    m = re.fullmatch("".join(re.escape(a) + (f"(?P<{n}>{_FIELDS.get(n, '.+')})" if n else "") for a, n, *_ in string.Formatter().parse(contract.PART_PY)), text)
    try: v = m and {**m.groupdict(), "knobs": contract.KNOBS[m["mode"]], "params": json.dumps(dict(json.loads(m["params"]))), "app": ast.literal_eval(m["app"])}
    except (KeyError, TypeError, ValueError, SyntaxError): return None
    return v["app"] if v and isinstance(v["app"], str) and contract.PART_PY.format(**v) == text else None


def recon_reads(cadd):
    """{file: sha1 (None: not there)} of all that shapes such a part, or None: another script, a file that cannot be read, or another recon.py than this app's could build it."""
    try:
        with open(os.path.join(cadd, "part.py"), encoding="utf-8") as h: app = _recon_script(h.read())
        if app is None or "DESIGNLOOP_APP" in os.environ: return None
        app = os.path.join(os.path.abspath(cadd), app)  # as Python in cad/ reads it: "/work" is on the drive of the part
        if os.path.exists(app) and not os.path.samefile(app, HERE): return None
        if any(os.path.normcase(os.path.abspath(getattr(sys.modules[n], "__file__", None) or "")) != os.path.normcase(os.path.join(HERE, n + ".py")) for n in RECON_APP if n in sys.modules): return None
        if any(e.is_dir() or os.path.splitext(e.name)[1] in (".py", ".pyc", ".pyd", ".so") and e.name not in ("part.py", "domain.py") for e in os.scandir(cadd)): return None  # Python could load it in the place of a library
        return {**{n: sha(os.path.join(cadd, n)) for n in RECON_READS}, **_APP} if _app() == _APP else None
    except (OSError, ValueError): return None


def recon_key(cadd, before):
    """cad/cad.key of such a part without its "step", for the shape that stands in cad/ now. before: recon_reads() from before it was built. None: build it (again)."""
    if not before or recon_reads(cadd) != before: return None
    try:
        made = {f: sha(os.path.join(cadd, f)) for f in ("features.json", "../recon.json")}
        with open(os.path.join(cadd, "../recon.json"), encoding="utf-8") as h: volume = json.load(h)["volume_mm3"]
        with open(os.path.join(cadd, "props.json"), encoding="utf-8") as h: props = {k: v for k, v in json.load(h).items() if k != "mass_kg"}  # the mass is each run's own
        if None in made.values() or not volume or volume != props["volume_mm3"]: return None  # recon.json does not have the volume of the STEP file: a build that was stopped halfway
        return {"recon": before, "made": {**made, "props.json": props}, "app": contract.version()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError): return None
