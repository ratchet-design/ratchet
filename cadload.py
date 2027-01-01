"""The CAD kernel's Python side (build123d) without the packages the app hardly ever uses.

build123d loads scipy, ezdxf, IPython, requests and others when it is imported: 1,100 modules, 70 MB and most of its loading time, for functions such as a DXF export.
kernel() imports it with a stand-in for each name it takes from them. The first use of one (a call, a comparison, a base class) loads the real package and puts the real things
in the place of its stand-ins. Nothing of build123d is changed, and a script that imports one of these packages itself gets the real one.
A build123d that cannot be imported this way is imported the plain way, and a part script that trips over a stand-in runs once more with everything loaded (run)."""
import gc, importlib, importlib.machinery, runpy, sys, threading, traceback, types
LATER = ("scipy", "ezdxf", "svgpathtools", "requests", "IPython", "threejs_materials", "ocpsvg", "ocp_gordon")
_LOCK, _OUT, _USED = threading.RLock(), {}, []  # _OUT {package: its stand-ins that are in use}; _USED: those replaced since (Python may still know one as the attribute of a class)


def _top(name): return name.split(".")[0]


class NotLoadedModule(types.ModuleType):
    """Stands for a module that is not loaded."""
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(f"{type(self).__name__} has no {n}")
        v = NotLoaded(self.__name__, self, n); setattr(self, n, v); return v

    def _real(self): _load(_top(self.__name__)); return importlib.import_module(self.__name__)


class NotLoaded:
    """Stands for one name of such a module, or for an attribute of one."""
    def __init__(self, module, owner, name):
        self._module, self._owner, self._n, self._got = module, owner, name, ()
        with _LOCK:  # the package may have loaded meanwhile (another thread): then there is nothing to swap later, and _real() gets the thing itself
            if (out := _OUT.get(_top(module))) is not None: out.append(self)

    def _real(self):
        if not self._got:
            _load(_top(self._module)); o = self._owner._real()
            try: v = getattr(o, self._n)
            except AttributeError:
                if not isinstance(self._owner, NotLoadedModule): raise
                v = importlib.import_module(f"{self._module}.{self._n}")  # a module of the package
            self._got = v,
        return self._got[0]

    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(f"{type(self).__name__} has no {n}")
        return getattr(self._real(), n) if self._got else NotLoaded(self._module, self, n)

    def __call__(self, *a, **k): f = self._real(); return f(*map(real, a), **{n: real(v) for n, v in k.items()})
    def __instancecheck__(self, x): return _top(self._module) in sys.modules and isinstance(x, self._real())  # nothing is of a class that was never loaded
    def __subclasscheck__(self, x): return _top(self._module) in sys.modules and issubclass(x, self._real())
    def __mro_entries__(self, bases): return self._real(),
    def __getitem__(self, k): return self._real()[k]
    def __iter__(self): return iter(self._real())
    def __or__(self, x): return self  # a type hint: Arc | Line
    def __ror__(self, x): return self
    def __eq__(self, x): return self is x or self._real() == real(x)
    def __hash__(self): return id(self)
    def __lt__(self, x): return self._real() < real(x)
    def __le__(self, x): return self._real() <= real(x)
    def __gt__(self, x): return self._real() > real(x)
    def __ge__(self, x): return self._real() >= real(x)
    def __repr__(self): return f"<{self._module}.{self._n}, not loaded>"


def real(x): return x._real() if type(x) in (NotLoaded, NotLoadedModule) else x


def _swap(o, at, seen):
    """Puts the real things at[id(stand-in)][1] into what a module of build123d holds: its names, tables, classes and the defaults of its functions."""
    if type(o) in (staticmethod, classmethod): o = o.__func__
    if id(o) in seen or not isinstance(o, (dict, list, type, types.FunctionType)): return
    seen.add(id(o)); own = _top(str(getattr(o, "__module__", ""))) == "build123d"
    if type(o) in (dict, list) or isinstance(o, type) and own:
        for k, v in list(enumerate(o) if type(o) is list else (vars(o) if isinstance(o, type) else o).items()):
            if id(v) not in at: _swap(v, at, seen)
            elif isinstance(o, type): setattr(o, k, at[id(v)][1])
            else: o[k] = at[id(v)][1]
    elif isinstance(o, types.FunctionType) and own and any(id(v) in at for v in o.__defaults__ or ()): o.__defaults__ = tuple(at[id(v)][1] if id(v) in at else v for v in o.__defaults__)


def _load(top):
    """Imports the package and puts its things wherever a stand-in is kept: the names of a module, the values of a table, the defaults of a function."""
    with _LOCK:
        if not (out := _OUT.pop(top, None)): return
        importlib.import_module(top); at = {}; _USED.extend(out)
        for s in out:
            try: at[id(s)] = s, s._real()
            except (AttributeError, ImportError): pass  # its use says so
        new = lambda v: at[id(v)][1] if id(v) in at else v
        seen = {id(at)}
        for m in [m for n, m in list(sys.modules.items()) if _top(n) == "build123d"]: _swap(vars(m), at, seen)
        for r in gc.get_referrers(*out):  # and whatever else took one, a part script for one
            if type(r) is dict and r is not at:
                for k, v in list(r.items()):
                    if id(v) in at and k != "_owner": r[k] = new(v)
            elif type(r) is tuple:
                for f in gc.get_referrers(r):
                    if isinstance(f, types.FunctionType) and f.__defaults__ is r: f.__defaults__ = tuple(map(new, r))


class _Finder:
    def __init__(self): self.thread = threading.get_ident()

    def find_spec(self, name, path=None, target=None):
        top = _top(name)
        if top not in LATER or threading.get_ident() != self.thread or type(sys.modules.get(top)) not in (type(None), NotLoadedModule): return None
        if name == top and importlib.machinery.PathFinder.find_spec(top) is None: return None  # not installed: Python says so
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = NotLoadedModule(spec.name)
        with _LOCK: _OUT.setdefault(_top(spec.name), []).append(m)
        return m

    def exec_module(self, module): pass


def kernel():
    """build123d, loaded."""
    with _LOCK:
        if "build123d" not in sys.modules:
            f = _Finder(); had = set(sys.modules); sys.meta_path.insert(0, f)
            try: import build123d  # noqa: F401
            except Exception:  # not with stand-ins: whatever holds one goes, and the import below is the plain one
                for n, m in list(sys.modules.items()):
                    if n not in had and (_top(n) == "build123d" or any(type(v) in (NotLoaded, NotLoadedModule) for v in list(getattr(m, "__dict__", {}).values()))): sys.modules.pop(n, None)
                _OUT.clear()
            finally:
                sys.meta_path.remove(f)
                for n in [n for n, m in list(sys.modules.items()) if type(m) is NotLoadedModule]: del sys.modules[n]
        return importlib.import_module("build123d")


def everything():
    """Loads all that is still a stand-in."""
    for top in list(_OUT):
        try: _load(top)
        except Exception: pass  # a package that is not whole: its use says so


def run(src):
    """The names a part script leaves behind."""
    try: return runpy.run_path(src)
    except Exception as e:  # a stand-in used in a way it does not know (float(), an array of them): its name is in the message, or its code in the traceback
        if not _OUT or not ("NotLoaded" in "".join(traceback.format_exception(e)) or any(f.f_code.co_filename == __file__ for f, _ in traceback.walk_tb(e.__traceback__.tb_next))): raise
    everything(); return runpy.run_path(src)
