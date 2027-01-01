"""The mesh cache (fea/meshcache/*.npz) holds plain arrays read without pickle: a cache file that came with an imported part
cannot run code, and the mesh comes back as it was saved.
Usage (from app/): pixi run python tests/test_r4_mesh_cache.py   Exit 1 on any failure."""
import os, pickle, re, sys, tempfile, threading
import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, APP)
import oskit
src = open(os.path.join(APP, "engine.py"), encoding="utf-8").read()
ns = {"np": np, "os": os, "oskit": oskit, "threading": threading}
exec(re.search(r"^def load_mesh.*?(?=^MOVE = )", src, re.S | re.M).group(0), ns)
fails = 0
def check(name, ok, got=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  {got}" if got != "" else "")); fails += not ok

check("engine.py does not import pickle", not re.search(r"^import .*\bpickle\b", src, re.M))
d = tempfile.mkdtemp(); f = os.path.join(d, "mc", "x.npz")
v = (np.array([1, 2, 3], np.uint64), np.arange(9.0), np.array([7], np.uint64), np.arange(10, dtype=np.uint64), {(1, 2, 3): 5, (2, 3, 4): -1}, {5: {1, 2, 3}, 6: set()})
ns["save_mesh"](f, v); r = ns["load_mesh"](f)
check("save then load gives the same mesh", r is not None and r[0].dtype == np.uint64 and (r[1] == v[1]).all() and (r[3] == v[3]).all() and r[4] == v[4] and r[5] == v[5], r and r[4:])
class Boom:
    def __reduce__(self): return (os.system, ("echo pwned",))
p = os.path.join(d, "evil.npz"); open(p, "wb").write(pickle.dumps(Boom()))
check("a pickle in the cache is not loaded", ns["load_mesh"](p) is None)
with open(p, "wb") as fh: np.savez(fh, tags=np.array([object()], object))
check("an object array in the cache is not loaded", ns["load_mesh"](p) is None)
check("a missing file is None", ns["load_mesh"](os.path.join(d, "none.npz")) is None)
sys.exit(1 if fails else 0)
