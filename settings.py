"""One settings file (settings.json in the data folder) for what a user may set (Gap 21, server side): units, theme, cores,
memory limit, time limit, the notice at the end of a run. The environment variable of a setting wins over the file, and the
reply says so. The job process applies the limits (apply), so a change counts from the next run. The data folder is only
shown: it changes with RATCHET_HOME and a restart."""
import json
import os
import re
import shutil
import subprocess
import threading

import contract
import oskit

CPU = os.cpu_count() or 1
SAVING = threading.Lock()


def path():
    return contract.data_home() / "settings.json"


def one_of(*choices):
    def check(v):
        if v in choices: return v
        raise ValueError("is one of " + ", ".join(choices))
    return check


def number(lo, hi, whole=False):
    def check(v):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi and (not whole or v == int(v)): return int(v) if whole or v == int(v) else float(v)
        raise ValueError(f"is a {'whole ' if whole else ''}number from {lo} to {hi}")
    return check


def words(most):
    def check(v):
        if isinstance(v, str) and 0 < len(v.strip()) <= most and v.isprintable(): return v.strip()
        raise ValueError(f"is one line of up to {most} characters")
    return check


def switch(v):
    if isinstance(v, bool): return v
    raise ValueError("is true or false")


KEYS = {  # name: (environment variable, default, check)
    "units": ("RATCHET_UNITS", "mm", one_of("mm", "inch", "inch_psi")),  # inch: in, lbf, ksi
    "company": ("RATCHET_COMPANY", None, words(80)),  # on every report, with the author (report.py)
    "author": ("RATCHET_AUTHOR", None, words(80)),
    "theme": ("RATCHET_THEME", "system", one_of("system", "light", "dark")),
    "cores": ("RATCHET_CORES", None, number(1, CPU, whole=True)),  # None: the engine takes the physical cores
    "memory_limit_gb": ("RATCHET_MEMORY_GB", None, number(1, 4096)),  # None: all of this PC's
    "time_limit_min": ("RUN_TIME_LIMIT_MIN", 60, number(1, 10080)),
    "notice": ("RATCHET_NOTIFY", True, switch),
    "gpu": ("RATCHET_GPU", False, switch),  # experimental: the GPU program of the solver (solvers.gpu_mode, which also knows the words auto and force)
    "guide_done": ("RATCHET_GUIDE_DONE", False, switch),  # the four first steps were skipped or done
}
APPLIED = ("cores", "memory_limit_gb", "time_limit_min")  # the engine reads these from its environment


def load():
    """The file's usable values: an entry that does not check out counts as not set."""
    try: data = json.loads(path().read_text(encoding="utf-8"))
    except (OSError, ValueError): return {}
    out = {}
    for key, (_, _, check) in KEYS.items():
        if isinstance(data, dict) and data.get(key) is not None:
            try: out[key] = check(data[key])
            except ValueError: pass
    return out


def from_env(key):
    name, default, check = KEYS[key]; text = (os.environ.get(name) or "").strip()
    if not text: return None
    if isinstance(default, bool): return text.lower() not in ("0", "false", "off", "no")
    try: return check(float(text) if key in ("cores", "memory_limit_gb", "time_limit_min") else text)
    except ValueError: return None


def value(key, stored=None):
    """(the value that counts, "env" | "file" | "default")."""
    if (v := from_env(key)) is not None: return v, "env"
    stored = load() if stored is None else stored
    return (stored[key], "file") if key in stored else (KEYS[key][1], "default")


def save(changes):
    """Writes the named settings; None takes one back to its default. ValueError says which value is wrong."""
    if not isinstance(changes, dict) or not changes: raise ValueError("Send the settings to change as an object.")
    with SAVING:  # two pages, or two clicks at once: each reads what the other wrote
        stored = load()
        for key, v in changes.items():
            if key == "data_dir": raise ValueError("The data folder is changed by setting RATCHET_HOME and starting Ratchet again.")
            if key not in KEYS: raise ValueError(f"There is no setting called {str(key)[:40]}.")
            if v is None: stored.pop(key, None); continue
            try: stored[key] = KEYS[key][2](v)
            except ValueError as ex: raise ValueError(f"{key} {ex}.") from None
        path().parent.mkdir(parents=True, exist_ok=True)
        oskit.save(path(), json.dumps(stored, indent=1))


def apply():
    """In the job process: the file's limits become the environment the engine reads; what the environment says already wins."""
    stored = load()
    for key in APPLIED:
        if key in stored and from_env(key) is None: os.environ[KEYS[key][0]] = str(stored[key])
    contract.RUN_LIMIT_S = 60 * float(os.environ.get("RUN_TIME_LIMIT_MIN") or 60)


VERSIONS = {}  # ccx path -> version


def ccx():
    found = shutil.which(contract.ccx_exe())
    if found and found not in VERSIONS:
        try:
            r = subprocess.run([found, "-v"], stdin=subprocess.DEVNULL, capture_output=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            VERSIONS[found] = (re.search(rb"Version (\d[\w.]*)", r.stdout + r.stderr) or [b"", b""])[1].decode() or None
        except (OSError, subprocess.TimeoutExpired): return {"name": "CalculiX", "found": True, "version": None, "path": found, "old": None}
    return {"name": "CalculiX", "found": bool(found), "version": VERSIONS.get(found), "path": found, "old": contract.OLD_FAST if found and contract.old_fast(found) else None}


def programs():
    """Which solver and which mesher run on this PC, in words for the user."""
    import meshers, solvers  # numpy: not for a job that only waits (jobs.py)
    def words(found, why, name, folder, other, none, off):
        if found: return f"{found.title}, " + ("built in" if found.built_in else "your own build")
        return f"{other} (" + {none: f"the {name} is not installed; build it from {folder}/", off: f"the {name} is switched off"}.get(why, why) + ")"
    return {"solver": words(*solvers.external(), "Ratchet Solver", "fastsolve", f"CalculiX {ccx()['version'] or ''}".strip(), solvers.NONE, solvers.OFF),
            "mesher": words(*meshers.external(), "Ratchet Mesher", "fastmesh", "Gmsh", meshers.NONE, meshers.OFF)}


def view():
    """What GET /api/settings answers."""
    stored = load(); out = {}
    for key, (name, default, _) in KEYS.items():
        v, source = value(key, stored)
        out[key] = {"value": v, "source": source, "default": default, "env": name}
        if source == "env": out[key]["note"] = f"Set by the environment variable {name}, which wins over this page."
    import solvers  # numpy: not for a job that only waits (jobs.py)
    external, why = solvers.external()
    return {"settings": out, "cpu_count": CPU,
            "data_dir": {"path": str(contract.data_home()), "source": "env" if os.environ.get("RATCHET_HOME") else "default",
                         "note": "To use another folder, set RATCHET_HOME and start Ratchet again."},
            "parts_dir": str(contract.parts_dir()),
            "solver": {**ccx(), "external": {"name": external.name, "version": external.version or None} if external else None, "external_note": why, "gpu": bool(external and solvers.gpu_of(external)[0])},
            "programs": programs()}
