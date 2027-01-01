"""Disk space: what a part takes, "Free up space" (the solver's working files go; setup, results, report, pictures, 3D views and exports stay),
the check before a run, and the one sentence for a full disk. A run holds its part's .mcp/run.lock (jobs.py), so nothing is freed under it."""
import errno, os, shutil
from pathlib import Path

import oskit

FULL = "The disk is full: free some space, for example with Free up space on parts you are done with."
# the solver's working folders, as globs under the part: a run writes them anew. The small .json files in them are read for the shown result and stay.
_WORK = ("fea", "mesh", "analyses/*/fea", "analyses/*/mesh", "optimize/*", ".mcp/between", ".mcp/body-*")


def min_free(): return int(float(os.environ.get("RATCHET_MIN_FREE_MB") or 500) * 2**20)


def full(e):
    """True for the error of a write on a full disk."""
    return isinstance(e, OSError) and (e.errno == errno.ENOSPC or getattr(e, "winerror", None) in (39, 112))


def _files(d):
    for at, _, names in os.walk(d):  # links are not followed
        for n in names:
            f = os.path.join(at, n)
            try: s = os.lstat(f)
            except OSError: continue
            yield f, s.st_size


def size(pd): return sum(s for _, s in _files(pd))


def work_files(pd):
    """[(file, bytes)] that Free up space removes."""
    return [(f, s) for pat in _WORK for d in Path(pd).glob(pat) if d.is_dir() and not os.path.islink(d) for f, s in _files(d) if not f.endswith(".json")]


def of_part(pd): return {"part": Path(pd).name, "bytes": size(pd), "freeable": sum(s for _, s in work_files(pd))}


def gb(n): return f"{n / 2**30:.1f} GB" if n >= 2**29 else f"{max(1, round(n / 2**20))} MB"


def short(where, need=0):
    """The sentence when the disk of `where` has less room than a run or a write of `need` bytes takes, else None."""
    at = Path(where)
    while not at.exists(): at = at.parent
    free, need = shutil.disk_usage(at).free, max(need, min_free())
    if free >= need: return None
    return f"The disk is nearly full ({gb(free)} free, {gb(need)} needed): free some space, for example with Free up space on parts you are done with."


def before_run(pd):
    """short() for a run of this part: a rerun writes about what the last run left, and as much again while it works."""
    return short(pd, 2 * sum(s for _, s in work_files(pd)))


def run_lock(pd, wait=True):
    """The part's run lock as an open file (held until it is closed or the process ends), or None when another holds it and wait is False."""
    m = Path(pd) / ".mcp"; m.mkdir(parents=True, exist_ok=True)
    f = oskit.open_lock(m / "run.lock")
    if wait: oskit.lock(f, 0.1); return f
    if oskit.try_lock(f): return f
    f.close()


def free(con, pd):
    """Free up space on one part: (status, reply)."""
    busy = 409, {"error": "A run is going on this part: free its space when the run has ended."}
    with con.LOCK:  # no run can start from this server meanwhile; one started elsewhere holds the run lock
        lock = run_lock(pd, wait=False)
        if lock is None: return busy
        try:
            if con.job_live(pd): return busy
            freed = 0
            for f, s in work_files(pd):
                try: oskit.patient(os.unlink, f); freed += s
                except OSError: pass  # one file somebody has open: the rest still goes
        finally: lock.close()
    if freed: con.append_log(pd, f"Freed {gb(freed)} of solver working files; the setup, results and pictures are kept", "console")
    return 200, {"freed": freed, **of_part(pd)}
